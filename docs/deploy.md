# A+ deployment: C++ runtime

`cpp/` builds `sem_infer`, a small C++17 program that does what an inspection
tool's ADC module would: read a review image, prepare it, segment the defect with
the classical pipeline, and classify it with an exported network.

```
image (480x480 JPEG)
  -> crop 4 px per side, INTER_AREA resize to 256x256          cpp/src/preprocess.cpp
  -> NLM denoise, background flatten, Otsu, morphology,
     central component -> mask, area, box, centroid, contrast    cpp/src/classical.cpp
  -> ONNX Runtime: uint8 [N,256,256] -> calibrated probabilities  cpp/src/classifier.cpp
```

## One definition of preprocessing

The exported ONNX graph (`sem/export.py`) starts at the cache resolution: everything
after the crop and the 256 px resize (antialiased resize to the model size, ImageNet
normalisation, the network, temperature scaling, softmax) is inside the graph. The
C++ side only repeats the two OpenCV calls the Python cache uses. The antialiased
resize has no TorchScript-exporter symbolic, so the torch.export-based exporter
(opset 18) is used.

The temperature is fitted exactly as the reliability layer fits it, so deployed
probabilities are the ones the routing thresholds were chosen on.

## Parity

`scripts/check_cpp_parity.py` runs the binary and the Python pipeline on the same
images and reports the classical-mask IoU and the largest probability difference
(C++ ONNX Runtime vs Python ONNX Runtime, and vs the PyTorch model when a run is
given). The CI job `cpp` builds against the system OpenCV and an ONNX Runtime
release and runs this check with a random-weight model.

One mismatch was found and fixed while writing it: Python converted the normalised
residual to `uint8` with `astype` (truncation) while OpenCV's `normalize(..., CV_8U)`
rounds, which changed the Otsu threshold on some images. Python now uses the OpenCV
conversion; masks are identical across the pip OpenCV (5.x) and Ubuntu's 4.6.

## Build

```bash
sudo apt-get install libopencv-dev
curl -sSLO https://github.com/microsoft/onnxruntime/releases/download/v1.22.0/onnxruntime-linux-x64-1.22.0.tgz
tar xzf onnxruntime-linux-x64-1.22.0.tgz
cmake -S cpp -B cpp/build -DONNXRUNTIME_DIR=$PWD/onnxruntime-linux-x64-1.22.0
cmake --build cpp/build -j

pip install -e ".[train,deploy]"
python scripts/export_sem_onnx.py runs/sem/dinov2_vits14_f0_weighted_ce_s0 --out deploy/dinov2_f0.onnx
cpp/build/sem_infer --images list.txt --out results.csv --model deploy/dinov2_f0.onnx --repeat 20
python scripts/check_cpp_parity.py --binary cpp/build/sem_infer --images list.txt \
    --model deploy/dinov2_f0.onnx --run runs/sem/dinov2_vits14_f0_weighted_ce_s0 --out runs/cpp_parity
```

Without root (an HPC login node, say), a conda-forge environment works:
`micromamba create -p ~/envs/cpp -c conda-forge libopencv cmake make gxx_linux-64 pkg-config`,
then pass `-DOpenCV_DIR=~/envs/cpp/lib/cmake/opencv4` and put `~/envs/cpp/lib` and the ONNX
Runtime `lib/` on `LD_LIBRARY_PATH`. The code builds against OpenCV 4 and 5.

`sem_infer` prints the median and p95 latency per image (single thread by default,
`--threads N` for more) for the classical pipeline and for the network separately.
On the development container (CPU, one thread, random weights): classical about
50 ms, ResNet-18 about 25 ms, DINOv2 ViT-S/14 about 100 ms per image.

## INT8 quantization

`scripts/quantize_sem_onnx.py` (`sem/quantize.py`, job `jobs/myriad/sem_quantize.sh`)
makes two INT8 copies of an export with ONNX Runtime and compares them with FP32 on
the run's own test fold:

- **dynamic**: int8 weights, activations quantized per batch at run time; no data.
- **static**: QDQ, per-channel int8 weights, activation ranges calibrated on 256 of
  the run's *training* images.

Only Conv, MatMul and Gemm are quantized; resize, normalisation, temperature and
softmax stay in float. The report gives accuracy, macro-F1, ECE, agreement with
FP32, the largest probability change, file size and single-thread latency at batch
1, 8 and 32. Because quantization moves the probabilities, selective risk at the 1%
target is reported twice: with the FP32 confidence threshold reused (what happens if
a team swaps the model file and keeps the config) and with a threshold refitted on
the INT8 model's own validation outputs.

The torch.export-based exporter stores some intermediate shapes from the example
batch, which the quantizer's shape inference rejects; those annotations are dropped
before quantizing. On the development container (random-weight ResNet-18, CPU),
dynamic quantization of convolutions was *slower* than FP32 (ConvInteger has no
fast kernel there), while static QDQ was about as fast at batch 1 and faster at
larger batches; dynamic is the variant meant for the transformer.
