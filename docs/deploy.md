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
                                       (+ embeddings [N,D])
  -> novelty gate (kNN to training embeddings), then the
     confidence threshold -> route: novel / auto / review        cpp/src/gate.cpp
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

- **dynamic**: int8 MatMul/Gemm weights, activations quantized per batch at run
  time; no data. Convolutions stay in float (int8 `ConvInteger` has no CPU kernel
  in ONNX Runtime 1.18, the oldest release the `deploy` extra allows, and is slow
  where it exists), so for a CNN only the head changes; this is the transformer
  recipe.
- **static**: QDQ, per-channel int8 weights, activation ranges calibrated on 256 of
  the run's *training* images.
- **static_safe**: static, with the stem convolution and the logit layer left in
  float and activation ranges set at the 99.999th percentile instead of min/max.
  Added after plain static broke ResNet-50 (macro-F1 0.975 to 0.885, ECE 0.081,
  1.4% risk at a 1% target with its own threshold): the stem sees the raw pixel
  range and the head writes the logits the confidence threshold reads, and a few
  outlier activations otherwise stretch the int8 grid.
  Percentile calibration keeps activation histograms for every tensor: the job
  peaked at 37 GB (it requests 64 GB). On the fold-0 models (job 616310) it brings
  ResNet-50 back to FP32 (macro-F1 0.975, 100% argmax agreement, 0.33% risk at the
  1% target) at 3.9x smaller; for ResNet-18 it is 0.928 vs 0.931. It does not help
  DINOv2, where dynamic INT8 stays the best variant (3.7x smaller, ~1.9x faster).

Only Conv, MatMul and Gemm are quantized; resize, normalisation, temperature and
softmax stay in float. The report gives accuracy, macro-F1, ECE, agreement with
FP32, the largest probability change, file size and single-thread latency at batch
1, 8 and 32. Because quantization moves the probabilities, selective risk at the 1%
target is reported twice: with the FP32 confidence threshold reused (what happens if
a team swaps the model file and keeps the config) and with a threshold refitted on
the INT8 model's own validation outputs.

The torch.export-based exporter stores some intermediate shapes from the example
batch, which the quantizer's shape inference rejects; those annotations are dropped
before quantizing.

## Classical stage speed

Non-local means with a 21 px search window is about 95% of the classical
pipeline's time (92 ms per image on a Xeon 6240 thread). `ClassicalConfig` now
takes a denoiser and NLM window sizes, and named presets live in
`reliable_adc.sem.classical.PRESETS` and `sem::preset` (C++), which must stay
the same table: the CI parity job checks every preset's masks against Python.

| preset | denoiser |
|---|---|
| `nlm` (default) | NLM, template 7, search 21 |
| `nlm_s11` | NLM, template 7, search 11 |
| `nlm_t5s11` | NLM, template 5, search 11 |
| `nlm_t3s7` | NLM, template 3, search 7 |
| `bilateral` | bilateral, d 7, sigma colour 30, sigma space 5 |
| `median` | 5 x 5 median |

`scripts/classical_speed_sweep.py` (job `sem_classical_speed.sh`) reports, per
preset, Dice against the Carinthia-S masks, agreement with the default masks and
single-thread latency, and the job reruns the LightGBM baseline with each faster
preset (`run_sem_classical.py --preset`), so the speed-up is priced in macro-F1
and not only in Dice. On the development container (one thread, 256 x 256)
the denoising step alone takes about 50, 17, 7, 0.7 and 0.2 ms for `nlm`,
`nlm_s11`, `nlm_t3s7`, `bilateral` and `median`.

`sem_infer --preset NAME` selects a preset; `--batch N` also times the network on
batches of N images and prints images per second.

## Novelty gate in the runtime

The reliability layer showed that confidence alone auto-labels most images of a
defect type the model never saw, while a kNN distance in the model's own embedding
space separates them (AUROC 0.98-0.99), and that a gate in front of the threshold
cuts the novel leak to 0-4% for 6-9 points of coverage (leave-one-class-out). The
runtime now applies the same policy per image:

1. `novel` if the cosine distance to the k-th (10th) nearest training embedding is
   above the cut-off;
2. `auto` if the top calibrated probability reaches the threshold;
3. `review` otherwise.

`export_sem_onnx.py` adds a second output, `features` (the penultimate embedding),
to the graph (`--no-features` leaves it out). `scripts/build_sem_gate.py` runs the
exported model over the fold, stores every training embedding (L2-normalised) as
the bank, sets the cut-off to keep 95% of closed-set validation images and fits the
confidence threshold for the risk target on the validation images the gate passes,
exactly as `reliable_adc.sem.novelty.gated_routing` evaluates it. Everything comes
from the ONNX model, so an INT8 copy gets its own gate the same way. The gate file
is a fixed little-endian header plus the float32 bank (`reliable_adc.sem.gate`),
so C++ reads it without another library; the report next to it gives auto share,
risk and novel leak on the test fold and the held-out classes, with and without
the gate.

`sem_infer --gate model.gate` adds `novelty` and `route` columns; the timed
classifier step then includes the gate (a brute-force scan of a few thousand
embeddings, small next to the network). The parity check compares novelty scores
and routes with the Python gate on Python ONNX Runtime outputs, in CI with a
random-weight model and on Myriad with the real ones (`jobs/myriad/sem_gate.sh`).
