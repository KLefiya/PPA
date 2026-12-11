#include "sem/classifier.hpp"

#include <array>
#include <cstring>
#include <stdexcept>

#include "sem/preprocess.hpp"

namespace sem {

Classifier::Classifier(const std::string& modelPath, int threads)
    : env_(ORT_LOGGING_LEVEL_WARNING, "sem_infer") {
  Ort::SessionOptions opts;
  opts.SetIntraOpNumThreads(threads);
  opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  session_ = Ort::Session(env_, modelPath.c_str(), opts);
  Ort::AllocatorWithDefaultOptions alloc;
  inputName_ = session_.GetInputNameAllocated(0, alloc).get();
  outputName_ = session_.GetOutputNameAllocated(0, alloc).get();
  const auto shape = session_.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  if (shape.size() != 2 || shape[1] <= 0) throw std::runtime_error("expected output shape [N, K]");
  numClasses_ = static_cast<int>(shape[1]);
}

std::vector<std::vector<float>> Classifier::predict(const std::vector<cv::Mat>& images) {
  const int64_t n = static_cast<int64_t>(images.size());
  std::vector<uint8_t> buffer(static_cast<size_t>(n) * kCacheSize * kCacheSize);
  for (int64_t i = 0; i < n; ++i) {
    const cv::Mat& img = images[static_cast<size_t>(i)];
    if (img.type() != CV_8UC1 || img.rows != kCacheSize || img.cols != kCacheSize)
      throw std::runtime_error("classifier input must be 8-bit 256x256");
    const cv::Mat cont = img.isContinuous() ? img : img.clone();
    std::memcpy(buffer.data() + i * kCacheSize * kCacheSize, cont.data, kCacheSize * kCacheSize);
  }
  const std::array<int64_t, 3> dims{n, kCacheSize, kCacheSize};
  Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value input = Ort::Value::CreateTensor<uint8_t>(mem, buffer.data(), buffer.size(), dims.data(), dims.size());
  const char* in[] = {inputName_.c_str()};
  const char* out[] = {outputName_.c_str()};
  auto result = session_.Run(Ort::RunOptions{nullptr}, in, &input, 1, out, 1);
  const float* p = result[0].GetTensorData<float>();
  std::vector<std::vector<float>> probs(static_cast<size_t>(n), std::vector<float>(static_cast<size_t>(numClasses_)));
  for (int64_t i = 0; i < n; ++i)
    for (int k = 0; k < numClasses_; ++k) probs[static_cast<size_t>(i)][static_cast<size_t>(k)] = p[i * numClasses_ + k];
  return probs;
}

}  // namespace sem
