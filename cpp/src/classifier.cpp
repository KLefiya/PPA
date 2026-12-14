#include "sem/classifier.hpp"

#include <array>
#include <cstring>
#include <stdexcept>

#include "sem/preprocess.hpp"

namespace sem {

namespace {

// [n, m] float tensor -> n rows of m values
std::vector<std::vector<float>> rows(const Ort::Value& v, int64_t n) {
  const auto shape = v.GetTensorTypeAndShapeInfo().GetShape();
  if (shape.size() != 2 || shape[0] != n) throw std::runtime_error("expected an [N, M] output");
  const float* p = v.GetTensorData<float>();
  const size_t m = static_cast<size_t>(shape[1]);
  std::vector<std::vector<float>> out(static_cast<size_t>(n));
  for (size_t i = 0; i < out.size(); ++i) out[i].assign(p + i * m, p + (i + 1) * m);
  return out;
}

}  // namespace

Classifier::Classifier(const std::string& modelPath, int threads)
    : env_(ORT_LOGGING_LEVEL_WARNING, "sem_infer") {
  Ort::SessionOptions opts;
  opts.SetIntraOpNumThreads(threads);
  opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  session_ = Ort::Session(env_, modelPath.c_str(), opts);
  Ort::AllocatorWithDefaultOptions alloc;
  inputName_ = session_.GetInputNameAllocated(0, alloc).get();
  outputName_ = session_.GetOutputNameAllocated(0, alloc).get();
  for (size_t i = 1; i < session_.GetOutputCount(); ++i) {
    const std::string name = session_.GetOutputNameAllocated(i, alloc).get();
    if (name == "features") featureName_ = name;
  }
  const auto shape = session_.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  if (shape.size() != 2 || shape[1] <= 0) throw std::runtime_error("expected output shape [N, K]");
  numClasses_ = static_cast<int>(shape[1]);
}

std::vector<std::vector<float>> Classifier::predict(const std::vector<cv::Mat>& images) {
  return run(images, false).proba;
}

Outputs Classifier::run(const std::vector<cv::Mat>& images, bool withFeatures) {
  if (withFeatures && !hasFeatures()) throw std::runtime_error("model has no 'features' output; re-export it");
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
  const char* out[] = {outputName_.c_str(), featureName_.c_str()};
  auto result = session_.Run(Ort::RunOptions{nullptr}, in, &input, 1, out, withFeatures ? 2 : 1);
  Outputs o;
  o.proba = rows(result[0], n);
  if (withFeatures) o.features = rows(result[1], n);
  return o;
}

}  // namespace sem
