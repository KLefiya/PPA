// ONNX Runtime wrapper for an exported SEM classifier.
// The model takes uint8 images [N, 256, 256] (the cache resolution) and returns
// calibrated class probabilities [N, K]; resizing, normalisation and temperature
// scaling are inside the graph, so C++ and Python share one definition of them.
#pragma once

#include <onnxruntime_cxx_api.h>

#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace sem {

class Classifier {
 public:
  explicit Classifier(const std::string& modelPath, int threads = 1);
  // Probabilities for a batch of CV_8U images of size kCacheSize x kCacheSize.
  std::vector<std::vector<float>> predict(const std::vector<cv::Mat>& images);
  int numClasses() const { return numClasses_; }

 private:
  Ort::Env env_;
  Ort::Session session_{nullptr};
  std::string inputName_, outputName_;
  int numClasses_ = 0;
};

}  // namespace sem
