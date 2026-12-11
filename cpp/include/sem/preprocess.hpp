// Image preparation shared by the classical pipeline and the ONNX classifier.
// Mirrors reliable_adc.sem.carinthia and scripts/prepare_carinthia.py.
#pragma once

#include <opencv2/core.hpp>
#include <string>

namespace sem {

constexpr int kCrop = 4;        // px removed from every side (border shortcut, decision A+-1)
constexpr int kCacheSize = 256;  // the resolution every model was trained on

// Grayscale read; throws std::runtime_error if the file cannot be decoded.
cv::Mat readGray(const std::string& path);

// Remove kCrop pixels from every side (returns a deep copy).
cv::Mat cropBorder(const cv::Mat& gray, int crop = kCrop);

// Crop, then INTER_AREA resize to size x size: the exact steps of the Python cache.
cv::Mat prepare(const cv::Mat& gray, int size = kCacheSize);

}  // namespace sem
