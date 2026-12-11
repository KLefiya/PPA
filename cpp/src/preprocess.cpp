#include "sem/preprocess.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace sem {

cv::Mat readGray(const std::string& path) {
  cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
  if (img.empty()) throw std::runtime_error("cannot read image: " + path);
  return img;
}

cv::Mat cropBorder(const cv::Mat& gray, int crop) {
  if (crop <= 0) return gray.clone();
  if (gray.rows <= 2 * crop || gray.cols <= 2 * crop) throw std::runtime_error("image smaller than the crop");
  return gray(cv::Rect(crop, crop, gray.cols - 2 * crop, gray.rows - 2 * crop)).clone();
}

cv::Mat prepare(const cv::Mat& gray, int size) {
  cv::Mat out;
  cv::resize(cropBorder(gray), out, cv::Size(size, size), 0, 0, cv::INTER_AREA);
  return out;
}

}  // namespace sem
