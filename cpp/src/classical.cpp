#include "sem/classical.hpp"

#include <cmath>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>

namespace sem {
namespace {

cv::Mat disk(int radius) {
  return cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * radius + 1, 2 * radius + 1));
}

}  // namespace

cv::Mat segment(const cv::Mat& gray, const ClassicalConfig& cfg) {
  CV_Assert(gray.type() == CV_8UC1);
  cv::Mat den;
  cv::fastNlMeansDenoising(gray, den, cfg.nlmH, 7, 21);
  cv::Mat denF, background;
  den.convertTo(denF, CV_32F);
  cv::GaussianBlur(denF, background, cv::Size(0, 0), cfg.backgroundSigma);
  cv::Mat residual = cv::abs(denF - background);
  cv::Mat scaled;
  cv::normalize(residual, scaled, 0, 255, cv::NORM_MINMAX, CV_8U);
  cv::Mat mask;
  cv::threshold(scaled, mask, 0, 1, cv::THRESH_BINARY | cv::THRESH_OTSU);
  cv::morphologyEx(mask, mask, cv::MORPH_OPEN, disk(cfg.openRadius));
  cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, disk(cfg.closeRadius));

  cv::Mat labels, stats, centroids;
  const int n = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);
  const double cx = (mask.cols - 1) / 2.0, cy = (mask.rows - 1) / 2.0;
  int best = 0;
  double bestD = std::numeric_limits<double>::infinity();
  for (int i = 1; i < n; ++i) {
    if (stats.at<int>(i, cv::CC_STAT_AREA) < cfg.minArea) continue;
    const double d = std::hypot(centroids.at<double>(i, 0) - cx, centroids.at<double>(i, 1) - cy);
    if (d < bestD) {
      best = i;
      bestD = d;
    }
  }
  cv::Mat out = cv::Mat::zeros(mask.size(), CV_8U);
  if (best > 0) out.setTo(1, labels == best);
  return out;
}

Region describe(const cv::Mat& gray, const cv::Mat& mask) {
  Region r;
  r.area = cv::countNonZero(mask);
  r.meanOutside = cv::mean(gray, mask == 0)[0];
  if (r.area == 0) return r;
  r.found = true;
  r.box = cv::boundingRect(mask);
  const cv::Moments m = cv::moments(mask, true);
  r.centroid = {m.m10 / m.m00, m.m01 / m.m00};
  r.meanInside = cv::mean(gray, mask)[0];
  return r;
}

}  // namespace sem
