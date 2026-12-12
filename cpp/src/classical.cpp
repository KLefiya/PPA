#include "sem/classical.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>

namespace sem {
namespace {

cv::Mat disk(int radius) {
  return cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * radius + 1, 2 * radius + 1));
}

cv::Mat denoise(const cv::Mat& gray, const ClassicalConfig& cfg) {
  cv::Mat den;
  switch (cfg.denoiser) {
    case Denoiser::Nlm:
      cv::fastNlMeansDenoising(gray, den, cfg.nlmH, cfg.nlmTemplate, cfg.nlmSearch);
      break;
    case Denoiser::Bilateral:
      cv::bilateralFilter(gray, den, 7, 30.0, 5.0);
      break;
    case Denoiser::Median:
      cv::medianBlur(gray, den, 5);
      break;
  }
  return den;
}

}  // namespace

ClassicalConfig preset(const std::string& name) {
  ClassicalConfig c;
  if (name == "nlm") return c;
  if (name == "nlm_s11") {
    c.nlmSearch = 11;
  } else if (name == "nlm_t5s11") {
    c.nlmTemplate = 5;
    c.nlmSearch = 11;
  } else if (name == "nlm_t3s7") {
    c.nlmTemplate = 3;
    c.nlmSearch = 7;
  } else if (name == "bilateral") {
    c.denoiser = Denoiser::Bilateral;
  } else if (name == "median") {
    c.denoiser = Denoiser::Median;
  } else {
    throw std::invalid_argument("unknown classical preset " + name);
  }
  return c;
}

cv::Mat segment(const cv::Mat& gray, const ClassicalConfig& cfg) {
  CV_Assert(gray.type() == CV_8UC1);
  const cv::Mat den = denoise(gray, cfg);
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
  // findNonZero is in core in both OpenCV 4 and 5 (boundingRect and moments
  // left imgproc in 5), and for a binary mask these equal boundingRect and the
  // first-order moments.
  std::vector<cv::Point> pts;
  cv::findNonZero(mask, pts);
  int x0 = pts[0].x, x1 = pts[0].x, y0 = pts[0].y, y1 = pts[0].y;
  double sx = 0.0, sy = 0.0;
  for (const cv::Point& p : pts) {
    x0 = std::min(x0, p.x);
    x1 = std::max(x1, p.x);
    y0 = std::min(y0, p.y);
    y1 = std::max(y1, p.y);
    sx += p.x;
    sy += p.y;
  }
  r.box = cv::Rect(x0, y0, x1 - x0 + 1, y1 - y0 + 1);
  const double n = static_cast<double>(pts.size());
  r.centroid = {sx / n, sy / n};
  r.meanInside = cv::mean(gray, mask)[0];
  return r;
}

}  // namespace sem
