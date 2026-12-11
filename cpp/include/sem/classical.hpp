// Classical SEM defect segmentation, the C++ twin of reliable_adc.sem.classical.segment:
// non-local means denoising, background flattening, Otsu on the absolute residual,
// opening and closing, then the connected component nearest the image centre.
#pragma once

#include <opencv2/core.hpp>

namespace sem {

struct ClassicalConfig {
  float nlmH = 10.0f;
  double backgroundSigma = 25.0;
  int openRadius = 2;
  int closeRadius = 3;
  int minArea = 30;
};

struct Region {
  bool found = false;
  int area = 0;
  cv::Rect box;
  cv::Point2d centroid;
  double meanInside = 0.0;
  double meanOutside = 0.0;
};

// Binary CV_8U mask (0/1) of the central defect; all zeros when nothing qualifies.
cv::Mat segment(const cv::Mat& gray, const ClassicalConfig& cfg = {});

// Area, box, centroid and contrast of a mask's region on the image.
Region describe(const cv::Mat& gray, const cv::Mat& mask);

}  // namespace sem
