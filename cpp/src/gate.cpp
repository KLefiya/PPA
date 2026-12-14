#include "sem/gate.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <stdexcept>

namespace sem {

const char* routeName(Route r) {
  switch (r) {
    case Route::Auto: return "auto";
    case Route::Review: return "review";
    case Route::Novel: return "novel";
  }
  return "?";
}

namespace {

template <typename T>
T readValue(std::ifstream& in) {
  T v{};
  in.read(reinterpret_cast<char*>(&v), sizeof(T));
  if (!in) throw std::runtime_error("gate file is truncated");
  return v;
}

}  // namespace

// The file is little-endian (written by numpy "<"), which is also the layout of
// every platform this builds on; the magic check catches a wrong file type.
Gate::Gate(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read gate file " + path);
  char magic[8];
  in.read(magic, 8);
  if (!in || std::memcmp(magic, "SEMGATE1", 8) != 0) throw std::runtime_error(path + " is not a gate file");
  n_ = readValue<int32_t>(in);
  d_ = readValue<int32_t>(in);
  k_ = readValue<int32_t>(in);
  cutoff_ = readValue<double>(in);
  threshold_ = readValue<double>(in);
  if (n_ <= 0 || d_ <= 0 || k_ <= 0) throw std::runtime_error("gate file has an empty bank");
  bank_.resize(static_cast<size_t>(n_) * static_cast<size_t>(d_));
  in.read(reinterpret_cast<char*>(bank_.data()), static_cast<std::streamsize>(bank_.size() * sizeof(float)));
  if (!in) throw std::runtime_error("gate file is truncated");
}

double Gate::score(const std::vector<float>& features) const {
  if (static_cast<int>(features.size()) != d_)
    throw std::runtime_error("feature size " + std::to_string(features.size()) + " != gate dim " + std::to_string(d_));
  double norm = 0;
  for (float v : features) norm += static_cast<double>(v) * v;
  norm = std::max(std::sqrt(norm), 1e-12);
  std::vector<double> sims(static_cast<size_t>(n_));
  for (int i = 0; i < n_; ++i) {
    const float* row = bank_.data() + static_cast<size_t>(i) * static_cast<size_t>(d_);
    double s = 0;
    for (int j = 0; j < d_; ++j) s += static_cast<double>(row[j]) * features[static_cast<size_t>(j)];
    sims[static_cast<size_t>(i)] = s / norm;
  }
  const int k = std::min(k_, n_);
  // k-th largest similarity
  std::nth_element(sims.begin(), sims.begin() + (k - 1), sims.end(), std::greater<double>());
  return 1.0 - sims[static_cast<size_t>(k - 1)];
}

Route Gate::route(const std::vector<float>& proba, const std::vector<float>& features) const {
  if (score(features) > cutoff_) return Route::Novel;
  const float top = proba.empty() ? 0.0f : *std::max_element(proba.begin(), proba.end());
  return static_cast<double>(top) >= threshold_ ? Route::Auto : Route::Review;
}

}  // namespace sem
