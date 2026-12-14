// Novelty gate: kNN cosine distance to the training embeddings, then the
// confidence threshold. Same rule and file format as reliable_adc.sem.gate:
//   novel  if the distance to the k-th nearest training embedding > cutoff
//   auto   else if max probability >= threshold
//   review otherwise
#pragma once

#include <string>
#include <vector>

namespace sem {

enum class Route { Auto = 0, Review = 1, Novel = 2 };

const char* routeName(Route r);

class Gate {
 public:
  explicit Gate(const std::string& path);
  // Cosine distance from `features` (any norm) to its k-th nearest bank row.
  double score(const std::vector<float>& features) const;
  Route route(const std::vector<float>& proba, const std::vector<float>& features) const;
  int dim() const { return d_; }
  int size() const { return n_; }
  double cutoff() const { return cutoff_; }
  double threshold() const { return threshold_; }

 private:
  int n_ = 0, d_ = 0, k_ = 0;
  double cutoff_ = 0, threshold_ = 0;
  std::vector<float> bank_;  // n_ x d_, rows L2-normalised
};

}  // namespace sem
