// sem_infer: classical segmentation + ONNX classification of SEM review images.
//
//   sem_infer --images list.txt --out results.csv [--model model.onnx] [--threads 1]
//             [--repeat 20] [--mask-dir masks/] [--preset nlm] [--batch 1]
//             [--gate model.gate]
//
// list.txt holds one image path per line (raw 480x480 Carinthia files). For each image
// the CSV row has the classical region (found, area, box, centroid, contrast) and, with
// --model, the class probabilities and the arg-max. Latency is measured per image over
// --repeat runs after one warm-up and printed as median and p95 in milliseconds.
// --mask-dir writes each classical mask as <index>.png (0/255) for parity checks.
// --preset picks the denoising settings (sem::preset; same names as Python).
// --batch N > 1 also times the classifier on batches of N images and prints the
// throughput, as a line-side tool would run it.
// --gate (with --model) adds the novelty score and the route (auto / review /
// novel) per image, from a gate file built by scripts/build_sem_gate.py.
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "sem/classical.hpp"
#include "sem/classifier.hpp"
#include "sem/gate.hpp"
#include "sem/preprocess.hpp"

namespace {

struct Args {
  std::string images, out, model, maskDir, gate, preset = "nlm";
  int threads = 1;
  int repeat = 1;
  int batch = 1;
};

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--images") a.images = v;
    else if (k == "--out") a.out = v;
    else if (k == "--model") a.model = v;
    else if (k == "--threads") a.threads = std::stoi(v);
    else if (k == "--repeat") a.repeat = std::max(1, std::stoi(v));
    else if (k == "--mask-dir") a.maskDir = v;
    else if (k == "--preset") a.preset = v;
    else if (k == "--batch") a.batch = std::max(1, std::stoi(v));
    else if (k == "--gate") a.gate = v;
    else throw std::runtime_error("unknown option " + k);
  }
  if (a.images.empty() || a.out.empty()) throw std::runtime_error("--images and --out are required");
  if (!a.gate.empty() && a.model.empty()) throw std::runtime_error("--gate needs --model");
  return a;
}

// RFC 4180 field: quoted, with embedded quotes doubled, so any path is one column.
std::string csvField(const std::string& v) {
  std::string out = "\"";
  for (char c : v) {
    if (c == '"') out += '"';
    out += c;
  }
  return out + "\"";
}

double percentile(std::vector<double> v, double q) {
  std::sort(v.begin(), v.end());
  const size_t i = static_cast<size_t>(q * static_cast<double>(v.size() - 1) + 0.5);
  return v[std::min(i, v.size() - 1)];
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse(argc, argv);
    std::vector<std::string> paths;
    std::ifstream list(args.images);
    if (!list) throw std::runtime_error("cannot read image list " + args.images);
    for (std::string line; std::getline(list, line);)
      if (!line.empty()) paths.push_back(line);
    if (list.bad()) throw std::runtime_error("error while reading " + args.images);
    if (paths.empty()) throw std::runtime_error("no image paths in " + args.images);

    const sem::ClassicalConfig cfg = sem::preset(args.preset);
    std::unique_ptr<sem::Classifier> clf;
    if (!args.model.empty()) clf = std::make_unique<sem::Classifier>(args.model, args.threads);
    std::unique_ptr<sem::Gate> gate;
    if (!args.gate.empty()) {
      gate = std::make_unique<sem::Gate>(args.gate);
      if (!clf->hasFeatures()) throw std::runtime_error("--gate needs a model exported with features");
    }

    std::ofstream out(args.out);
    if (!out) throw std::runtime_error("cannot open " + args.out + " for writing");
    out << "path,found,area,x,y,w,h,cx,cy,mean_in,mean_out";
    if (clf)
      for (int k = 0; k < clf->numClasses(); ++k) out << ",p" << k;
    if (clf) out << ",pred";
    if (gate) out << ",novelty,route";
    out << "\n" << std::setprecision(8);

    std::vector<double> segMs, clfMs;
    std::vector<cv::Mat> prepared;
    using clock = std::chrono::steady_clock;
    for (size_t idx = 0; idx < paths.size(); ++idx) {
      const std::string& path = paths[idx];
      const cv::Mat img = sem::prepare(sem::readGray(path));
      if (clf && args.batch > 1) prepared.push_back(img);
      cv::Mat mask;
      for (int r = 0; r <= args.repeat; ++r) {  // r == 0 is the warm-up
        const auto t0 = clock::now();
        mask = sem::segment(img, cfg);
        const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
        if (r > 0) segMs.push_back(ms);
      }
      if (!args.maskDir.empty()) {
        cv::Mat vis = mask * 255;
        if (!cv::imwrite(args.maskDir + "/" + std::to_string(idx) + ".png", vis))
          throw std::runtime_error("cannot write mask to " + args.maskDir);
      }
      const sem::Region reg = sem::describe(img, mask);
      out << csvField(path) << "," << reg.found << "," << reg.area << "," << reg.box.x << "," << reg.box.y << ","
          << reg.box.width << "," << reg.box.height << "," << reg.centroid.x << "," << reg.centroid.y << ","
          << reg.meanInside << "," << reg.meanOutside;
      if (clf) {
        sem::Outputs o;
        for (int r = 0; r <= args.repeat; ++r) {
          const auto t0 = clock::now();
          o = clf->run({img}, gate != nullptr);
          if (gate) gate->route(o.proba[0], o.features[0]);  // timed with the model
          const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
          if (r > 0) clfMs.push_back(ms);
        }
        const std::vector<float>& p = o.proba[0];
        for (float v : p) out << "," << v;
        out << "," << (std::max_element(p.begin(), p.end()) - p.begin());
        if (gate)
          out << "," << gate->score(o.features[0]) << "," << sem::routeName(gate->route(p, o.features[0]));
      }
      out << "\n";
      if (!out) throw std::runtime_error("failed while writing " + args.out);
    }
    out.flush();
    if (!out) throw std::runtime_error("failed while writing " + args.out);
    std::cout << "images " << paths.size() << "\n";
    if (!segMs.empty())
      std::cout << "classical ms median " << percentile(segMs, 0.5) << " p95 " << percentile(segMs, 0.95) << "\n";
    if (!clfMs.empty())
      std::cout << (gate ? "onnx+gate" : "onnx") << " ms median " << percentile(clfMs, 0.5) << " p95 "
                << percentile(clfMs, 0.95) << "\n";
    if (clf && args.batch > 1) {
      // fill one batch by cycling through the images, then time whole batches
      std::vector<cv::Mat> batch;
      for (int i = 0; i < args.batch; ++i) batch.push_back(prepared[static_cast<size_t>(i) % prepared.size()]);
      std::vector<double> batchMs;
      for (int r = 0; r <= args.repeat; ++r) {
        const auto t0 = clock::now();
        clf->predict(batch);
        const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
        if (r > 0) batchMs.push_back(ms);
      }
      const double med = percentile(batchMs, 0.5);
      std::cout << "onnx batch " << args.batch << " ms median " << med << " per image " << med / args.batch
                << " images/s " << 1000.0 * args.batch / med << "\n";
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
