// SPDX-License-Identifier: MPL-2.0
// spike_bench <model_dir> <light:0|1> <total_runs> <images...>:
// Measures cold init time, first-page time (including lazy script recognizer load), and
// steady-state per-page times over `total_runs` invocations cycling through `images...`.
// Emits a single JSON object on stdout for CI benchmark aggregation.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "ocr_engine.h"

namespace {

double ElapsedMs(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::string JsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 2);
  for (unsigned char c : s) {
    if (c == '\\' || c == '"') {
      out.push_back('\\');
      out.push_back(static_cast<char>(c));
    } else if (c >= 0x20) {
      out.push_back(static_cast<char>(c));
    }
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s model_dir light(0|1) total_runs images...\n", argv[0]);
    return 2;
  }
  const std::string model_dir = argv[1];
  const bool light = std::atoi(argv[2]) != 0;
  const int total_runs = std::max(1, std::atoi(argv[3]));

  // Decode PNG inputs before measuring cold init so image decoding isn't counted as engine init.
  std::vector<std::string> names;
  std::vector<screenai::RgbaImage> images;
  for (int i = 4; i < argc; i++) {
    screenai::RgbaImage rgba;
    if (!screenai::LoadImageFile(argv[i], &rgba)) {
      std::fprintf(stderr, "spike_bench: failed to load %s\n", argv[i]);
      return 1;
    }
    names.emplace_back(argv[i]);
    images.push_back(std::move(rgba));
  }

  const auto t_init = std::chrono::steady_clock::now();
  auto engine = screenai::OcrEngine::Create(screenai::Resources::FromDirectory(model_dir));
  if (!engine) {
    std::fprintf(stderr, "spike_bench: OcrEngine::Create failed\n");
    return 1;
  }
  engine->SetLightMode(light);
  const double cold_init_ms = ElapsedMs(t_init);

  // First page (includes lazy loading of script-specific recognizers when light=0).
  std::string out;
  const auto t_first = std::chrono::steady_clock::now();
  if (!engine->Run(images[0], &out)) {
    std::fprintf(stderr, "spike_bench: first Run failed\n");
    return 1;
  }
  const double first_page_ms = ElapsedMs(t_first);

  // Steady-state runs cycling through all pages in the set.
  std::vector<double> runs_ms;
  runs_ms.reserve(total_runs);
  for (int r = 0; r < total_runs; r++) {
    const size_t idx = static_cast<size_t>(r) % images.size();
    const auto t = std::chrono::steady_clock::now();
    if (!engine->Run(images[idx], &out)) {
      std::fprintf(stderr, "spike_bench: Run %d failed\n", r);
      return 1;
    }
    runs_ms.push_back(ElapsedMs(t));
  }

  std::vector<double> sorted = runs_ms;
  std::sort(sorted.begin(), sorted.end());
  const double median_ms = sorted[sorted.size() / 2];
  const double min_ms = sorted.front();
  const double max_ms = sorted.back();

  std::printf("{\"cold_init_ms\": %.3f, \"first_page_ms\": %.3f, \"runs\": %d, "
              "\"median_page_ms\": %.3f, \"min_page_ms\": %.3f, \"max_page_ms\": %.3f, "
              "\"light\": %s, \"num_images\": %zu, \"runs_ms\": [",
              cold_init_ms, first_page_ms, total_runs, median_ms, min_ms, max_ms, light ? "true" : "false",
              images.size());
  for (size_t i = 0; i < runs_ms.size(); i++) {
    std::printf("%s%.3f", i ? ", " : "", runs_ms[i]);
  }
  std::printf("], \"images\": [");
  for (size_t i = 0; i < names.size(); i++) {
    std::printf("%s\"%s\"", i ? ", " : "", JsonEscape(names[i]).c_str());
  }
  std::printf("]}\n");
  return 0;
}
