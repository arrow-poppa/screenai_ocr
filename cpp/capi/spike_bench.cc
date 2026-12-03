// SPDX-License-Identifier: MPL-2.0
// spike_bench <model_dir> <light:0|1> <total_runs> <images...>:
// Measures cold init time, first-page time (including lazy script recognizer load),
// steady-state per-page times over `total_runs` invocations, and in-process RSS
// checkpoints (after start, after init, after first page, steady-state peak).
// Only ONE decoded RGBA page is kept in memory at a time.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <malloc.h>
#include <sys/resource.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/resource.h>
#endif

#include "ocr_engine.h"

namespace {

struct MemSample {
  long vm_rss_kb = -1;
  long vm_hwm_kb = -1;
  long ru_maxrss_kb = -1;
};

MemSample SampleMem() {
  MemSample s;
#if defined(__linux__)
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("VmRSS:", 0) == 0) std::sscanf(line.c_str() + 6, "%ld", &s.vm_rss_kb);
    if (line.rfind("VmHWM:", 0) == 0) std::sscanf(line.c_str() + 6, "%ld", &s.vm_hwm_kb);
  }
  struct rusage ru {};
  if (getrusage(RUSAGE_SELF, &ru) == 0) s.ru_maxrss_kb = ru.ru_maxrss;
#elif defined(__APPLE__)
  mach_task_basic_info_data_t info;
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
    s.vm_rss_kb = static_cast<long>(info.resident_size / 1024);
    s.vm_hwm_kb = static_cast<long>(info.resident_size_max / 1024);
  }
  struct rusage ru {};
  if (getrusage(RUSAGE_SELF, &ru) == 0) s.ru_maxrss_kb = ru.ru_maxrss / 1024;
#endif
  return s;
}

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

void PrintMemJson(const char* name, const MemSample& s, bool comma) {
  std::printf("\"%s\": {\"vm_rss_kb\": %ld, \"vm_hwm_kb\": %ld, \"ru_maxrss_kb\": %ld}%s",
              name, s.vm_rss_kb, s.vm_hwm_kb, s.ru_maxrss_kb, comma ? ", " : "");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s model_dir light(0|1) total_runs images...\n", argv[0]);
    return 2;
  }

#if defined(__linux__) && defined(__GLIBC__)
  if (const char* v = std::getenv("SCREENAI_MALLOPT"); v && *v && std::strcmp(v, "0") != 0) {
    mallopt(M_MMAP_THRESHOLD, 1 << 20);
    mallopt(M_ARENA_MAX, 2);
  }
#endif

  const std::string model_dir = argv[1];
  const bool light = std::atoi(argv[2]) != 0;
  const int total_runs = std::max(1, std::atoi(argv[3]));

  std::vector<std::string> paths;
  for (int i = 4; i < argc; i++) paths.emplace_back(argv[i]);

  const MemSample mem_start = SampleMem();

  const auto t_init = std::chrono::steady_clock::now();
  auto engine = screenai::OcrEngine::Create(screenai::Resources::FromDirectory(model_dir));
  if (!engine) {
    std::fprintf(stderr, "spike_bench: OcrEngine::Create failed\n");
    return 1;
  }
  engine->SetLightMode(light);
  const double cold_init_ms = ElapsedMs(t_init);
  const MemSample mem_init = SampleMem();

  // First page: decode only this single page, run OCR, then drop the decoded bitmap before sampling RSS.
  std::vector<std::string> resolutions(paths.size());
  double first_page_ms = 0.0;
  {
    screenai::RgbaImage rgba;
    if (!screenai::LoadImageFile(paths[0], &rgba)) {
      std::fprintf(stderr, "spike_bench: failed to load %s\n", paths[0].c_str());
      return 1;
    }
    resolutions[0] = std::to_string(rgba.width) + "x" + std::to_string(rgba.height);
    std::string out;
    const auto t_first = std::chrono::steady_clock::now();
    if (!engine->Run(rgba, &out)) {
      std::fprintf(stderr, "spike_bench: first Run failed\n");
      return 1;
    }
    first_page_ms = ElapsedMs(t_first);
  }
  const MemSample mem_first = SampleMem();

  // Steady-state runs: decode ONE page per run (not timed as OCR), run OCR, drop bitmap.
  std::vector<double> runs_ms;
  runs_ms.reserve(total_runs);
  for (int r = 0; r < total_runs; r++) {
    const size_t idx = static_cast<size_t>(r) % paths.size();
    screenai::RgbaImage rgba;
    if (!screenai::LoadImageFile(paths[idx], &rgba)) {
      std::fprintf(stderr, "spike_bench: failed to load %s\n", paths[idx].c_str());
      return 1;
    }
    if (resolutions[idx].empty()) {
      resolutions[idx] = std::to_string(rgba.width) + "x" + std::to_string(rgba.height);
    }
    std::string out;
    const auto t = std::chrono::steady_clock::now();
    if (!engine->Run(rgba, &out)) {
      std::fprintf(stderr, "spike_bench: Run %d failed\n", r);
      return 1;
    }
    runs_ms.push_back(ElapsedMs(t));
  }
  const MemSample mem_steady = SampleMem();

  std::vector<double> sorted = runs_ms;
  std::sort(sorted.begin(), sorted.end());
  const double median_ms = sorted[sorted.size() / 2];
  const double min_ms = sorted.front();
  const double max_ms = sorted.back();

  std::printf("{\"cold_init_ms\": %.3f, \"first_page_ms\": %.3f, \"runs\": %d, "
              "\"median_page_ms\": %.3f, \"min_page_ms\": %.3f, \"max_page_ms\": %.3f, "
              "\"light\": %s, \"num_images\": %zu, \"mem\": {",
              cold_init_ms, first_page_ms, total_runs, median_ms, min_ms, max_ms, light ? "true" : "false",
              paths.size());
  PrintMemJson("after_start", mem_start, true);
  PrintMemJson("after_init", mem_init, true);
  PrintMemJson("after_first_page", mem_first, true);
  PrintMemJson("steady_state", mem_steady, false);
  std::printf("}, \"resolutions\": [");
  for (size_t i = 0; i < resolutions.size(); i++) {
    std::printf("%s\"%s\"", i ? ", " : "", resolutions[i].c_str());
  }
  std::printf("], \"runs_ms\": [");
  for (size_t i = 0; i < runs_ms.size(); i++) {
    std::printf("%s%.3f", i ? ", " : "", runs_ms[i]);
  }
  std::printf("], \"images\": [");
  for (size_t i = 0; i < paths.size(); i++) {
    std::printf("%s\"%s\"", i ? ", " : "", JsonEscape(paths[i]).c_str());
  }
  std::printf("]}\n");
  return 0;
}
