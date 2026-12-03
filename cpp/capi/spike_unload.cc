// SPDX-License-Identifier: MPL-2.0
// Standalone C API benchmark, in-process unload, and helper-process driver.
// Loads any libchromescreenai.so (original or ours) via dlopen(..., RTLD_LAZY)
// with zero TFLite statically linked into this binary.
//
// Modes:
//   spike_unload bench  <lib> <model_dir> <light:0|1> <runs> <images...>
//   spike_unload unload <lib> <model_dir> <image> [--mallopt]
//   spike_unload helper <lib> <model_dir> <image>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <malloc.h>
#include <string>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace {

struct SkBitmap {
  void* pixel_ref;
  const uint8_t* pixels;
  size_t row_bytes;
  void* color_space;
  int32_t color_type;
  int32_t alpha_type;
  int32_t width, height;
  uint32_t flags;
};

using SizeFn = uint32_t (*)(const char* relative_path);
using ContentFn = void (*)(const char* relative_path, uint32_t size, char* buffer);

struct ScreenAiApi {
  void* handle = nullptr;
  void (*SetFileContentFunctions)(SizeFn, ContentFn) = nullptr;
  void (*EnableDebugMode)() = nullptr;
  bool (*InitOCRUsingCallback)() = nullptr;
  void (*SetOCRLightMode)(bool) = nullptr;
  void (*UninitializeOCR)() = nullptr;
  char* (*PerformOCR)(const SkBitmap*, uint32_t*) = nullptr;
  void (*FreeLibraryAllocatedCharArray)(char*) = nullptr;

  bool Load(const char* path) {
    handle = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (!handle) {
      std::fprintf(stderr, "dlopen failed for %s: %s\n", path, dlerror());
      return false;
    }
    auto sym = [&](const char* name) -> void* {
      void* p = dlsym(handle, name);
      if (!p) std::fprintf(stderr, "dlsym failed for %s: %s\n", name, dlerror());
      return p;
    };
    SetFileContentFunctions = reinterpret_cast<decltype(SetFileContentFunctions)>(sym("SetFileContentFunctions"));
    EnableDebugMode = reinterpret_cast<decltype(EnableDebugMode)>(dlsym(handle, "EnableDebugMode"));
    InitOCRUsingCallback = reinterpret_cast<decltype(InitOCRUsingCallback)>(sym("InitOCRUsingCallback"));
    SetOCRLightMode = reinterpret_cast<decltype(SetOCRLightMode)>(sym("SetOCRLightMode"));
    UninitializeOCR = reinterpret_cast<decltype(UninitializeOCR)>(sym("UninitializeOCR"));
    PerformOCR = reinterpret_cast<decltype(PerformOCR)>(sym("PerformOCR"));
    FreeLibraryAllocatedCharArray =
        reinterpret_cast<decltype(FreeLibraryAllocatedCharArray)>(sym("FreeLibraryAllocatedCharArray"));
    return SetFileContentFunctions && InitOCRUsingCallback && SetOCRLightMode && UninitializeOCR && PerformOCR &&
           FreeLibraryAllocatedCharArray;
  }
};

std::string g_model_dir;

uint32_t FileSizeCb(const char* rel) {
  std::string full = g_model_dir + "/" + rel;
  struct stat st {};
  const uint32_t sz = (stat(full.c_str(), &st) == 0) ? static_cast<uint32_t>(st.st_size) : 0;
  if (std::getenv("SPIKE_DEBUG_CB")) {
    std::fprintf(stderr, "[cb] size(%s) -> %u\n", rel, sz);
  }
  return sz;
}

void FileContentCb(const char* rel, uint32_t size, char* buf) {
  std::string full = g_model_dir + "/" + rel;
  std::ifstream f(full, std::ios::binary);
  if (f) f.read(buf, size);
}

struct MemSample {
  long vm_rss_kb = -1;
  long vm_hwm_kb = -1;
  long ru_maxrss_kb = -1;
};

MemSample SampleMem() {
  MemSample s;
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("VmRSS:", 0) == 0) std::sscanf(line.c_str() + 6, "%ld", &s.vm_rss_kb);
    if (line.rfind("VmHWM:", 0) == 0) std::sscanf(line.c_str() + 6, "%ld", &s.vm_hwm_kb);
  }
  struct rusage ru {};
  if (getrusage(RUSAGE_SELF, &ru) == 0) s.ru_maxrss_kb = ru.ru_maxrss;
  return s;
}

void PrintMemJson(const char* name, const MemSample& s, bool comma) {
  std::printf("\"%s\": {\"vm_rss_kb\": %ld, \"vm_hwm_kb\": %ld, \"ru_maxrss_kb\": %ld}%s",
              name, s.vm_rss_kb, s.vm_hwm_kb, s.ru_maxrss_kb, comma ? ", " : "");
}

double ElapsedMs(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool RunOcrOnFile(const ScreenAiApi& api, const std::string& path, std::string* out_bytes, double* ocr_ms,
                  std::string* res_out) {
  int w = 0, h = 0, ch = 0;
  unsigned char* pixels = stbi_load(path.c_str(), &w, &h, &ch, 4);
  if (!pixels) {
    std::fprintf(stderr, "stbi_load failed for %s\n", path.c_str());
    return false;
  }
  if (res_out) *res_out = std::to_string(w) + "x" + std::to_string(h);
  SkBitmap bm{};
  bm.pixels = pixels;
  bm.row_bytes = static_cast<size_t>(w) * 4;
  bm.color_type = 4;  // kRGBA_8888
  bm.alpha_type = 1;
  bm.width = w;
  bm.height = h;
  uint32_t len = 0;
  const auto t0 = std::chrono::steady_clock::now();
  char* raw = api.PerformOCR(&bm, &len);
  const double ms = ElapsedMs(t0);
  stbi_image_free(pixels);
  if (ocr_ms) *ocr_ms = ms;
  if (!raw) return false;
  if (out_bytes) out_bytes->assign(raw, len);
  api.FreeLibraryAllocatedCharArray(raw);
  return true;
}

int ModeBench(int argc, char** argv) {
  if (argc < 7) {
    std::fprintf(stderr, "usage: %s bench <lib> <model_dir> <light:0|1> <runs> <images...>\n", argv[0]);
    return 2;
  }
  const char* lib_path = argv[2];
  g_model_dir = argv[3];
  const bool light = std::atoi(argv[4]) != 0;
  const int total_runs = std::max(1, std::atoi(argv[5]));
  std::vector<std::string> paths;
  for (int i = 6; i < argc; i++) paths.emplace_back(argv[i]);

  const MemSample mem_start = SampleMem();

  ScreenAiApi api;
  if (!api.Load(lib_path)) return 1;
  if (std::getenv("SPIKE_DEBUG_CB") && api.EnableDebugMode) api.EnableDebugMode();
  api.SetFileContentFunctions(FileSizeCb, FileContentCb);
  api.SetOCRLightMode(light);
  const auto t_init = std::chrono::steady_clock::now();
  if (!api.InitOCRUsingCallback()) {
    std::fprintf(stderr, "InitOCRUsingCallback failed\n");
    return 1;
  }
  const double cold_init_ms = ElapsedMs(t_init);
  const MemSample mem_init = SampleMem();

  std::vector<std::string> resolutions(paths.size());
  double first_page_ms = 0.0;
  std::string out;
  if (!RunOcrOnFile(api, paths[0], &out, &first_page_ms, &resolutions[0])) return 1;
  out.clear();
  out.shrink_to_fit();
  const MemSample mem_first = SampleMem();

  std::vector<double> runs_ms;
  runs_ms.reserve(total_runs);
  for (int r = 0; r < total_runs; r++) {
    const size_t idx = static_cast<size_t>(r) % paths.size();
    double ms = 0.0;
    std::string res;
    if (!RunOcrOnFile(api, paths[idx], &out, &ms, &res)) return 1;
    if (resolutions[idx].empty()) resolutions[idx] = res;
    runs_ms.push_back(ms);
  }
  out.clear();
  out.shrink_to_fit();
  const MemSample mem_steady = SampleMem();

  api.UninitializeOCR();

  std::vector<double> sorted = runs_ms;
  std::sort(sorted.begin(), sorted.end());
  std::printf("{\"cold_init_ms\": %.3f, \"first_page_ms\": %.3f, \"runs\": %d, "
              "\"median_page_ms\": %.3f, \"min_page_ms\": %.3f, \"max_page_ms\": %.3f, "
              "\"light\": %s, \"num_images\": %zu, \"mem\": {",
              cold_init_ms, first_page_ms, total_runs, sorted[sorted.size() / 2], sorted.front(), sorted.back(),
              light ? "true" : "false", paths.size());
  PrintMemJson("after_start", mem_start, true);
  PrintMemJson("after_init", mem_init, true);
  PrintMemJson("after_first_page", mem_first, true);
  PrintMemJson("steady_state", mem_steady, false);
  std::printf("}, \"resolutions\": [");
  for (size_t i = 0; i < resolutions.size(); i++) {
    std::printf("%s\"%s\"", i ? ", " : "", resolutions[i].c_str());
  }
  std::printf("]}\n");
  return 0;
}

int ModeUnload(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s unload <lib> <model_dir> <image> [--mallopt]\n", argv[0]);
    return 2;
  }
  const char* lib_path = argv[2];
  g_model_dir = argv[3];
  const std::string image = argv[4];
  bool use_mallopt = false;
  for (int i = 5; i < argc; i++) {
    if (std::strcmp(argv[i], "--mallopt") == 0) use_mallopt = true;
  }
  if (use_mallopt) {
    mallopt(M_MMAP_THRESHOLD, 1 << 20);
    mallopt(M_ARENA_MAX, 2);
  }

  const MemSample mem_start = SampleMem();

  ScreenAiApi api;
  if (!api.Load(lib_path)) return 1;
  if (std::getenv("SPIKE_DEBUG_CB") && api.EnableDebugMode) api.EnableDebugMode();
  api.SetFileContentFunctions(FileSizeCb, FileContentCb);
  api.SetOCRLightMode(false);
  if (!api.InitOCRUsingCallback()) return 1;
  const MemSample mem_init = SampleMem();

  std::string out1;
  double ms1 = 0.0;
  std::string res;
  if (!RunOcrOnFile(api, image, &out1, &ms1, &res)) return 1;
  const MemSample mem_page1 = SampleMem();

  api.UninitializeOCR();
  const MemSample mem_uninit = SampleMem();

  malloc_trim(0);
  const MemSample mem_trim = SampleMem();

  if (!api.InitOCRUsingCallback()) return 1;
  std::string out2;
  double ms2 = 0.0;
  if (!RunOcrOnFile(api, image, &out2, &ms2, nullptr)) return 1;
  const MemSample mem_reinit_page2 = SampleMem();
  const bool identical = (out1 == out2) && !out1.empty();

  api.UninitializeOCR();
  malloc_trim(0);
  const MemSample mem_uninit2 = SampleMem();

  std::printf("{\"mallopt\": %s, \"resolution\": \"%s\", \"page1_ms\": %.3f, \"page2_ms\": %.3f, "
              "\"out_bytes\": %zu, \"reinit_identical\": %s, \"mem\": {",
              use_mallopt ? "true" : "false", res.c_str(), ms1, ms2, out1.size(), identical ? "true" : "false");
  PrintMemJson("proc_start", mem_start, true);
  PrintMemJson("after_init", mem_init, true);
  PrintMemJson("after_page1", mem_page1, true);
  PrintMemJson("after_uninit", mem_uninit, true);
  PrintMemJson("after_malloc_trim", mem_trim, true);
  PrintMemJson("after_reinit_page2", mem_reinit_page2, true);
  PrintMemJson("after_uninit2_trim", mem_uninit2, false);
  std::printf("}}\n");
  return identical ? 0 : 1;
}

struct ChildStats {
  long child_rss_kb;
  long child_hwm_kb;
  size_t out_bytes;
  int ok;
};

int ModeHelper(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s helper <lib> <model_dir> <image>\n", argv[0]);
    return 2;
  }
  const char* lib_path = argv[2];
  g_model_dir = argv[3];
  const std::string image = argv[4];

  const MemSample parent_before = SampleMem();

  int p_ready[2], p_go[2];
  if (pipe(p_ready) != 0 || pipe(p_go) != 0) return 1;

  pid_t pid = fork();
  if (pid < 0) return 1;
  if (pid == 0) {
    close(p_ready[0]);
    close(p_go[1]);
    ChildStats cs{0, 0, 0, 0};
    ScreenAiApi api;
    if (api.Load(lib_path)) {
      api.SetFileContentFunctions(FileSizeCb, FileContentCb);
      api.SetOCRLightMode(false);
      if (api.InitOCRUsingCallback()) {
        std::string out;
        if (RunOcrOnFile(api, image, &out, nullptr, nullptr)) {
          cs.out_bytes = out.size();
          cs.ok = 1;
        }
      }
    }
    MemSample m = SampleMem();
    cs.child_rss_kb = m.vm_rss_kb;
    cs.child_hwm_kb = m.vm_hwm_kb;
    (void)write(p_ready[1], &cs, sizeof(cs));
    char dummy = 0;
    (void)read(p_go[0], &dummy, 1);
    _exit(cs.ok ? 0 : 1);
  }

  close(p_ready[1]);
  close(p_go[0]);
  ChildStats cs{0, 0, 0, 0};
  if (read(p_ready[0], &cs, sizeof(cs)) != sizeof(cs)) return 1;
  const MemSample parent_during = SampleMem();
  char go = 1;
  (void)write(p_go[1], &go, 1);
  int status = 0;
  waitpid(pid, &status, 0);
  close(p_ready[0]);
  close(p_go[1]);
  const MemSample parent_after = SampleMem();

  std::printf("{\"child_ok\": %s, \"out_bytes\": %zu, \"child_rss_kb\": %ld, \"child_hwm_kb\": %ld, \"mem\": {",
              cs.ok ? "true" : "false", cs.out_bytes, cs.child_rss_kb, cs.child_hwm_kb);
  PrintMemJson("parent_before", parent_before, true);
  PrintMemJson("parent_during", parent_during, true);
  PrintMemJson("parent_after", parent_after, false);
  std::printf("}}\n");
  return cs.ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <bench|unload|helper> ...\n", argv[0]);
    return 2;
  }
  if (std::strcmp(argv[1], "bench") == 0) return ModeBench(argc, argv);
  if (std::strcmp(argv[1], "unload") == 0) return ModeUnload(argc, argv);
  if (std::strcmp(argv[1], "helper") == 0) return ModeHelper(argc, argv);
  std::fprintf(stderr, "unknown mode: %s\n", argv[1]);
  return 2;
}
