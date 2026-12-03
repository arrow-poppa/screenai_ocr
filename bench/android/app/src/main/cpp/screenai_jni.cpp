// SPDX-License-Identifier: MPL-2.0
// Minimal JNI bridge for libchromescreenai.so on Android arm64-v8a.
#include <android/log.h>
#include <dlfcn.h>
#include <jni.h>
#include <malloc.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#ifndef M_PURGE
#define M_PURGE (-101)
#endif

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "ScreenAiJni", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "ScreenAiJni", __VA_ARGS__)

namespace {

struct SkBitmap {
  void* pixel_ref;
  const uint8_t* pixels;
  size_t row_bytes;
  void* color_space;
  int32_t color_type;
  int32_t alpha_type;
  int32_t width;
  int32_t height;
};

constexpr int32_t kRGBA_8888 = 4;

using SizeFn = uint32_t (*)(const char*);
using ContentFn = void (*)(const char*, uint32_t, char*);
using SetFileContentFunctionsFn = void (*)(SizeFn, ContentFn);
using InitOCRUsingCallbackFn = bool (*)();
using SetOCRLightModeFn = void (*)(bool);
using PerformOCRFn = char* (*)(const SkBitmap*, uint32_t*);
using FreeCharArrayFn = void (*)(char*);
using UninitializeOCRFn = void (*)();
using GetLibraryVersionFn = void (*)(uint32_t*, uint32_t*);

std::mutex g_mu;
void* g_lib = nullptr;
std::string g_model_dir;

SetFileContentFunctionsFn p_set_callbacks = nullptr;
InitOCRUsingCallbackFn p_init = nullptr;
SetOCRLightModeFn p_set_light = nullptr;
PerformOCRFn p_perform = nullptr;
FreeCharArrayFn p_free_char = nullptr;
UninitializeOCRFn p_uninit = nullptr;
GetLibraryVersionFn p_get_version = nullptr;

uint32_t FileSizeCallback(const char* rel_path) {
  if (!rel_path) return 0;
  std::string full = g_model_dir + "/" + rel_path;
  FILE* f = std::fopen(full.c_str(), "rb");
  if (!f) return 0;
  if (std::fseek(f, 0, SEEK_END) != 0) {
    std::fclose(f);
    return 0;
  }
  long sz = std::ftell(f);
  std::fclose(f);
  return sz > 0 ? static_cast<uint32_t>(sz) : 0;
}

void FileContentCallback(const char* rel_path, uint32_t size, char* buf) {
  if (!rel_path || !buf || size == 0) return;
  std::string full = g_model_dir + "/" + rel_path;
  FILE* f = std::fopen(full.c_str(), "rb");
  if (!f) return;
  std::fread(buf, 1, size, f);
  std::fclose(f);
}

std::string JStringToStd(JNIEnv* env, jstring s) {
  if (!s) return "";
  const char* c = env->GetStringUTFChars(s, nullptr);
  std::string out(c ? c : "");
  if (c) env->ReleaseStringUTFChars(s, c);
  return out;
}

long ParseProcStatusKb(const char* key) {
  std::ifstream in("/proc/self/status");
  std::string line;
  const size_t key_len = std::strlen(key);
  while (std::getline(in, line)) {
    if (line.compare(0, key_len, key) == 0) {
      long val = 0;
      if (std::sscanf(line.c_str() + key_len, "%ld", &val) == 1) {
        return val;
      }
    }
  }
  return -1;
}

}  // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_dev_screenai_bench_ScreenAiNative_nativeLoadLibrary(
    JNIEnv* env, jclass, jstring jpath) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (g_lib) return JNI_TRUE;
  std::string path = JStringToStd(env, jpath);
  g_lib = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
  if (!g_lib) {
    LOGE("dlopen(%s) failed: %s", path.c_str(), dlerror());
    return JNI_FALSE;
  }
  p_set_callbacks = reinterpret_cast<SetFileContentFunctionsFn>(
      dlsym(g_lib, "SetFileContentFunctions"));
  p_init = reinterpret_cast<InitOCRUsingCallbackFn>(
      dlsym(g_lib, "InitOCRUsingCallback"));
  p_set_light = reinterpret_cast<SetOCRLightModeFn>(
      dlsym(g_lib, "SetOCRLightMode"));
  p_perform = reinterpret_cast<PerformOCRFn>(
      dlsym(g_lib, "PerformOCR"));
  p_free_char = reinterpret_cast<FreeCharArrayFn>(
      dlsym(g_lib, "FreeLibraryAllocatedCharArray"));
  p_uninit = reinterpret_cast<UninitializeOCRFn>(
      dlsym(g_lib, "UninitializeOCR"));
  p_get_version = reinterpret_cast<GetLibraryVersionFn>(
      dlsym(g_lib, "GetLibraryVersion"));

  if (!p_set_callbacks || !p_init || !p_set_light || !p_perform ||
      !p_free_char || !p_uninit) {
    LOGE("Missing required symbols in %s", path.c_str());
    dlclose(g_lib);
    g_lib = nullptr;
    return JNI_FALSE;
  }
  LOGI("Loaded %s successfully", path.c_str());
  return JNI_TRUE;
}

JNIEXPORT void JNICALL
Java_dev_screenai_bench_ScreenAiNative_nativeSetEnv(
    JNIEnv* env, jclass, jstring jname, jstring jval) {
  std::string name = JStringToStd(env, jname);
  if (name.empty()) return;
  if (!jval) {
    unsetenv(name.c_str());
  } else {
    std::string val = JStringToStd(env, jval);
    if (val.empty()) {
      unsetenv(name.c_str());
    } else {
      setenv(name.c_str(), val.c_str(), 1);
    }
  }
}

JNIEXPORT jboolean JNICALL
Java_dev_screenai_bench_ScreenAiNative_nativeInit(
    JNIEnv* env, jclass, jstring jmodelDir) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (!g_lib || !p_set_callbacks || !p_init) return JNI_FALSE;
  g_model_dir = JStringToStd(env, jmodelDir);
  p_set_callbacks(&FileSizeCallback, &FileContentCallback);
  bool ok = p_init();
  return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_dev_screenai_bench_ScreenAiNative_nativeSetLightMode(
    JNIEnv*, jclass, jboolean light) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (p_set_light) p_set_light(light == JNI_TRUE);
}

JNIEXPORT jbyteArray JNICALL
Java_dev_screenai_bench_ScreenAiNative_nativePerformOcr(
    JNIEnv* env, jclass, jbyteArray jrgba, jint width, jint height) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (!g_lib || !p_perform || !p_free_char || !jrgba || width <= 0 || height <= 0) {
    return nullptr;
  }
  jsize len = env->GetArrayLength(jrgba);
  if (len < width * height * 4) return nullptr;

  jbyte* pixels = env->GetByteArrayElements(jrgba, nullptr);
  if (!pixels) return nullptr;

  SkBitmap bm{};
  bm.pixel_ref = nullptr;
  bm.pixels = reinterpret_cast<const uint8_t*>(pixels);
  bm.row_bytes = static_cast<size_t>(width) * 4;
  bm.color_space = nullptr;
  bm.color_type = kRGBA_8888;
  bm.alpha_type = 1;
  bm.width = width;
  bm.height = height;

  uint32_t out_len = 0;
  char* out_ptr = p_perform(&bm, &out_len);
  env->ReleaseByteArrayElements(jrgba, pixels, JNI_ABORT);

  if (!out_ptr) return nullptr;
  jbyteArray res = env->NewByteArray(static_cast<jsize>(out_len));
  if (res && out_len > 0) {
    env->SetByteArrayRegion(res, 0, static_cast<jsize>(out_len),
                            reinterpret_cast<const jbyte*>(out_ptr));
  }
  p_free_char(out_ptr);
  return res;
}

JNIEXPORT void JNICALL
Java_dev_screenai_bench_ScreenAiNative_nativeUninit(JNIEnv*, jclass) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (p_uninit) p_uninit();
}

JNIEXPORT jint JNICALL
Java_dev_screenai_bench_ScreenAiNative_nativeMalloptPurge(JNIEnv*, jclass) {
  return mallopt(M_PURGE, 0);
}

JNIEXPORT jstring JNICALL
Java_dev_screenai_bench_ScreenAiNative_nativeGetVersion(JNIEnv* env, jclass) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (!p_get_version) return env->NewStringUTF("unknown");
  uint32_t major = 0, minor = 0;
  p_get_version(&major, &minor);
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%u.%02u", major, minor);
  return env->NewStringUTF(buf);
}

JNIEXPORT jlongArray JNICALL
Java_dev_screenai_bench_ScreenAiNative_nativeGetProcStatusKb(JNIEnv* env, jclass) {
  jlong vals[2] = {
      static_cast<jlong>(ParseProcStatusKb("VmRSS:")),
      static_cast<jlong>(ParseProcStatusKb("VmHWM:")),
  };
  jlongArray arr = env->NewLongArray(2);
  if (arr) env->SetLongArrayRegion(arr, 0, 2, vals);
  return arr;
}

}  // extern "C"
