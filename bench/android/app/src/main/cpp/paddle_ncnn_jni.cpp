// SPDX-License-Identifier: MPL-2.0
// JNI bindings for shared PP-OCR pre/post-processing and Tencent NCNN FP16 inference.
#include <android/log.h>
#include <jni.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "cpu.h"
#include "net.h"
#include "ppocr_common.h"

#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "PaddleNcnnJni", __VA_ARGS__)

namespace {

using Clock = std::chrono::steady_clock;

double MsSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string JStringToStd(JNIEnv* env, jstring js) {
  if (!js) return "";
  const char* c = env->GetStringUTFChars(js, nullptr);
  std::string s(c ? c : "");
  if (c) env->ReleaseStringUTFChars(js, c);
  return s;
}

std::vector<std::string> JStringArrayToVec(JNIEnv* env, jobjectArray arr) {
  std::vector<std::string> out;
  if (!arr) return out;
  const jsize n = env->GetArrayLength(arr);
  out.reserve(static_cast<size_t>(n));
  for (jsize i = 0; i < n; ++i) {
    auto js = static_cast<jstring>(env->GetObjectArrayElement(arr, i));
    out.push_back(JStringToStd(env, js));
    if (js) env->DeleteLocalRef(js);
  }
  return out;
}

struct NcnnNetHandle {
  ncnn::Net net;
  std::string input_name;
  std::string output_name;
  int num_threads = 2;
};

}  // namespace

extern "C" {

// ---- Shared PP-OCR pre/post JNI (used by Paddle ORT so ORT and NCNN share identical code) ----

JNIEXPORT jfloatArray JNICALL
Java_dev_screenai_bench_PpocrNative_nativeDetPreprocess(
    JNIEnv* env, jclass, jbyteArray jrgba, jint origW, jint origH, jint maxSide,
    jfloatArray jmean, jfloatArray jstd, jboolean bgr, jintArray joutDims) {
  if (!jrgba || !jmean || !jstd || !joutDims) return nullptr;
  jbyte* rgba = env->GetByteArrayElements(jrgba, nullptr);
  float mean[3], stdv[3];
  env->GetFloatArrayRegion(jmean, 0, 3, mean);
  env->GetFloatArrayRegion(jstd, 0, 3, stdv);

  std::vector<float> nchw;
  int rw = 0, rh = 0;
  ppocr::PrepareDetInput(reinterpret_cast<const uint8_t*>(rgba), origW, origH, maxSide,
                         mean, stdv, bgr == JNI_TRUE, &nchw, &rw, &rh);
  env->ReleaseByteArrayElements(jrgba, rgba, JNI_ABORT);

  jint dims[2] = {rw, rh};
  env->SetIntArrayRegion(joutDims, 0, 2, dims);

  jfloatArray res = env->NewFloatArray(static_cast<jsize>(nchw.size()));
  if (res) env->SetFloatArrayRegion(res, 0, static_cast<jsize>(nchw.size()), nchw.data());
  return res;
}

JNIEXPORT jintArray JNICALL
Java_dev_screenai_bench_PpocrNative_nativeDetPostprocess(
    JNIEnv* env, jclass, jfloatArray jprob, jint mapW, jint mapH, jint origW, jint origH) {
  if (!jprob) return nullptr;
  jfloat* prob = env->GetFloatArrayElements(jprob, nullptr);
  auto boxes = ppocr::PostprocessDetDb(prob, mapW, mapH, origW, origH);
  env->ReleaseFloatArrayElements(jprob, prob, JNI_ABORT);

  std::vector<jint> flat;
  flat.reserve(boxes.size() * 4);
  for (const auto& b : boxes) {
    flat.push_back(b.x0);
    flat.push_back(b.y0);
    flat.push_back(b.x1);
    flat.push_back(b.y1);
  }
  jintArray res = env->NewIntArray(static_cast<jsize>(flat.size()));
  if (res && !flat.empty()) env->SetIntArrayRegion(res, 0, static_cast<jsize>(flat.size()), flat.data());
  return res;
}

JNIEXPORT jfloatArray JNICALL
Java_dev_screenai_bench_PpocrNative_nativeRecPreprocess(
    JNIEnv* env, jclass, jbyteArray jrgba, jint origW, jint origH,
    jint x0, jint y0, jint x1, jint y1, jint targetH, jint maxW,
    jfloatArray jmean, jfloatArray jstd, jboolean bgr, jintArray joutW) {
  if (!jrgba || !jmean || !jstd || !joutW) return nullptr;
  jbyte* rgba = env->GetByteArrayElements(jrgba, nullptr);
  float mean[3], stdv[3];
  env->GetFloatArrayRegion(jmean, 0, 3, mean);
  env->GetFloatArrayRegion(jstd, 0, 3, stdv);

  std::vector<float> nchw;
  int out_w = 0;
  ppocr::PrepareRecCrop(reinterpret_cast<const uint8_t*>(rgba), origW, origH,
                        ppocr::DetBox{x0, y0, x1, y1}, targetH, maxW,
                        mean, stdv, bgr == JNI_TRUE, &nchw, &out_w);
  env->ReleaseByteArrayElements(jrgba, rgba, JNI_ABORT);

  jint wval[1] = {out_w};
  env->SetIntArrayRegion(joutW, 0, 1, wval);

  jfloatArray res = env->NewFloatArray(static_cast<jsize>(nchw.size()));
  if (res) env->SetFloatArrayRegion(res, 0, static_cast<jsize>(nchw.size()), nchw.data());
  return res;
}

JNIEXPORT jstring JNICALL
Java_dev_screenai_bench_PpocrNative_nativeCtcDecode(
    JNIEnv* env, jclass, jfloatArray jlogits, jint steps, jint classes, jobjectArray jdict) {
  if (!jlogits || !jdict) return env->NewStringUTF("");
  auto dict = JStringArrayToVec(env, jdict);
  jfloat* logits = env->GetFloatArrayElements(jlogits, nullptr);
  std::string text = ppocr::DecodeCtcGreedy(logits, steps, classes, dict);
  env->ReleaseFloatArrayElements(jlogits, logits, JNI_ABORT);
  return env->NewStringUTF(text.c_str());
}

// ---- Tencent NCNN FP16 engine JNI ----

JNIEXPORT void JNICALL
Java_dev_screenai_bench_PpocrNative_nativeNcnnSetPowersave(JNIEnv*, jclass, jint powersave) {
  ncnn::set_cpu_powersave(powersave);
}

JNIEXPORT jint JNICALL
Java_dev_screenai_bench_PpocrNative_nativeNcnnGetBigCpuCount(JNIEnv*, jclass) {
  return static_cast<jint>(ncnn::get_big_cpu_count());
}

JNIEXPORT jlong JNICALL
Java_dev_screenai_bench_PpocrNative_nativeNcnnLoad(
    JNIEnv* env, jclass, jstring jparamPath, jstring jbinPath, jint numThreads, jint openmpBlocktime) {
  auto handle = std::make_unique<NcnnNetHandle>();
  handle->num_threads = numThreads > 0 ? numThreads : 2;
  handle->net.opt.use_vulkan_compute = false;
  handle->net.opt.num_threads = handle->num_threads;
  handle->net.opt.use_fp16_packed = true;
  handle->net.opt.use_fp16_storage = true;
  handle->net.opt.use_fp16_arithmetic = true;
  if (openmpBlocktime >= 0) {
    handle->net.opt.openmp_blocktime = openmpBlocktime;
  }

  const std::string param_path = JStringToStd(env, jparamPath);
  const std::string bin_path = JStringToStd(env, jbinPath);
  if (handle->net.load_param(param_path.c_str()) != 0) {
    LOGE("ncnn load_param failed: %s", param_path.c_str());
    return 0;
  }
  if (handle->net.load_model(bin_path.c_str()) != 0) {
    LOGE("ncnn load_model failed: %s", bin_path.c_str());
    return 0;
  }
  const auto in_names = handle->net.input_names();
  const auto out_names = handle->net.output_names();
  if (in_names.empty() || out_names.empty()) {
    LOGE("ncnn model has empty input/output names: %s", param_path.c_str());
    return 0;
  }
  handle->input_name = in_names[0];
  handle->output_name = out_names[0];
  return reinterpret_cast<jlong>(handle.release());
}

JNIEXPORT void JNICALL
Java_dev_screenai_bench_PpocrNative_nativeNcnnClose(JNIEnv*, jclass, jlong ptr) {
  if (ptr != 0) {
    auto* handle = reinterpret_cast<NcnnNetHandle*>(ptr);
    handle->net.clear();
    delete handle;
  }
}

JNIEXPORT jobjectArray JNICALL
Java_dev_screenai_bench_PpocrNative_nativeNcnnRunPage(
    JNIEnv* env, jclass, jlong detPtr, jlong recPtr,
    jbyteArray jrgba, jint origW, jint origH, jint detMaxSide, jint recH, jint recMaxW,
    jfloatArray jdetMean, jfloatArray jdetStd, jboolean detBgr,
    jfloatArray jrecMean, jfloatArray jrecStd, jboolean recBgr,
    jobjectArray jdict, jint parallelExtractors, jdoubleArray jstageMs, jintArray jrecStats, jobjectArray jmismatchOut) {
  auto* det = reinterpret_cast<NcnnNetHandle*>(detPtr);
  auto* rec = reinterpret_cast<NcnnNetHandle*>(recPtr);
  jclass str_cls = env->FindClass("java/lang/String");
  if (!det || !rec || !jrgba || !jdict || !jstageMs) {
    return env->NewObjectArray(0, str_cls, nullptr);
  }

  float det_mean[3], det_std[3], rec_mean[3], rec_std[3];
  env->GetFloatArrayRegion(jdetMean, 0, 3, det_mean);
  env->GetFloatArrayRegion(jdetStd, 0, 3, det_std);
  env->GetFloatArrayRegion(jrecMean, 0, 3, rec_mean);
  env->GetFloatArrayRegion(jrecStd, 0, 3, rec_std);
  auto dict = JStringArrayToVec(env, jdict);

  jbyte* rgba_bytes = env->GetByteArrayElements(jrgba, nullptr);
  const auto* rgba = reinterpret_cast<const uint8_t*>(rgba_bytes);

  double pre_ms = 0.0, det_inf_ms = 0.0, det_post_ms = 0.0, rec_inf_ms = 0.0;
  double rec_post_copy_ms = 0.0, rec_post_decode_ms = 0.0;
  int rec_box_count = 0, rec_classes = 0, rec_steps_sum = 0, rec_steps_max = 0;
  std::string mismatch_note;
  auto record_mismatch = [&](const char* stage, const ncnn::Mat& m, size_t need) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "NCNN output layout mismatch (%s): dims=%d w=%d h=%d c=%d elemsize=%zu elempack=%d total=%zu need=%zu",
                  stage, m.dims, m.w, m.h, m.c, m.elemsize, m.elempack, m.total(), need);
    LOGE("%s", buf);
    if (mismatch_note.empty()) mismatch_note = buf;
  };

  // 1. Det preprocess (shared C++ + building ncnn::Mat input including channel copy)
  auto t0 = Clock::now();
  std::vector<float> det_nchw;
  int rw = 0, rh = 0;
  ppocr::PrepareDetInput(rgba, origW, origH, detMaxSide, det_mean, det_std, detBgr == JNI_TRUE,
                         &det_nchw, &rw, &rh);
  ncnn::Mat det_in(rw, rh, 3);
  const size_t det_hw = static_cast<size_t>(rw) * rh;
  for (int c = 0; c < 3; ++c) {
    std::memcpy(det_in.channel(c), det_nchw.data() + c * det_hw, det_hw * sizeof(float));
  }
  pre_ms += MsSince(t0);

  // 2. Det inference ONLY (NCNN ex.extract)
  t0 = Clock::now();
  ncnn::Mat det_out;
  {
    ncnn::Extractor ex = det->net.create_extractor();
    ex.input(det->input_name.c_str(), det_in);
    ex.extract(det->output_name.c_str(), det_out);
  }
  det_inf_ms += MsSince(t0);

  // 3. Det postprocess (output copy + shared C++ DB postprocess)
  t0 = Clock::now();
  std::vector<ppocr::DetBox> boxes;
  const size_t det_need = (det_out.w > 0 && det_out.h > 0)
      ? static_cast<size_t>(det_out.w) * static_cast<size_t>(det_out.h)
      : 0;
  if (det_out.dims >= 2 && det_out.elempack == 1 && det_out.elemsize == sizeof(float) &&
      det_need > 0 && det_out.total() >= det_need) {
    std::vector<float> prob_map(det_need);
    const ncnn::Mat plane0 = (det_out.dims >= 3) ? det_out.channel(0) : det_out;
    if (plane0.data != nullptr && plane0.total() >= det_need) {
      std::memcpy(prob_map.data(), plane0.data, det_need * sizeof(float));
      boxes = ppocr::PostprocessDetDb(prob_map.data(), det_out.w, det_out.h, origW, origH);
    } else {
      record_mismatch("det_plane0", det_out, det_need);
    }
  } else {
    record_mismatch("det_out", det_out, det_need);
  }
  det_post_ms += MsSince(t0);

  auto decode_rec_mat = [&](const ncnn::Mat& rec_out, std::vector<std::string>& out_lines) {
    const size_t rec_need = (rec_out.w > 1 && rec_out.h > 0)
        ? static_cast<size_t>(rec_out.h) * static_cast<size_t>(rec_out.w)
        : 0;
    if (rec_out.dims < 2 || rec_out.elempack != 1 || rec_out.elemsize != sizeof(float) ||
        rec_need == 0 || rec_out.total() < rec_need) {
      record_mismatch("rec_out", rec_out, rec_need);
      return;
    }
    const ncnn::Mat m2d = (rec_out.dims >= 3) ? rec_out.channel(0) : rec_out;
    if (m2d.data == nullptr || m2d.h <= 0 || m2d.w <= 1 ||
        m2d.total() < static_cast<size_t>(m2d.h) * static_cast<size_t>(m2d.w)) {
      record_mismatch("rec_plane0", rec_out, rec_need);
      return;
    }
    const int steps = m2d.h;
    const int classes = m2d.w;
    rec_box_count++;
    rec_classes = classes;
    rec_steps_sum += steps;
    if (steps > rec_steps_max) rec_steps_max = steps;

    auto tc = Clock::now();
    std::vector<float> logits(static_cast<size_t>(steps) * classes);
    for (int s = 0; s < steps; ++s) {
      std::memcpy(logits.data() + static_cast<size_t>(s) * classes, m2d.row(s),
                  static_cast<size_t>(classes) * sizeof(float));
    }
    rec_post_copy_ms += MsSince(tc);

    auto td = Clock::now();
    std::string text = ppocr::DecodeCtcGreedy(logits.data(), steps, classes, dict);
    if (!text.empty()) out_lines.push_back(std::move(text));
    rec_post_decode_ms += MsSince(td);
  };

  // 4. Rec loop: sequential (1 line/run) or 2 parallel extractors on the same ncnn::Net
  std::vector<std::string> lines;
  lines.reserve(boxes.size());

  if (parallelExtractors >= 2 && boxes.size() > 1) {
    t0 = Clock::now();
    std::vector<ncnn::Mat> rec_ins;
    rec_ins.reserve(boxes.size());
    std::vector<float> tmp_nchw;
    for (size_t i = 0; i < boxes.size(); ++i) {
      int tw = 0;
      ppocr::PrepareRecCrop(rgba, origW, origH, boxes[i], recH, recMaxW, rec_mean, rec_std,
                            recBgr == JNI_TRUE, &tmp_nchw, &tw);
      if (tw > 0 && tmp_nchw.size() >= static_cast<size_t>(3) * tw * recH) {
        ncnn::Mat rec_in(tw, recH, 3);
        const size_t rec_hw = static_cast<size_t>(tw) * recH;
        for (int c = 0; c < 3; ++c) {
          std::memcpy(rec_in.channel(c), tmp_nchw.data() + c * rec_hw, rec_hw * sizeof(float));
        }
        rec_ins.push_back(rec_in);
      }
    }
    pre_ms += MsSince(t0);

    if (!rec_ins.empty()) {
      t0 = Clock::now();
      std::vector<ncnn::Mat> rec_outs(rec_ins.size());
      std::atomic<size_t> next_idx{0};

      auto worker = [&]() {
        while (true) {
          const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
          if (i >= rec_ins.size()) break;
          ncnn::Extractor ex = rec->net.create_extractor();
          ex.input(rec->input_name.c_str(), rec_ins[i]);
          ex.extract(rec->output_name.c_str(), rec_outs[i]);
        }
      };

      std::thread th0(worker);
      std::thread th1(worker);
      th0.join();
      th1.join();
      rec_inf_ms += MsSince(t0);

      for (const auto& rec_out : rec_outs) {
        decode_rec_mat(rec_out, lines);
      }
    }
  } else {
    std::vector<float> rec_nchw;
    for (const auto& box : boxes) {
      t0 = Clock::now();
      int tw = 0;
      ppocr::PrepareRecCrop(rgba, origW, origH, box, recH, recMaxW, rec_mean, rec_std,
                            recBgr == JNI_TRUE, &rec_nchw, &tw);
      if (tw <= 0 || rec_nchw.size() < static_cast<size_t>(3) * tw * recH) {
        pre_ms += MsSince(t0);
        continue;
      }
      ncnn::Mat rec_in(tw, recH, 3);
      const size_t rec_hw = static_cast<size_t>(tw) * recH;
      for (int c = 0; c < 3; ++c) {
        std::memcpy(rec_in.channel(c), rec_nchw.data() + c * rec_hw, rec_hw * sizeof(float));
      }
      pre_ms += MsSince(t0);

      t0 = Clock::now();
      ncnn::Mat rec_out;
      {
        ncnn::Extractor ex = rec->net.create_extractor();
        ex.input(rec->input_name.c_str(), rec_in);
        ex.extract(rec->output_name.c_str(), rec_out);
      }
      rec_inf_ms += MsSince(t0);

      decode_rec_mat(rec_out, lines);
    }
  }

  env->ReleaseByteArrayElements(jrgba, rgba_bytes, JNI_ABORT);

  const double rec_post_ms = rec_post_copy_ms + rec_post_decode_ms;
  double stages[7] = {pre_ms, det_inf_ms, det_post_ms, rec_inf_ms, rec_post_ms, rec_post_copy_ms, rec_post_decode_ms};
  const jsize stageLen = std::min<jsize>(7, env->GetArrayLength(jstageMs));
  env->SetDoubleArrayRegion(jstageMs, 0, stageLen, stages);

  if (jrecStats && env->GetArrayLength(jrecStats) >= 4) {
    jint stats[4] = {rec_box_count, rec_classes, rec_steps_sum, rec_steps_max};
    env->SetIntArrayRegion(jrecStats, 0, 4, stats);
  }
  if (jmismatchOut && env->GetArrayLength(jmismatchOut) >= 1 && !mismatch_note.empty()) {
    jstring jnote = env->NewStringUTF(mismatch_note.c_str());
    env->SetObjectArrayElement(jmismatchOut, 0, jnote);
    env->DeleteLocalRef(jnote);
  }

  jobjectArray out_arr = env->NewObjectArray(static_cast<jsize>(lines.size()), str_cls, nullptr);
  for (size_t i = 0; i < lines.size(); ++i) {
    jstring js = env->NewStringUTF(lines[i].c_str());
    env->SetObjectArrayElement(out_arr, static_cast<jsize>(i), js);
    env->DeleteLocalRef(js);
  }
  return out_arr;
}

}  // extern "C"
