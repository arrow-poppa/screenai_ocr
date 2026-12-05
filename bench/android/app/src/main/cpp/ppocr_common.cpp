// SPDX-License-Identifier: MPL-2.0
// Shared PP-OCR pre/post-processing used by both Paddle ORT and Paddle NCNN.
#include "ppocr_common.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace ppocr {

namespace {

inline int ClampInt(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

void ResizeAndNormalizeRgba(const uint8_t* rgba, int src_stride_px,
                            int crop_x, int crop_y, int sw, int sh,
                            int dw, int dh,
                            const float mean[3], const float std[3], bool bgr,
                            std::vector<float>* out_nchw) {
  const size_t hw = static_cast<size_t>(dw) * static_cast<size_t>(dh);
  out_nchw->resize(3 * hw);
  float* c0 = out_nchw->data();
  float* c1 = c0 + hw;
  float* c2 = c1 + hw;

  const float inv_std0 = 1.0f / (std[0] * 255.0f);
  const float inv_std1 = 1.0f / (std[1] * 255.0f);
  const float inv_std2 = 1.0f / (std[2] * 255.0f);
  const float m0 = mean[0] * 255.0f;
  const float m1 = mean[1] * 255.0f;
  const float m2 = mean[2] * 255.0f;

  const float x_ratio = static_cast<float>(sw) / static_cast<float>(dw);
  const float y_ratio = static_cast<float>(sh) / static_cast<float>(dh);

  for (int y = 0; y < dh; ++y) {
    const float fy = (static_cast<float>(y) + 0.5f) * y_ratio - 0.5f;
    const int y0 = ClampInt(static_cast<int>(std::floor(fy)), 0, sh - 1);
    const int y1 = ClampInt(y0 + 1, 0, sh - 1);
    const float wy = std::max(0.0f, std::min(1.0f, fy - static_cast<float>(y0)));
    const uint8_t* row0 = rgba + (static_cast<size_t>(crop_y + y0) * src_stride_px + crop_x) * 4;
    const uint8_t* row1 = rgba + (static_cast<size_t>(crop_y + y1) * src_stride_px + crop_x) * 4;
    const size_t dst_row = static_cast<size_t>(y) * dw;

    for (int x = 0; x < dw; ++x) {
      const float fx = (static_cast<float>(x) + 0.5f) * x_ratio - 0.5f;
      const int x0 = ClampInt(static_cast<int>(std::floor(fx)), 0, sw - 1);
      const int x1 = ClampInt(x0 + 1, 0, sw - 1);
      const float wx = std::max(0.0f, std::min(1.0f, fx - static_cast<float>(x0)));

      const uint8_t* p00 = row0 + x0 * 4;
      const uint8_t* p10 = row0 + x1 * 4;
      const uint8_t* p01 = row1 + x0 * 4;
      const uint8_t* p11 = row1 + x1 * 4;

      float rgb[3];
      for (int ch = 0; ch < 3; ++ch) {
        const float top = static_cast<float>(p00[ch]) + (static_cast<float>(p10[ch]) - static_cast<float>(p00[ch])) * wx;
        const float bot = static_cast<float>(p01[ch]) + (static_cast<float>(p11[ch]) - static_cast<float>(p01[ch])) * wx;
        rgb[ch] = top + (bot - top) * wy;
      }
      const size_t idx = dst_row + x;
      if (bgr) {
        c0[idx] = (rgb[2] - m0) * inv_std0;
        c1[idx] = (rgb[1] - m1) * inv_std1;
        c2[idx] = (rgb[0] - m2) * inv_std2;
      } else {
        c0[idx] = (rgb[0] - m0) * inv_std0;
        c1[idx] = (rgb[1] - m1) * inv_std1;
        c2[idx] = (rgb[2] - m2) * inv_std2;
      }
    }
  }
}

}  // namespace

void PrepareDetInput(const uint8_t* rgba, int orig_w, int orig_h, int max_side,
                     const float mean[3], const float std[3], bool bgr,
                     std::vector<float>* out_nchw, int* out_w, int* out_h) {
  const int longest = std::max(orig_w, orig_h);
  const float ratio = longest > max_side ? static_cast<float>(max_side) / static_cast<float>(longest) : 1.0f;
  const int rw = std::max(32, static_cast<int>(std::lround((orig_w * ratio) / 32.0f)) * 32);
  const int rh = std::max(32, static_cast<int>(std::lround((orig_h * ratio) / 32.0f)) * 32);
  *out_w = rw;
  *out_h = rh;
  ResizeAndNormalizeRgba(rgba, orig_w, 0, 0, orig_w, orig_h, rw, rh, mean, std, bgr, out_nchw);
}

std::vector<DetBox> PostprocessDetDb(const float* prob_map, int map_w, int map_h,
                                     int orig_w, int orig_h,
                                     float thresh, float box_thresh, float unclip_ratio) {
  std::vector<DetBox> boxes;
  if (!prob_map || map_w <= 0 || map_h <= 0) return boxes;

  const int total = map_w * map_h;
  std::vector<uint8_t> visited(static_cast<size_t>(total), 0);
  std::vector<int> queue(static_cast<size_t>(total));

  const float scale_x = static_cast<float>(orig_w) / static_cast<float>(map_w);
  const float scale_y = static_cast<float>(orig_h) / static_cast<float>(map_h);

  for (int y = 0; y < map_h; ++y) {
    const int row_off = y * map_w;
    for (int x = 0; x < map_w; ++x) {
      const int start_idx = row_off + x;
      if (visited[start_idx] || prob_map[start_idx] < thresh) continue;

      int head = 0, tail = 0;
      queue[tail++] = start_idx;
      visited[start_idx] = 1;

      int min_x = x, max_x = x, min_y = y, max_y = y, area = 0;
      while (head < tail) {
        const int cur = queue[head++];
        const int cy = cur / map_w;
        const int cx = cur - cy * map_w;
        ++area;
        if (cx < min_x) min_x = cx;
        if (cx > max_x) max_x = cx;
        if (cy < min_y) min_y = cy;
        if (cy > max_y) max_y = cy;

        if (cx > 0) {
          const int n = cur - 1;
          if (!visited[n] && prob_map[n] >= thresh) { visited[n] = 1; queue[tail++] = n; }
        }
        if (cx + 1 < map_w) {
          const int n = cur + 1;
          if (!visited[n] && prob_map[n] >= thresh) { visited[n] = 1; queue[tail++] = n; }
        }
        if (cy > 0) {
          const int n = cur - map_w;
          if (!visited[n] && prob_map[n] >= thresh) { visited[n] = 1; queue[tail++] = n; }
        }
        if (cy + 1 < map_h) {
          const int n = cur + map_w;
          if (!visited[n] && prob_map[n] >= thresh) { visited[n] = 1; queue[tail++] = n; }
        }
      }

      const int bw = max_x - min_x + 1;
      const int bh = max_y - min_y + 1;
      if (bw < 3 || bh < 3 || area < 9) continue;

      float sum = 0.0f;
      int cnt = 0;
      for (int yy = min_y; yy <= max_y; ++yy) {
        const int ro = yy * map_w;
        for (int xx = min_x; xx <= max_x; ++xx) {
          sum += prob_map[ro + xx];
          ++cnt;
        }
      }
      if (cnt == 0 || (sum / static_cast<float>(cnt)) < box_thresh) continue;

      const float rect_area = static_cast<float>(bw * bh);
      const float perim = 2.0f * static_cast<float>(bw + bh);
      const float d = rect_area * unclip_ratio / perim;
      const int ux0 = ClampInt(static_cast<int>(std::lround((min_x - d) * scale_x)), 0, orig_w - 1);
      const int uy0 = ClampInt(static_cast<int>(std::lround((min_y - d) * scale_y)), 0, orig_h - 1);
      const int ux1 = ClampInt(static_cast<int>(std::lround((max_x + 1 + d) * scale_x)), ux0 + 1, orig_w);
      const int uy1 = ClampInt(static_cast<int>(std::lround((max_y + 1 + d) * scale_y)), uy0 + 1, orig_h);
      if (ux1 - ux0 >= 4 && uy1 - uy0 >= 4) {
        boxes.push_back({ux0, uy0, ux1, uy1});
      }
    }
  }

  std::sort(boxes.begin(), boxes.end(), [](const DetBox& a, const DetBox& b) {
    const int dy = a.y0 - b.y0;
    if (std::abs(dy) <= 12) return a.x0 < b.x0;
    return a.y0 < b.y0;
  });
  return boxes;
}

void PrepareRecCrop(const uint8_t* rgba, int orig_w, int orig_h, const DetBox& box,
                    int target_h, int max_w, const float mean[3], const float std[3], bool bgr,
                    std::vector<float>* out_nchw, int* out_w) {
  if (!rgba || orig_w <= 0 || orig_h <= 0 || target_h <= 0 || max_w <= 0) {
    out_nchw->clear();
    *out_w = 0;
    return;
  }
  const int x0 = ClampInt(box.x0, 0, orig_w);
  const int y0 = ClampInt(box.y0, 0, orig_h);
  const int x1 = ClampInt(box.x1, 0, orig_w);
  const int y1 = ClampInt(box.y1, 0, orig_h);
  if (x1 <= x0 || y1 <= y0) {
    out_nchw->clear();
    *out_w = 0;
    return;
  }
  const int cw = x1 - x0;
  const int ch = y1 - y0;
  const int tw = ClampInt(static_cast<int>(std::lround(static_cast<float>(cw) * target_h / static_cast<float>(ch))),
                          target_h, max_w);
  *out_w = tw;
  ResizeAndNormalizeRgba(rgba, orig_w, x0, y0, cw, ch, tw, target_h, mean, std, bgr, out_nchw);
}

std::string DecodeCtcGreedy(const float* logits, int steps, int classes,
                            const std::vector<std::string>& dict) {
  if (!logits || steps <= 0 || classes <= 1) return "";
  std::string out;
  int prev = 0;
  for (int t = 0; t < steps; ++t) {
    const float* row = logits + static_cast<size_t>(t) * classes;
    int best_idx = 0;
    float best_val = row[0];
    for (int c = 1; c < classes; ++c) {
      if (row[c] > best_val) {
        best_val = row[c];
        best_idx = c;
      }
    }
    if (best_idx != 0 && best_idx != prev) {
      const int dict_idx = best_idx - 1;
      if (dict_idx >= 0 && dict_idx < static_cast<int>(dict.size())) {
        out += dict[dict_idx];
      }
    }
    prev = best_idx;
  }
  // Trim leading/trailing ASCII spaces
  size_t s = 0;
  while (s < out.size() && (out[s] == ' ' || out[s] == '\t' || out[s] == '\r' || out[s] == '\n')) ++s;
  size_t e = out.size();
  while (e > s && (out[e - 1] == ' ' || out[e - 1] == '\t' || out[e - 1] == '\r' || out[e - 1] == '\n')) --e;
  return out.substr(s, e - s);
}

}  // namespace ppocr
