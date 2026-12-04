// SPDX-License-Identifier: MPL-2.0
// Shared PP-OCR pre/post-processing for fair Paddle ORT vs Paddle NCNN comparison.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ppocr {

struct DetBox {
  int x0 = 0;
  int y0 = 0;
  int x1 = 0;
  int y1 = 0;
};

// Resize RGBA to long-side <= max_side (both dims mult of 32, >= 32) and normalize to NCHW float.
void PrepareDetInput(const uint8_t* rgba, int orig_w, int orig_h, int max_side,
                     const float mean[3], const float std[3], bool bgr,
                     std::vector<float>* out_nchw, int* out_w, int* out_h);

// Standard DB detector post-processing: threshold >= 0.3, 4-connected BFS, mean score >= 0.5,
// unclip ratio 1.5, map to original coordinates, sort top-to-bottom (12 px band) then left-to-right.
std::vector<DetBox> PostprocessDetDb(const float* prob_map, int map_w, int map_h,
                                     int orig_w, int orig_h,
                                     float thresh = 0.3f, float box_thresh = 0.5f,
                                     float unclip_ratio = 1.5f);

// Crop box from RGBA, bilinear resize to (out_w, target_h) with out_w in [target_h, max_w],
// and normalize to NCHW float.
void PrepareRecCrop(const uint8_t* rgba, int orig_w, int orig_h, const DetBox& box,
                    int target_h, int max_w, const float mean[3], const float std[3], bool bgr,
                    std::vector<float>* out_nchw, int* out_w);

// Greedy CTC decode: argmax per timestep, collapse repeats, skip blank (0), map (idx - 1) into dict.
std::string DecodeCtcGreedy(const float* logits, int steps, int classes,
                            const std::vector<std::string>& dict);

}  // namespace ppocr
