<!-- SPDX-License-Identifier: MPL-2.0 -->
# ScreenAI Android Bench App (`bench/android/`)

Minimal Android benchmark APK (`arm64-v8a`, `minSdk 28`, Kotlin + plain Views) for evaluating ScreenAI (`libchromescreenai.so`), Paddle ONNX Runtime, Paddle Tencent NCNN (FP16), IndraOCR, ML Kit Latin, and optional SAF-imported LODE (`:lode-compare`, separate GPL-3.0 module).

## Unified Stage Timing Definitions (v4.2)

Paddle ORT, Paddle NCNN, and IndraOCR use identical stage boundaries so cross-runtime comparisons are apples-to-apples:

- **Pre (`preMs`):** image crop, resize, normalize, plus constructing the runtime input tensor (`OnnxTensor.createTensor` / direct or heap buffer fill) or `ncnn::Mat` (including channel `memcpy`).
- **Det Inf (`detInfMs`):** detector `session.run` (ORT) or `ex.extract` (NCNN) **only**.
- **Det Post (`detPostMs`):** detector output copy (`floatBuffer.get` / `det_out` `memcpy`) plus DB / LineNet post-processing.
- **Rec Inf (`recInfMs`):** recognizer `session.run` (ORT) or `ex.extract` (NCNN) **only**.
- **Rec Post (`recPostMs`):** split into two sub-timers:
  - `RecCopy` (`recPostCopyMs`): copying recognizer logits out of ORT `OnnxTensor` / NCNN `ncnn::Mat`.
  - `RecDec` (`recPostDecodeMs`): CTC greedy decode (`ppocr::DecodeCtcGreedy` or Indra CTC + NFC).
- **Headlines:** **Total ms** (`pre + compute`) and **Compute ms** (`inf + post = detInf + detPost + recInf + recPost`).
- **Per-page rec output stats:** logged per page (`BenchStep` tag) and summarized per row: line count, `classes`, mean `steps`, and max `steps`.

## Runtime A/B Section (v4.2)

Dedicated **"Run runtime A/B only"** button (also included in **"Run all"** via the `Runtime A/B (v4.2)` section toggle, using the same checkpoint/resume files). Runs 5 unbatched Paddle rows on the 10 European pages across **2 reversed rounds** (Round 1: `1 -> 5`, Round 2: `5 -> 1`) to cancel order and thermal drift:

1. **ORT 2t default:** exact v4.1 config (`intraOp=2`, heap `FloatBuffer.wrap`, default spinning, no affinity).
2. **ORT 2t tuned:** `session.intra_op.allow_spinning=0`, reusable direct `ByteBuffer.allocateDirect` input buffers, and big-core affinity via `session.intra_op_thread_affinities` (1-based IDs from `cpu_capacity >= 85%`; falls back gracefully and reports if unsupported on Android).
3. **NCNN 2t default:** exact v4.1 config (`num_threads=2`, FP16).
4. **NCNN big cores:** `ncnn::set_cpu_powersave(2)` and `num_threads = ncnn::get_big_cpu_count()`, isolated on a dedicated single-thread executor with `ncnn::set_cpu_powersave(0)` restored in `finally`.
5. **NCNN big cores (`openmp_blocktime = 0`):** same as row 4 with `opt.openmp_blocktime = 0` to test whether spinning OpenMP workers slow CTC decode on the calling thread.

Reports per-round and combined median Total ms (with min–max), Compute ms, all stage medians including `RecCopy` and `RecDec`, reading-order and line-matched CER, within-runtime text parity across tuning variants, and PSS peak / after close / after close+purge.

## Debug Signing Key

`app/bench-debug.keystore` is a **public, non-secret bench-only debug keystore** using the standard public Android debug credentials (`storePassword=android`, `keyAlias=androiddebugkey`, `keyPassword=android`, `CN=Android Debug,O=Android,C=US`). It is committed solely so successive CI debug APKs can be installed over previous builds on test phones without wiping downloaded models in app-private storage. Never use it for release builds.
