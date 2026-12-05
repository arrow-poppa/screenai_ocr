// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

/**
 * Per-page OCR result with unified stage timing breakdown (milliseconds):
 * - preMs: crop, resize, normalize, plus building input tensor / ncnn::Mat (including input copy).
 * - detInfMs: det session.run / ex.extract ONLY.
 * - detPostMs: det output copy + DB postprocess.
 * - recInfMs: rec session.run / ex.extract ONLY.
 * - recPostMs: recPostCopyMs + recPostDecodeMs.
 * Headline metrics: totalMs and computeMs (= detInfMs + detPostMs + recInfMs + recPostMs).
 */
data class StageTimedResult(
    val lines: List<String>,
    val preMs: Double,
    val detInfMs: Double,
    val detPostMs: Double,
    val recInfMs: Double,
    val recPostMs: Double,
    val recPostCopyMs: Double = 0.0,
    val recPostDecodeMs: Double = 0.0,
    val recClasses: Int = 0,
    val recStepsMean: Double = 0.0,
    val recStepsMax: Int = 0,
    val adaptiveFired: Boolean = false,
    val adaptiveSide: Int = 0,
    val warning: String? = null,
) {
    val computeMs: Double get() = detInfMs + detPostMs + recInfMs + recPostMs
    val totalMs: Double get() = preMs + computeMs
}

/**
 * JNI bridge for shared PP-OCR C++ pre/post-processing (used identically by Paddle ORT
 * and Paddle NCNN) and Tencent NCNN FP16 inference.
 */
object PpocrNative {
    init {
        System.loadLibrary("screenai_bench_jni")
    }

    @JvmStatic
    external fun nativeDetPreprocess(
        rgba: ByteArray,
        origW: Int,
        origH: Int,
        maxSide: Int,
        mean: FloatArray,
        std: FloatArray,
        bgr: Boolean,
        outDims: IntArray,
    ): FloatArray

    @JvmStatic
    external fun nativeDetPostprocess(
        prob: FloatArray,
        mapW: Int,
        mapH: Int,
        origW: Int,
        origH: Int,
    ): IntArray

    @JvmStatic
    external fun nativeRecPreprocess(
        rgba: ByteArray,
        origW: Int,
        origH: Int,
        x0: Int,
        y0: Int,
        x1: Int,
        y1: Int,
        targetH: Int,
        maxW: Int,
        mean: FloatArray,
        std: FloatArray,
        bgr: Boolean,
        outW: IntArray,
    ): FloatArray

    @JvmStatic
    external fun nativeCtcDecode(
        logits: FloatArray,
        steps: Int,
        classes: Int,
        dict: Array<String>,
    ): String

    @JvmStatic
    external fun nativeNcnnSetPowersave(powersave: Int)

    @JvmStatic
    external fun nativeNcnnGetBigCpuCount(): Int

    @JvmStatic
    external fun nativeNcnnLoad(
        paramPath: String,
        binPath: String,
        numThreads: Int,
        openmpBlocktime: Int,
    ): Long

    @JvmStatic
    external fun nativeNcnnClose(ptr: Long)

    @JvmStatic
    external fun nativeNcnnRunPage(
        detPtr: Long,
        recPtr: Long,
        rgba: ByteArray,
        origW: Int,
        origH: Int,
        detMaxSide: Int,
        recH: Int,
        recMaxW: Int,
        detMean: FloatArray,
        detStd: FloatArray,
        detBgr: Boolean,
        recMean: FloatArray,
        recStd: FloatArray,
        recBgr: Boolean,
        dict: Array<String>,
        parallelExtractors: Int,
        stageMs: DoubleArray,
        recStats: IntArray,
        mismatchOut: Array<String?>,
    ): Array<String>
}
