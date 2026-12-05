// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

/**
 * Per-page OCR result with 5-stage timing breakdown (milliseconds).
 * Inference-only headline time = detInfMs + recInfMs.
 */
data class StageTimedResult(
    val lines: List<String>,
    val preMs: Double,
    val detInfMs: Double,
    val detPostMs: Double,
    val recInfMs: Double,
    val recPostMs: Double,
    val adaptiveFired: Boolean = false,
    val adaptiveSide: Int = 0,
    val warning: String? = null,
) {
    val infOnlyMs: Double get() = detInfMs + recInfMs
    val totalMs: Double get() = preMs + detInfMs + detPostMs + recInfMs + recPostMs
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
    external fun nativeNcnnLoad(
        paramPath: String,
        binPath: String,
        numThreads: Int,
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
        mismatchOut: Array<String?>,
    ): Array<String>
}
