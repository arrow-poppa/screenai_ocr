// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

import android.content.Context
import android.graphics.Bitmap
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Clean-room PP-OCR Tencent NCNN (FP16) engine sharing identical C++ pre/post-processing
 * (`ppocr_common.cpp`), `detMaxSide=960`, `recHeight=48`, and unbatched 1-line-per-call policy
 * with [PaddleOnnxEngine].
 * Keeps at most one detector + one recognizer `ncnn::Net` loaded at a time.
 */
class PaddleNcnnEngine(
    private val context: Context,
    private val numThreads: Int,
    private val parallelExtractors: Int = 1,
    private val openmpBlocktime: Int = -1,
) {
    private data class NormSpec(
        val mean: FloatArray,
        val std: FloatArray,
        val bgr: Boolean,
    )

    private var detPtr: Long = 0L
    private var detNorm: NormSpec = DEFAULT_DET_NORM
    private var recPtr: Long = 0L
    private var recScriptKey: String? = null
    private var recNorm: NormSpec = DEFAULT_REC_NORM
    private var recDict: Array<String> = emptyArray()

    fun initForScript(script: String) {
        val key = scriptToModelKey(script)
        if (detPtr == 0L) {
            val param = PaddleNcnnDownloader.fileFor(context, "det", "model.param")
            val bin = PaddleNcnnDownloader.fileFor(context, "det", "model.bin")
            val info = PaddleNcnnDownloader.fileFor(context, "det", "MODEL_INFO.json")
            detNorm = parseModelInfo(info, DEFAULT_DET_NORM)
            detPtr = PpocrNative.nativeNcnnLoad(param.absolutePath, bin.absolutePath, numThreads, openmpBlocktime)
            if (detPtr == 0L) {
                error("Failed to load Paddle NCNN detector from ${param.absolutePath}")
            }
        }
        if (recScriptKey != key || recPtr == 0L) {
            if (recPtr != 0L) {
                PpocrNative.nativeNcnnClose(recPtr)
                recPtr = 0L
                recScriptKey = null
            }
            val param = PaddleNcnnDownloader.fileFor(context, key, "model.param")
            val bin = PaddleNcnnDownloader.fileFor(context, key, "model.bin")
            val info = PaddleNcnnDownloader.fileFor(context, key, "MODEL_INFO.json")
            val dictFile = PaddleNcnnDownloader.fileFor(context, key, "dict.txt")
            recNorm = parseModelInfo(info, DEFAULT_REC_NORM)
            recDict = loadDict(dictFile)
            val recThreads = if (parallelExtractors >= 2) maxOf(1, numThreads / 2) else numThreads
            recPtr = PpocrNative.nativeNcnnLoad(param.absolutePath, bin.absolutePath, recThreads, openmpBlocktime)
            if (recPtr == 0L) {
                error("Failed to load Paddle NCNN recognizer ($key) from ${param.absolutePath}")
            }
            recScriptKey = key
        }
    }

    fun recognizeTimed(bitmap: Bitmap, script: String): StageTimedResult {
        initForScript(script)
        val rgba = ScreenAiNative.bitmapToRgbaBytes(bitmap)
        val stageMs = DoubleArray(7)
        val recStats = IntArray(4)
        val mismatchOut = arrayOfNulls<String>(1)
        val lines = PpocrNative.nativeNcnnRunPage(
            detPtr = detPtr,
            recPtr = recPtr,
            rgba = rgba,
            origW = bitmap.width,
            origH = bitmap.height,
            detMaxSide = DET_MAX_SIDE,
            recH = REC_HEIGHT,
            recMaxW = REC_MAX_W,
            detMean = detNorm.mean,
            detStd = detNorm.std,
            detBgr = detNorm.bgr,
            recMean = recNorm.mean,
            recStd = recNorm.std,
            recBgr = recNorm.bgr,
            dict = recDict,
            parallelExtractors = parallelExtractors,
            stageMs = stageMs,
            recStats = recStats,
            mismatchOut = mismatchOut,
        )
        val boxCount = recStats[0]
        val recClasses = recStats[1]
        val stepsMean = if (boxCount > 0) recStats[2].toDouble() / boxCount.toDouble() else 0.0
        val stepsMax = recStats[3]
        return StageTimedResult(
            lines = lines.toList(),
            preMs = stageMs[0],
            detInfMs = stageMs[1],
            detPostMs = stageMs[2],
            recInfMs = stageMs[3],
            recPostMs = stageMs[4],
            recPostCopyMs = stageMs[5],
            recPostDecodeMs = stageMs[6],
            recClasses = recClasses,
            recStepsMean = stepsMean,
            recStepsMax = stepsMax,
            warning = mismatchOut[0],
        )
    }

    fun recognize(bitmap: Bitmap, script: String): List<String> = recognizeTimed(bitmap, script).lines

    fun closeSessionsOnly() {
        if (recPtr != 0L) {
            PpocrNative.nativeNcnnClose(recPtr)
            recPtr = 0L
            recScriptKey = null
        }
        if (detPtr != 0L) {
            PpocrNative.nativeNcnnClose(detPtr)
            detPtr = 0L
        }
    }

    fun closeAndPurge(): Int {
        closeSessionsOnly()
        return ScreenAiNative.nativeMalloptPurge()
    }

    private fun scriptToModelKey(script: String): String = when (script) {
        "Cyrl" -> "cyrl"
        "Grek" -> "grek"
        else -> "latn"
    }

    private fun loadDict(dictFile: File): Array<String> {
        val list = ArrayList<String>(256)
        dictFile.readLines(Charsets.UTF_8).forEach { line ->
            // Preserve exact non-empty tokens (including single space if present)
            if (line.isNotEmpty()) list.add(line)
        }
        if (list.isEmpty() || list.last() != " ") {
            list.add(" ")
        }
        return list.toTypedArray()
    }

    private fun parseModelInfo(infoFile: File, fallback: NormSpec): NormSpec {
        if (!infoFile.isFile) return fallback
        return try {
            val obj = JSONObject(infoFile.readText(Charsets.UTF_8))
            val pre = obj.optJSONObject("preprocess") ?: obj
            var mean = fallback.mean.copyOf()
            var std = fallback.std.copyOf()
            var bgr = fallback.bgr

            val meanArr = pre.optJSONArray("mean") ?: pre.optJSONArray("mean_vals")
            if (meanArr != null && meanArr.length() >= 3) {
                val raw = FloatArray(3) { meanArr.optDouble(it, 0.0).toFloat() }
                val is255 = raw.any { it > 1.5f }
                mean = if (is255) FloatArray(3) { raw[it] / 255f } else raw
            }

            val stdArr = pre.optJSONArray("std")
            val normArr = pre.optJSONArray("norm_vals")
            if (stdArr != null && stdArr.length() >= 3) {
                val raw = FloatArray(3) { stdArr.optDouble(it, 1.0).toFloat() }
                val is255 = raw.any { it > 1.5f }
                std = if (is255) FloatArray(3) { raw[it] / 255f } else raw
            } else if (normArr != null && normArr.length() >= 3) {
                std = FloatArray(3) { idx ->
                    val nv = normArr.optDouble(idx, 1.0 / 255.0).toFloat()
                    if (nv > 0f) 1f / (nv * 255f) else 1f
                }
            }

            val colorOrder = pre.optString("color_format", pre.optString("channel_order", "")).uppercase()
            if (colorOrder == "BGR") bgr = true
            else if (colorOrder == "RGB") bgr = false
            else if (pre.has("bgr")) bgr = pre.optBoolean("bgr", bgr)

            NormSpec(mean, std, bgr)
        } catch (_: Throwable) {
            fallback
        }
    }

    companion object {
        const val DET_MAX_SIDE = 960
        const val REC_HEIGHT = 48
        const val REC_MAX_W = 1024

        private val DEFAULT_DET_NORM = NormSpec(
            mean = floatArrayOf(0.485f, 0.456f, 0.406f),
            std = floatArrayOf(0.229f, 0.224f, 0.225f),
            bgr = false,
        )
        private val DEFAULT_REC_NORM = NormSpec(
            mean = floatArrayOf(0.5f, 0.5f, 0.5f),
            std = floatArrayOf(0.5f, 0.5f, 0.5f),
            bgr = false,
        )
    }
}
