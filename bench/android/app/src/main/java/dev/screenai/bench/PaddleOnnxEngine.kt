// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * Clean-room standard PP-OCR ONNX Runtime pipeline (DB text detector + CTC greedy recognizer).
 * Shares identical C++ pre/post-processing (`ppocr_common.cpp` via [PpocrNative]),
 * `detMaxSide=960`, `recHeight=48`, and unified v4.2 stage timing definitions with [PaddleNcnnEngine]:
 *  - pre: crop/resize/normalize + OnnxTensor creation (including direct/heap input copy)
 *  - inf: session.run ONLY
 *  - post: output floatBuffer copy + DB postprocess / CTC decode (with copy vs decode sub-timers)
 * Enables ORT CPU arena shrinkage (`memory.enable_memory_arena_shrinkage = "cpu:0"`) on every run.
 */
class PaddleOnnxEngine(
    private val context: Context,
    private val intraOpThreads: Int,
    private val batched: Boolean = false,
    private val useXnnpack: Boolean = false,
    private val allowSpinning: Boolean = true,
    private val useDirectBuffer: Boolean = false,
    private val affinityConfig: String? = null,
) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var detSession: OrtSession? = null
    private var detInputName: String = "x"
    private var recSession: OrtSession? = null
    private var recInputName: String = "x"
    private var recScriptKey: String? = null
    private var recDict: Array<String> = emptyArray()
    private var runOptions: OrtSession.RunOptions? = null

    // Reusable direct ByteBuffers (native order) when useDirectBuffer == true
    private var directDetBuf: ByteBuffer? = null
    private var directRecBuf: ByteBuffer? = null

    /** Records whether `session.intra_op_thread_affinities` was accepted by ORT on this device. */
    var affinityStatus: String = if (affinityConfig == null) "not requested" else "pending ($affinityConfig)"
        private set

    private var affinityFallbackActive = false

    private fun makeSessionOptions(includeAffinity: Boolean): OrtSession.SessionOptions =
        OrtSession.SessionOptions().apply {
            if (useXnnpack) {
                setIntraOpNumThreads(1)
                setInterOpNumThreads(1)
                val xnnOpts = mapOf("intra_op_num_threads" to intraOpThreads.toString())
                val m = this.javaClass.methods.firstOrNull {
                    it.name == "addXnnpack" && it.parameterTypes.size == 1
                } ?: throw UnsupportedOperationException("SessionOptions.addXnnpack not present in this ORT AAR")
                m.invoke(this, xnnOpts)
            } else {
                setIntraOpNumThreads(intraOpThreads)
                setInterOpNumThreads(1)
            }
            if (!allowSpinning) {
                addConfigEntry("session.intra_op.allow_spinning", "0")
            }
            if (includeAffinity && !affinityConfig.isNullOrBlank()) {
                addConfigEntry("session.intra_op_thread_affinities", affinityConfig)
            }
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }

    private fun createSessionWithAffinityFallback(modelPath: String): OrtSession {
        val wantAffinity = !affinityConfig.isNullOrBlank() && !affinityFallbackActive
        if (wantAffinity) {
            try {
                val sess = makeSessionOptions(includeAffinity = true).use { opts ->
                    env.createSession(modelPath, opts)
                }
                affinityStatus = "applied ($affinityConfig)"
                return sess
            } catch (t: Throwable) {
                affinityFallbackActive = true
                affinityStatus = "unsupported/error ($affinityConfig -> ${t.javaClass.simpleName}: ${t.message})"
                Log.w("BenchStep", "ORT session.intra_op_thread_affinities failed; falling back without affinity: ${t.message}")
            }
        }
        return makeSessionOptions(includeAffinity = false).use { opts ->
            env.createSession(modelPath, opts)
        }
    }

    private fun ensureRunOptions(): OrtSession.RunOptions {
        return runOptions ?: OrtSession.RunOptions().apply {
            addRunConfigEntry("memory.enable_memory_arena_shrinkage", "cpu:0")
        }.also { runOptions = it }
    }

    private fun toInputFloatBuffer(data: FloatArray, isDet: Boolean): FloatBuffer {
        if (!useDirectBuffer) {
            return FloatBuffer.wrap(data)
        }
        val needBytes = data.size * 4
        var bb = if (isDet) directDetBuf else directRecBuf
        if (bb == null || bb.capacity() < needBytes) {
            bb = ByteBuffer.allocateDirect(needBytes).order(ByteOrder.nativeOrder())
            if (isDet) directDetBuf = bb else directRecBuf = bb
        }
        bb.clear()
        val fb = bb.asFloatBuffer()
        fb.put(data, 0, data.size)
        fb.flip()
        return fb
    }

    fun initForScript(script: String) {
        val key = scriptToModelKey(script)
        ensureRunOptions()
        if (detSession == null) {
            val detFile = PaddleModelDownloader.fileFor(context, "det", "inference.onnx")
            detSession = createSessionWithAffinityFallback(detFile.absolutePath)
            detInputName = detSession!!.inputNames.first()
        }
        if (recScriptKey != key || recSession == null) {
            recSession?.close()
            recSession = null
            recScriptKey = null
            val recFile = PaddleModelDownloader.fileFor(context, key, "inference.onnx")
            val ymlFile = PaddleModelDownloader.fileFor(context, key, "inference.yml")
            recDict = parseCharacterDict(ymlFile).toTypedArray()
            recSession = createSessionWithAffinityFallback(recFile.absolutePath)
            recInputName = recSession!!.inputNames.first()
            recScriptKey = key
        }
    }

    fun recognizeTimed(bitmap: Bitmap, script: String): StageTimedResult {
        initForScript(script)
        val detSess = detSession ?: return StageTimedResult(emptyList(), 0.0, 0.0, 0.0, 0.0, 0.0)
        val recSess = recSession ?: return StageTimedResult(emptyList(), 0.0, 0.0, 0.0, 0.0, 0.0)
        val opts = ensureRunOptions()

        val origW = bitmap.width
        val origH = bitmap.height
        val rgba = ScreenAiNative.bitmapToRgbaBytes(bitmap)

        var preMs = 0.0
        var detInfMs = 0.0
        var detPostMs = 0.0
        var recInfMs = 0.0
        var recPostCopyMs = 0.0
        var recPostDecodeMs = 0.0
        var recBoxCount = 0
        var recClasses = 0
        var recStepsSum = 0
        var recStepsMax = 0

        // 1. Det preprocess (shared C++ + OnnxTensor creation including input buffer copy)
        var t0 = System.nanoTime()
        val detDims = IntArray(2)
        val detNchw = PpocrNative.nativeDetPreprocess(
            rgba, origW, origH, PaddleNcnnEngine.DET_MAX_SIDE,
            DET_MEAN, DET_STD, false, detDims
        )
        val rw = detDims[0]
        val rh = detDims[1]
        val detFb = toInputFloatBuffer(detNchw, isDet = true)
        val detTensor = OnnxTensor.createTensor(
            env, detFb, longArrayOf(1L, 3L, rh.toLong(), rw.toLong())
        )
        preMs += (System.nanoTime() - t0) / 1e6

        // 2. Det inference ONLY (session.run) + 3. Det postprocess (output copy + DB postprocess)
        val probMap: FloatArray
        val mapH: Int
        val mapW: Int
        try {
            t0 = System.nanoTime()
            val result = detSess.run(mapOf(detInputName to detTensor), opts)
            detInfMs += (System.nanoTime() - t0) / 1e6

            t0 = System.nanoTime()
            result.use { res ->
                val outTensor = res[0] as OnnxTensor
                val shape = outTensor.info.shape
                mapH = shape[shape.size - 2].toInt()
                mapW = shape[shape.size - 1].toInt()
                val fb = outTensor.floatBuffer
                probMap = FloatArray(fb.remaining())
                fb.get(probMap)
            }
        } finally {
            detTensor.close()
        }
        val flatBoxes = PpocrNative.nativeDetPostprocess(probMap, mapW, mapH, origW, origH)
        detPostMs += (System.nanoTime() - t0) / 1e6

        val boxCount = flatBoxes.size / 4
        if (boxCount == 0) {
            return StageTimedResult(emptyList(), preMs, detInfMs, detPostMs, recInfMs, 0.0, 0.0, 0.0)
        }

        // 4. Rec stage: unbatched (1 line/run) or Lookitan-style batched
        val out = ArrayList<String>(boxCount)
        val outW = IntArray(1)
        val recH = PaddleNcnnEngine.REC_HEIGHT

        if (!batched) {
            for (i in 0 until boxCount) {
                val x0 = flatBoxes[i * 4].coerceIn(0, origW)
                val y0 = flatBoxes[i * 4 + 1].coerceIn(0, origH)
                val x1 = flatBoxes[i * 4 + 2].coerceIn(0, origW)
                val y1 = flatBoxes[i * 4 + 3].coerceIn(0, origH)
                if (x1 <= x0 || y1 <= y0) continue

                t0 = System.nanoTime()
                val recNchw = PpocrNative.nativeRecPreprocess(
                    rgba, origW, origH, x0, y0, x1, y1,
                    recH, PaddleNcnnEngine.REC_MAX_W,
                    REC_MEAN, REC_STD, false, outW
                )
                val tw = outW[0]
                if (tw <= 0 || recNchw.size < 3 * recH * tw) {
                    preMs += (System.nanoTime() - t0) / 1e6
                    continue
                }
                val recFb = toInputFloatBuffer(recNchw, isDet = false)
                val recTensor = OnnxTensor.createTensor(
                    env, recFb, longArrayOf(1L, 3L, recH.toLong(), tw.toLong())
                )
                preMs += (System.nanoTime() - t0) / 1e6

                val logits: FloatArray
                val steps: Int
                val classes: Int
                try {
                    t0 = System.nanoTime()
                    val result = recSess.run(mapOf(recInputName to recTensor), opts)
                    recInfMs += (System.nanoTime() - t0) / 1e6

                    t0 = System.nanoTime()
                    result.use { res ->
                        val outTensor = res[0] as OnnxTensor
                        val shape = outTensor.info.shape
                        steps = shape[shape.size - 2].toInt()
                        classes = shape[shape.size - 1].toInt()
                        val fb = outTensor.floatBuffer
                        logits = FloatArray(fb.remaining())
                        fb.get(logits)
                    }
                    recPostCopyMs += (System.nanoTime() - t0) / 1e6
                } finally {
                    recTensor.close()
                }

                recBoxCount++
                recClasses = classes
                recStepsSum += steps
                if (steps > recStepsMax) recStepsMax = steps

                t0 = System.nanoTime()
                val text = PpocrNative.nativeCtcDecode(logits, steps, classes, recDict)
                if (text.isNotEmpty()) out.add(text)
                recPostDecodeMs += (System.nanoTime() - t0) / 1e6
            }
        } else {
            data class CropItem(val origIdx: Int, val width: Int, val nchw: FloatArray)

            t0 = System.nanoTime()
            val crops = ArrayList<CropItem>(boxCount)
            for (i in 0 until boxCount) {
                val x0 = flatBoxes[i * 4].coerceIn(0, origW)
                val y0 = flatBoxes[i * 4 + 1].coerceIn(0, origH)
                val x1 = flatBoxes[i * 4 + 2].coerceIn(0, origW)
                val y1 = flatBoxes[i * 4 + 3].coerceIn(0, origH)
                if (x1 <= x0 || y1 <= y0) continue
                val recNchw = PpocrNative.nativeRecPreprocess(
                    rgba, origW, origH, x0, y0, x1, y1,
                    recH, PaddleNcnnEngine.REC_MAX_W,
                    REC_MEAN, REC_STD, false, outW
                )
                val tw = outW[0]
                if (tw <= 0 || recNchw.size < 3 * recH * tw) continue
                crops.add(CropItem(i, tw, recNchw))
            }
            crops.sortBy { it.width }
            preMs += (System.nanoTime() - t0) / 1e6

            val decodedByOrig = arrayOfNulls<String>(boxCount)
            var pos = 0
            while (pos < crops.size) {
                var end = pos + 1
                while (end < crops.size && (end - pos) < MAX_BATCH_LINES) {
                    val candCount = end - pos + 1
                    val candW = crops[end].width
                    if (candCount * candW > MAX_BATCH_COLS) break
                    end++
                }
                val batch = crops.subList(pos, end)
                val bSize = batch.size
                val paddedW = batch.last().width

                t0 = System.nanoTime()
                val planeSize = recH * paddedW
                val sampleSize = 3 * planeSize
                val batchBuf = FloatArray(bSize * sampleSize)
                for (k in 0 until bSize) {
                    val item = batch[k]
                    val iw = item.width
                    val srcPlane = recH * iw
                    val dstSampleOff = k * sampleSize
                    for (c in 0 until 3) {
                        val srcChOff = c * srcPlane
                        val dstChOff = dstSampleOff + c * planeSize
                        for (y in 0 until recH) {
                            System.arraycopy(item.nchw, srcChOff + y * iw, batchBuf, dstChOff + y * paddedW, iw)
                        }
                    }
                }
                val batchFb = toInputFloatBuffer(batchBuf, isDet = false)
                val batchTensor = OnnxTensor.createTensor(
                    env, batchFb, longArrayOf(bSize.toLong(), 3L, recH.toLong(), paddedW.toLong())
                )
                preMs += (System.nanoTime() - t0) / 1e6

                val allLogits: FloatArray
                val steps: Int
                val classes: Int
                try {
                    t0 = System.nanoTime()
                    val result = recSess.run(mapOf(recInputName to batchTensor), opts)
                    recInfMs += (System.nanoTime() - t0) / 1e6

                    t0 = System.nanoTime()
                    result.use { res ->
                        val outTensor = res[0] as OnnxTensor
                        val shape = outTensor.info.shape
                        steps = shape[shape.size - 2].toInt()
                        classes = shape[shape.size - 1].toInt()
                        val fb = outTensor.floatBuffer
                        allLogits = FloatArray(fb.remaining())
                        fb.get(allLogits)
                    }
                    recPostCopyMs += (System.nanoTime() - t0) / 1e6
                } finally {
                    batchTensor.close()
                }

                val itemLogitsSize = steps * classes
                val itemLogits = FloatArray(itemLogitsSize)
                for (k in 0 until bSize) {
                    recBoxCount++
                    recClasses = classes
                    recStepsSum += steps
                    if (steps > recStepsMax) recStepsMax = steps

                    val tc = System.nanoTime()
                    System.arraycopy(allLogits, k * itemLogitsSize, itemLogits, 0, itemLogitsSize)
                    recPostCopyMs += (System.nanoTime() - tc) / 1e6

                    val td = System.nanoTime()
                    decodedByOrig[batch[k].origIdx] = PpocrNative.nativeCtcDecode(itemLogits, steps, classes, recDict)
                    recPostDecodeMs += (System.nanoTime() - td) / 1e6
                }

                pos = end
            }

            for (s in decodedByOrig) {
                if (!s.isNullOrEmpty()) out.add(s)
            }
        }

        val recPostMs = recPostCopyMs + recPostDecodeMs
        val stepsMean = if (recBoxCount > 0) recStepsSum.toDouble() / recBoxCount.toDouble() else 0.0
        return StageTimedResult(
            lines = out,
            preMs = preMs,
            detInfMs = detInfMs,
            detPostMs = detPostMs,
            recInfMs = recInfMs,
            recPostMs = recPostMs,
            recPostCopyMs = recPostCopyMs,
            recPostDecodeMs = recPostDecodeMs,
            recClasses = recClasses,
            recStepsMean = stepsMean,
            recStepsMax = recStepsMax,
        )
    }

    fun recognize(bitmap: Bitmap, script: String): List<String> = recognizeTimed(bitmap, script).lines

    /** Closes active ONNX Runtime sessions without calling mallopt(M_PURGE). */
    fun closeSessionsOnly() {
        recSession?.close()
        recSession = null
        recScriptKey = null
        detSession?.close()
        detSession = null
        runOptions?.close()
        runOptions = null
        directDetBuf = null
        directRecBuf = null
    }

    /** Closes sessions and purges native allocator pages. */
    fun closeAndPurge(): Int {
        closeSessionsOnly()
        return ScreenAiNative.nativeMalloptPurge()
    }

    private fun scriptToModelKey(script: String): String = when (script) {
        "Cyrl" -> "cyrl"
        "Grek" -> "grek"
        else -> "latn"
    }

    /**
     * Parses `PostProcess.character_dict:` YAML list from PaddleOCR `inference.yml`.
     */
    private fun parseCharacterDict(ymlFile: File): List<String> {
        val out = ArrayList<String>(256)
        var inDict = false
        var dictIndent = -1
        var useSpaceChar = true

        ymlFile.forEachLine(Charsets.UTF_8) { rawLine ->
            val trimmed = rawLine.trim()
            if (trimmed.startsWith("use_space_char:")) {
                useSpaceChar = trimmed.substringAfter(":").trim().lowercase() != "false"
            }
            if (!inDict) {
                if (trimmed == "character_dict:" || trimmed.startsWith("character_dict:")) {
                    inDict = true
                    dictIndent = rawLine.indexOf("character_dict:")
                }
                return@forEachLine
            }
            if (trimmed.isEmpty() || trimmed.startsWith("#")) return@forEachLine
            val indent = rawLine.indexOfFirst { !it.isWhitespace() }
            if (indent <= dictIndent && !trimmed.startsWith("-")) {
                inDict = false
                return@forEachLine
            }
            if (trimmed.startsWith("-")) {
                val valuePart = trimmed.substring(1).trim()
                out.add(unquoteYamlScalar(valuePart))
            }
        }
        if (useSpaceChar && (out.isEmpty() || out.last() != " ")) {
            out.add(" ")
        }
        return out
    }

    private fun unquoteYamlScalar(s: String): String {
        if (s.length >= 2 && s.startsWith("'") && s.endsWith("'")) {
            return s.substring(1, s.length - 1).replace("''", "'")
        }
        if (s.length >= 2 && s.startsWith("\"") && s.endsWith("\"")) {
            return s.substring(1, s.length - 1)
                .replace("\\\"", "\"")
                .replace("\\\\", "\\")
                .replace("\\t", "\t")
                .replace("\\n", "\n")
        }
        return s
    }

    companion object {
        private const val MAX_BATCH_LINES = 16
        private const val MAX_BATCH_COLS = 12000
        private val DET_MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val DET_STD = floatArrayOf(0.229f, 0.224f, 0.225f)
        private val REC_MEAN = floatArrayOf(0.5f, 0.5f, 0.5f)
        private val REC_STD = floatArrayOf(0.5f, 0.5f, 0.5f)
    }
}
