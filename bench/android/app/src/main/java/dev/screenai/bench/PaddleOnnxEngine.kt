// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import java.io.File
import java.nio.FloatBuffer

/**
 * Clean-room standard PP-OCR ONNX Runtime pipeline (DB text detector + CTC greedy recognizer).
 * Shares identical C++ pre/post-processing (`ppocr_common.cpp` via [PpocrNative]),
 * `detMaxSide=960`, `recHeight=48`, and unbatched 1-line-per-call policy with [PaddleNcnnEngine].
 * Enables ORT CPU arena shrinkage (`memory.enable_memory_arena_shrinkage = "cpu:0"`) on every run.
 * Keeps at most one detector + one recognizer OrtSession alive at a time; switching scripts
 * closes the previous recognizer session first.
 */
class PaddleOnnxEngine(
    private val context: Context,
    private val intraOpThreads: Int,
    private val batched: Boolean = false,
    private val useXnnpack: Boolean = false,
) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var detSession: OrtSession? = null
    private var detInputName: String = "x"
    private var recSession: OrtSession? = null
    private var recInputName: String = "x"
    private var recScriptKey: String? = null
    private var recDict: Array<String> = emptyArray()
    private var runOptions: OrtSession.RunOptions? = null

    private fun makeSessionOptions(): OrtSession.SessionOptions =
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
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }

    private fun ensureRunOptions(): OrtSession.RunOptions {
        return runOptions ?: OrtSession.RunOptions().apply {
            addRunConfigEntry("memory.enable_memory_arena_shrinkage", "cpu:0")
        }.also { runOptions = it }
    }

    fun initForScript(script: String) {
        val key = scriptToModelKey(script)
        ensureRunOptions()
        if (detSession == null) {
            val detFile = PaddleModelDownloader.fileFor(context, "det", "inference.onnx")
            makeSessionOptions().use { opts ->
                detSession = env.createSession(detFile.absolutePath, opts)
            }
            detInputName = detSession!!.inputNames.first()
        }
        if (recScriptKey != key || recSession == null) {
            recSession?.close()
            recSession = null
            recScriptKey = null
            val recFile = PaddleModelDownloader.fileFor(context, key, "inference.onnx")
            val ymlFile = PaddleModelDownloader.fileFor(context, key, "inference.yml")
            recDict = parseCharacterDict(ymlFile).toTypedArray()
            makeSessionOptions().use { opts ->
                recSession = env.createSession(recFile.absolutePath, opts)
            }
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
        var recPostMs = 0.0

        // 1. Det preprocess (shared C++)
        var t0 = System.nanoTime()
        val detDims = IntArray(2)
        val detNchw = PpocrNative.nativeDetPreprocess(
            rgba, origW, origH, PaddleNcnnEngine.DET_MAX_SIDE,
            DET_MEAN, DET_STD, false, detDims
        )
        val rw = detDims[0]
        val rh = detDims[1]
        preMs += (System.nanoTime() - t0) / 1e6

        // 2. Det inference (ORT with arena shrinkage)
        t0 = System.nanoTime()
        val probMap: FloatArray
        val mapH: Int
        val mapW: Int
        OnnxTensor.createTensor(
            env, FloatBuffer.wrap(detNchw), longArrayOf(1L, 3L, rh.toLong(), rw.toLong())
        ).use { tensor ->
            detSess.run(mapOf(detInputName to tensor), opts).use { result ->
                val outTensor = result[0] as OnnxTensor
                val shape = outTensor.info.shape
                mapH = shape[shape.size - 2].toInt()
                mapW = shape[shape.size - 1].toInt()
                val fb = outTensor.floatBuffer
                probMap = FloatArray(fb.remaining())
                fb.get(probMap)
            }
        }
        detInfMs += (System.nanoTime() - t0) / 1e6

        // 3. Det postprocess (shared C++)
        t0 = System.nanoTime()
        val flatBoxes = PpocrNative.nativeDetPostprocess(probMap, mapW, mapH, origW, origH)
        detPostMs += (System.nanoTime() - t0) / 1e6

        val boxCount = flatBoxes.size / 4
        if (boxCount == 0) {
            return StageTimedResult(emptyList(), preMs, detInfMs, detPostMs, recInfMs, recPostMs)
        }

        // 4. Rec stage: either unbatched (1 line/run, parity with NCNN) or Lookitan-style batched
        //    (narrowest-first, <= 16 lines/run, batch_lines * padded_width <= 12000, recH = 48).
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
                preMs += (System.nanoTime() - t0) / 1e6
                if (tw <= 0 || recNchw.size < 3 * recH * tw) continue

                t0 = System.nanoTime()
                val logits: FloatArray
                val steps: Int
                val classes: Int
                OnnxTensor.createTensor(
                    env,
                    FloatBuffer.wrap(recNchw),
                    longArrayOf(1L, 3L, recH.toLong(), tw.toLong()),
                ).use { tensor ->
                    recSess.run(mapOf(recInputName to tensor), opts).use { result ->
                        val outTensor = result[0] as OnnxTensor
                        val shape = outTensor.info.shape
                        steps = shape[shape.size - 2].toInt()
                        classes = shape[shape.size - 1].toInt()
                        val fb = outTensor.floatBuffer
                        logits = FloatArray(fb.remaining())
                        fb.get(logits)
                    }
                }
                recInfMs += (System.nanoTime() - t0) / 1e6

                t0 = System.nanoTime()
                val text = PpocrNative.nativeCtcDecode(logits, steps, classes, recDict)
                if (text.isNotEmpty()) out.add(text)
                recPostMs += (System.nanoTime() - t0) / 1e6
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
                preMs += (System.nanoTime() - t0) / 1e6

                t0 = System.nanoTime()
                val allLogits: FloatArray
                val steps: Int
                val classes: Int
                OnnxTensor.createTensor(
                    env,
                    FloatBuffer.wrap(batchBuf),
                    longArrayOf(bSize.toLong(), 3L, recH.toLong(), paddedW.toLong()),
                ).use { tensor ->
                    recSess.run(mapOf(recInputName to tensor), opts).use { result ->
                        val outTensor = result[0] as OnnxTensor
                        val shape = outTensor.info.shape
                        steps = shape[shape.size - 2].toInt()
                        classes = shape[shape.size - 1].toInt()
                        val fb = outTensor.floatBuffer
                        allLogits = FloatArray(fb.remaining())
                        fb.get(allLogits)
                    }
                }
                recInfMs += (System.nanoTime() - t0) / 1e6

                t0 = System.nanoTime()
                val itemLogitsSize = steps * classes
                val itemLogits = FloatArray(itemLogitsSize)
                for (k in 0 until bSize) {
                    System.arraycopy(allLogits, k * itemLogitsSize, itemLogits, 0, itemLogitsSize)
                    decodedByOrig[batch[k].origIdx] = PpocrNative.nativeCtcDecode(itemLogits, steps, classes, recDict)
                }
                recPostMs += (System.nanoTime() - t0) / 1e6

                pos = end
            }

            for (s in decodedByOrig) {
                if (!s.isNullOrEmpty()) out.add(s)
            }
        }

        return StageTimedResult(out, preMs, detInfMs, detPostMs, recInfMs, recPostMs)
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
