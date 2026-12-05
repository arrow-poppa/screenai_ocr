// SPDX-License-Identifier: MPL-2.0
// Ported from the owner's Lookitan indra.rs; IndraOCR processing follows datalab-to/indra (Apache-2.0).
package dev.screenai.bench

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import org.json.JSONObject
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.text.Normalizer
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * IndraOCR engine (LineNet `det.onnx` + base-group `rec.onnx` reading Latin, Cyrillic, and Greek).
 * Enables ORT CPU arena shrinkage (`memory.enable_memory_arena_shrinkage = "cpu:0"`) on every run.
 * Reports 5-stage timings plus whether adaptive re-read fired and at what side.
 */
class IndraOnnxEngine(
    private val context: Context,
    private val intraOpThreads: Int,
) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var detSession: OrtSession? = null
    private var detInputName: String = "input"
    private var recSession: OrtSession? = null
    private var recInputImageName: String = "input"
    private var recInputWidthsName: String = "widths"
    private var tokens: List<String> = emptyList()
    private var runOptions: OrtSession.RunOptions? = null

    private data class DetBox(val x0: Float, val y0: Float, val x1: Float, val y1: Float)
    private data class PreparedLine(val ink: ByteArray, val width: Int, val height: Int)
    private class StageAcc {
        var preMs = 0.0
        var detInfMs = 0.0
        var detPostMs = 0.0
        var recInfMs = 0.0
        var recPostCopyMs = 0.0
        var recPostDecodeMs = 0.0
        var recBoxCount = 0
        var recStepsSum = 0
        var recStepsMax = 0
        var adaptiveFired = false
        var adaptiveSide = DET_LONG_SIDE
    }

    private fun makeSessionOptions(): OrtSession.SessionOptions =
        OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(intraOpThreads)
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }

    private fun ensureRunOptions(): OrtSession.RunOptions {
        return runOptions ?: OrtSession.RunOptions().apply {
            addRunConfigEntry("memory.enable_memory_arena_shrinkage", "cpu:0")
        }.also { runOptions = it }
    }

    fun init() {
        ensureRunOptions()
        if (detSession != null && recSession != null) return
        val detFile = IndraModelDownloader.fileFor(context, "det.onnx")
        val recFile = IndraModelDownloader.fileFor(context, "rec.onnx")
        val metaFile = IndraModelDownloader.fileFor(context, "meta.json")

        val metaJson = JSONObject(metaFile.readText(Charsets.UTF_8))
        val vocabJson = JSONObject(metaJson.getString("vocab"))
        if (vocabJson.optInt("blank", 0) != 0) {
            error("IndraOCR vocab blank index != 0")
        }
        val charsArr = vocabJson.getJSONArray("chars")
        val tokList = ArrayList<String>(charsArr.length())
        for (i in 0 until charsArr.length()) {
            tokList.add(charsArr.optString(i, ""))
        }
        tokens = tokList

        makeSessionOptions().use { opts ->
            detSession = env.createSession(detFile.absolutePath, opts)
        }
        detInputName = detSession!!.inputNames.first()

        makeSessionOptions().use { opts ->
            recSession = env.createSession(recFile.absolutePath, opts)
        }
        val recInputs = recSession!!.inputNames.toList()
        recInputImageName = recInputs[0]
        recInputWidthsName = recInputs[1]
    }

    fun recognizeTimed(bitmap: Bitmap): StageTimedResult {
        init()
        val acc = StageAcc()
        val boxes = detectBoxes(bitmap, acc)
        if (boxes.isEmpty()) {
            return StageTimedResult(
                emptyList(), acc.preMs, acc.detInfMs, acc.detPostMs, acc.recInfMs, 0.0,
                0.0, 0.0, tokens.size, 0.0, 0,
                acc.adaptiveFired, acc.adaptiveSide,
            )
        }

        val tCrop0 = System.nanoTime()
        val w = bitmap.width
        val h = bitmap.height
        val prepared = ArrayList<PreparedLine>(boxes.size)
        for (b in boxes) {
            val ix0 = floor(b.x0).toInt().coerceIn(0, w - 1)
            val iy0 = floor(b.y0).toInt().coerceIn(0, h - 1)
            val ix1 = ceil(b.x1).toInt().coerceIn(ix0 + 1, w)
            val iy1 = ceil(b.y1).toInt().coerceIn(iy0 + 1, h)
            val cw = (ix1 - ix0).coerceAtLeast(1)
            val ch = (iy1 - iy0).coerceAtLeast(1)
            val pixels = IntArray(cw * ch)
            bitmap.getPixels(pixels, 0, cw, ix0, iy0, cw, ch)
            prepared.add(prepareCrop(pixels, cw, ch))
        }
        val order = prepared.indices.sortedBy { prepared[it].width }
        acc.preMs += (System.nanoTime() - tCrop0) / 1e6

        val results = arrayOfNulls<String>(prepared.size)
        var pos = 0
        while (pos < order.size) {
            val end = min(pos + BATCH, order.size)
            val chunkIdx = order.subList(pos, end)
            val batch = chunkIdx.map { prepared[it] }
            val decoded = runRecBatch(batch, acc)
            for (k in chunkIdx.indices) {
                results[chunkIdx[k]] = decoded[k]
            }
            pos = end
        }
        val lines = results.mapNotNull { it?.takeIf { s -> s.isNotEmpty() } }
        val recPostMs = acc.recPostCopyMs + acc.recPostDecodeMs
        val stepsMean = if (acc.recBoxCount > 0) acc.recStepsSum.toDouble() / acc.recBoxCount.toDouble() else 0.0
        return StageTimedResult(
            lines, acc.preMs, acc.detInfMs, acc.detPostMs, acc.recInfMs, recPostMs,
            acc.recPostCopyMs, acc.recPostDecodeMs, tokens.size, stepsMean, acc.recStepsMax,
            acc.adaptiveFired, acc.adaptiveSide,
        )
    }

    fun recognize(bitmap: Bitmap): List<String> = recognizeTimed(bitmap).lines

    fun closeSessionsOnly() {
        recSession?.close()
        recSession = null
        detSession?.close()
        detSession = null
        runOptions?.close()
        runOptions = null
    }

    fun closeAndPurge(): Int {
        closeSessionsOnly()
        return ScreenAiNative.nativeMalloptPurge()
    }

    // ---- LineNet detection ----

    private fun toGreyArray(bitmap: Bitmap): ByteArray {
        val w = bitmap.width
        val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        val grey = ByteArray(w * h)
        for (i in pixels.indices) {
            val p = pixels[i]
            val r = (p ushr 16) and 0xFF
            val g = (p ushr 8) and 0xFF
            val b = p and 0xFF
            grey[i] = ((r * 299 + g * 587 + b * 114) / 1000).toByte()
        }
        return grey
    }

    private fun detectBoxes(bitmap: Bitmap, acc: StageAcc): List<DetBox> {
        val w = bitmap.width
        val h = bitmap.height
        if (w < 8 || h < 8) return emptyList()
        val tGrey = System.nanoTime()
        val pageGrey = toGreyArray(bitmap)
        acc.preMs += (System.nanoTime() - tGrey) / 1e6

        var (lines, scale) = detectAt(pageGrey, w, h, DET_LONG_SIDE, acc)
        if (lines.size >= 8) {
            val medH = median(lines.map { it.y1 - it.y0 })
            if (medH < ADAPTIVE_MIN_H) {
                val targetSide = min(ADAPTIVE_MAX_SIDE, DET_LONG_SIDE.toFloat() * ADAPTIVE_TARGET_H / max(1f, medH))
                val side = (targetSide.toInt() / DET_MULTIPLE) * DET_MULTIPLE
                if (side > DET_LONG_SIDE) {
                    acc.adaptiveFired = true
                    acc.adaptiveSide = side
                    val res = detectAt(pageGrey, w, h, side, acc)
                    lines = res.first
                    scale = res.second
                }
            }
        }

        val tPost = System.nanoTime()
        val wf = w.toFloat()
        val hf = h.toFloat()
        val mapped = lines.mapNotNull { b ->
            val x0 = (b.x0 / scale).coerceIn(0f, wf)
            val y0 = (b.y0 / scale).coerceIn(0f, hf)
            val x1 = (b.x1 / scale).coerceIn(0f, wf)
            val y1 = (b.y1 / scale).coerceIn(0f, hf)
            if (x1 - x0 >= 1f && y1 - y0 >= 1f) DetBox(x0, y0, x1, y1) else null
        }.sortedWith(compareBy<DetBox> { it.y0 }.thenBy { it.x0 })
        acc.detPostMs += (System.nanoTime() - tPost) / 1e6
        return mapped
    }

    private fun detectAt(pageGrey: ByteArray, w: Int, h: Int, longSide: Int, acc: StageAcc): Pair<List<DetBox>, Float> {
        val session = detSession ?: return emptyList<DetBox>() to 1f
        val opts = ensureRunOptions()

        val tPre = System.nanoTime()
        val scale = longSide.toFloat() / max(w, h).toFloat()
        val nw = (w * scale).roundToInt().coerceAtLeast(1)
        val nh = (h * scale).roundToInt().coerceAtLeast(1)
        val resized = if (nw == w && nh == h) pageGrey else resizeGreyBilinear(pageGrey, w, h, nw, nh)

        val pw = ((nw + DET_MULTIPLE - 1) / DET_MULTIPLE) * DET_MULTIPLE
        val ph = ((nh + DET_MULTIPLE - 1) / DET_MULTIPLE) * DET_MULTIPLE
        val inputBuf = FloatBuffer.allocate(pw * ph)
        val arr = inputBuf.array()
        for (y in 0 until nh) {
            val srcOff = y * nw
            val dstOff = y * pw
            for (x in 0 until nw) {
                arr[dstOff + x] = 1f - (resized[srcOff + x].toInt() and 0xFF) / 255f
            }
        }
        val tensor = OnnxTensor.createTensor(env, inputBuf, longArrayOf(1L, 1L, ph.toLong(), pw.toLong()))
        acc.preMs += (System.nanoTime() - tPre) / 1e6

        val out: FloatArray
        val oh: Int
        val ow: Int
        try {
            val tInf = System.nanoTime()
            val res = session.run(mapOf(detInputName to tensor), opts)
            acc.detInfMs += (System.nanoTime() - tInf) / 1e6

            val tPostCopy = System.nanoTime()
            res.use { r ->
                val t = r[0] as OnnxTensor
                val shape = t.info.shape
                oh = shape[2].toInt()
                ow = shape[3].toInt()
                val fb = t.floatBuffer
                out = FloatArray(fb.remaining())
                fb.get(out)
            }
            acc.detPostMs += (System.nanoTime() - tPostCopy) / 1e6
        } finally {
            tensor.close()
        }

        val tPost = System.nanoTime()
        val decoded = decodeLines(out, oh, ow)
        acc.detPostMs += (System.nanoTime() - tPost) / 1e6
        return decoded to scale
    }

    private fun decodeLines(out: FloatArray, h: Int, w: Int): List<DetBox> {
        val plane = h * w
        if (out.size < 3 * plane) return emptyList()
        val seen = BooleanArray(plane)
        val stack = IntArray(plane)
        val lines = ArrayList<DetBox>()

        for (start in 0 until plane) {
            if (seen[start] || out[start] <= 0f) continue
            seen[start] = true
            var sp = 0
            stack[sp++] = start
            var left = w
            var right = 0
            var count = 0
            var topSum = 0f
            var bottomSum = 0f

            while (sp > 0) {
                val i = stack[--sp]
                val y = i / w
                val x = i - y * w
                if (x < left) left = x
                if (x > right) right = x
                val centre = (y + 0.5f) * DET_STRIDE
                topSum += centre - out[plane + i]
                bottomSum += centre + out[2 * plane + i]
                count++

                if (x > 0) {
                    val j = i - 1
                    if (!seen[j] && out[j] > 0f) { seen[j] = true; stack[sp++] = j }
                }
                if (x + 1 < w) {
                    val j = i + 1
                    if (!seen[j] && out[j] > 0f) { seen[j] = true; stack[sp++] = j }
                }
                if (y > 0) {
                    val j = i - w
                    if (!seen[j] && out[j] > 0f) { seen[j] = true; stack[sp++] = j }
                }
                if (y + 1 < h) {
                    val j = i + w
                    if (!seen[j] && out[j] > 0f) { seen[j] = true; stack[sp++] = j }
                }
            }

            if (count < 2) continue
            val y0 = topSum / count.toFloat()
            val y1 = bottomSum / count.toFloat()
            val grow = CORE_X_SHRINK * max(1f, y1 - y0)
            lines.add(DetBox(left * DET_STRIDE - grow, y0, (right + 1) * DET_STRIDE + grow, y1))
        }
        return lines
    }

    // ---- Base-group recognizer (3-line window, grey ink map, greedy CTC + NFC) ----

    private fun prepareCrop(pixels: IntArray, w: Int, h: Int): PreparedLine {
        val grey = ByteArray(w * h)
        for (i in pixels.indices) {
            val p = pixels[i]
            val r = (p ushr 16) and 0xFF
            val g = (p ushr 8) and 0xFF
            val b = p and 0xFF
            grey[i] = ((r * 299 + g * 587 + b * 114) / 1000).toByte()
        }
        val dark = isDark(grey)
        val padY = (BASE_WINDOW * (1f + 2f * PAD_Y) - 1f) / 2f
        val hf = h.toFloat()
        val wf = w.toFloat()
        val x0 = floor(-PAD_X * hf).toInt()
        val y0 = floor(-padY * hf).toInt()
        val x1 = ceil(wf + PAD_X * hf).toInt()
        val y1 = ceil(hf + padY * hf).toInt()
        val cw = (x1 - x0).coerceAtLeast(1)
        val ch = (y1 - y0).coerceAtLeast(1)

        val fill: Byte = if (dark) 0 else 255.toByte()
        val padded = ByteArray(cw * ch) { fill }
        val offX = -x0
        val offY = -y0
        for (y in 0 until h) {
            System.arraycopy(grey, y * w, padded, (y + offY) * cw + offX, w)
        }

        val targetH = LINE_HEIGHT * BASE_WINDOW
        val targetW = ((cw.toFloat() * targetH / ch.toFloat()).roundToInt())
            .coerceIn(WIDTH_MULTIPLE, MAX_WIDTH)
        val ink = resizeGreyBilinear(padded, cw, ch, targetW, targetH)
        if (!dark) {
            for (i in ink.indices) {
                ink[i] = (255 - (ink[i].toInt() and 0xFF)).toByte()
            }
        }
        return PreparedLine(ink, targetW, targetH)
    }

    private fun runRecBatch(batch: List<PreparedLine>, acc: StageAcc): List<String> {
        val session = recSession ?: return List(batch.size) { "" }
        val opts = ensureRunOptions()

        val tPre = System.nanoTime()
        val height = LINE_HEIGHT * BASE_WINDOW
        val widest = batch.maxOfOrNull { it.width } ?: WIDTH_MULTIPLE
        val paddedW = ((widest + WIDTH_MULTIPLE - 1) / WIDTH_MULTIPLE) * WIDTH_MULTIPLE

        val dataBuf = FloatBuffer.allocate(batch.size * height * paddedW)
        val data = dataBuf.array()
        val widthsArr = LongArray(batch.size)

        for (k in batch.indices) {
            val p = batch[k]
            val baseOff = k * height * paddedW
            for (y in 0 until height) {
                val srcRow = y * p.width
                val dstRow = baseOff + y * paddedW
                for (x in 0 until p.width) {
                    data[dstRow + x] = (p.ink[srcRow + x].toInt() and 0xFF) / 255f
                }
            }
            widthsArr[k] = p.width.toLong()
        }
        val inputs = linkedMapOf<String, OnnxTensor>()
        try {
            inputs[recInputImageName] = OnnxTensor.createTensor(
                env, dataBuf, longArrayOf(batch.size.toLong(), 1L, height.toLong(), paddedW.toLong())
            )
            inputs[recInputWidthsName] = OnnxTensor.createTensor(
                env, LongBuffer.wrap(widthsArr), longArrayOf(batch.size.toLong())
            )
            acc.preMs += (System.nanoTime() - tPre) / 1e6

            val tInf = System.nanoTime()
            val res = session.run(inputs, opts)
            acc.recInfMs += (System.nanoTime() - tInf) / 1e6

            val tCopy = System.nanoTime()
            val steps: Int
            val ids: LongArray
            val conf: FloatArray
            val lengths: LongArray
            res.use { r ->
                val idsTensor = r.get("ids").get() as OnnxTensor
                val confTensor = r.get("conf").get() as OnnxTensor
                val lenTensor = r.get("lengths").get() as OnnxTensor

                steps = idsTensor.info.shape[1].toInt()
                val idsBuf = idsTensor.longBuffer
                ids = LongArray(idsBuf.remaining()).also { idsBuf.get(it) }
                val confBuf = confTensor.floatBuffer
                conf = FloatArray(confBuf.remaining()).also { confBuf.get(it) }
                val lenBuf = lenTensor.longBuffer
                lengths = LongArray(lenBuf.remaining()).also { lenBuf.get(it) }
            }
            acc.recPostCopyMs += (System.nanoTime() - tCopy) / 1e6

            val tPost = System.nanoTime()
            val out = ArrayList<String>(batch.size)
            for (k in batch.indices) {
                val valid = lengths.getOrElse(k) { steps.toLong() }.toInt().coerceIn(0, steps)
                acc.recBoxCount++
                acc.recStepsSum += valid
                if (valid > acc.recStepsMax) acc.recStepsMax = valid
                var prev = 0L
                var sum = 0f
                var read = 0
                val sb = StringBuilder()
                val rowOff = k * steps
                for (t in 0 until valid) {
                    val id = ids[rowOff + t]
                    val c = conf[rowOff + t]
                    if (id != 0L && id != prev) {
                        val idx = (id - 1L).toInt()
                        if (idx in tokens.indices) {
                            sb.append(tokens[idx])
                            sum += c
                            read++
                        }
                    }
                    prev = id
                }
                val mean = if (read > 0) sum / read.toFloat() else 0f
                if (read == 0 || mean < MIN_CONFIDENCE) {
                    out.add("")
                } else {
                    out.add(Normalizer.normalize(sb.toString(), Normalizer.Form.NFC).trim())
                }
            }
            acc.recPostDecodeMs += (System.nanoTime() - tPost) / 1e6
            return out
        } finally {
            inputs.values.forEach { it.close() }
        }
    }

    private fun isDark(grey: ByteArray): Boolean {
        if (grey.isEmpty()) return false
        val sorted = IntArray(grey.size) { grey[it].toInt() and 0xFF }
        sorted.sort()
        fun at(q: Float): Float = sorted[((sorted.size - 1) * q).roundToInt()].toFloat()
        val lo = at(0.02f)
        val med = at(0.5f)
        val hi = at(0.98f)
        return hi - med > 2f * (med - lo) + 8f
    }

    private fun resizeGreyBilinear(src: ByteArray, sw: Int, sh: Int, dw: Int, dh: Int): ByteArray {
        val dst = ByteArray(dw * dh)
        val xRatio = sw.toFloat() / dw.toFloat()
        val yRatio = sh.toFloat() / dh.toFloat()
        for (y in 0 until dh) {
            val fy = (y + 0.5f) * yRatio - 0.5f
            val y0 = floor(fy).toInt().coerceIn(0, sh - 1)
            val y1 = (y0 + 1).coerceIn(0, sh - 1)
            val wy = (fy - y0).coerceIn(0f, 1f)
            val row0 = y0 * sw
            val row1 = y1 * sw
            val dstRow = y * dw
            for (x in 0 until dw) {
                val fx = (x + 0.5f) * xRatio - 0.5f
                val x0 = floor(fx).toInt().coerceIn(0, sw - 1)
                val x1 = (x0 + 1).coerceIn(0, sw - 1)
                val wx = (fx - x0).coerceIn(0f, 1f)
                val v00 = src[row0 + x0].toInt() and 0xFF
                val v10 = src[row0 + x1].toInt() and 0xFF
                val v01 = src[row1 + x0].toInt() and 0xFF
                val v11 = src[row1 + x1].toInt() and 0xFF
                val top = v00 + (v10 - v00) * wx
                val bot = v01 + (v11 - v01) * wx
                dst[dstRow + x] = (top + (bot - top) * wy).roundToInt().coerceIn(0, 255).toByte()
            }
        }
        return dst
    }

    private fun median(values: List<Float>): Float {
        if (values.isEmpty()) return 0f
        val s = values.sorted()
        val n = s.size
        return if (n % 2 == 1) s[n / 2] else (s[n / 2 - 1] + s[n / 2]) / 2f
    }

    companion object {
        private const val LINE_HEIGHT = 32
        private const val BASE_WINDOW = 3
        private const val PAD_X = 0.3f
        private const val PAD_Y = 0.2f
        private const val WIDTH_MULTIPLE = 8
        private const val MAX_WIDTH = 4096
        private const val MIN_CONFIDENCE = 0.5f
        private const val BATCH = 16
        private const val DET_LONG_SIDE = 1024
        private const val DET_MULTIPLE = 32
        private const val DET_STRIDE = 2f
        private const val ADAPTIVE_MIN_H = 9f
        private const val ADAPTIVE_TARGET_H = 12f
        private const val ADAPTIVE_MAX_SIDE = 2048f
        private const val CORE_X_SHRINK = 0.15f
    }
}
