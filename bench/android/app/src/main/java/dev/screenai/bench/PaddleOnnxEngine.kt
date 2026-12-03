// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Clean-room standard PP-OCR ONNX Runtime pipeline (DB text detector + CTC greedy recognizer).
 * Keeps at most one detector + one recognizer OrtSession alive at a time; switching scripts
 * closes the previous recognizer session first.
 */
class PaddleOnnxEngine(
    private val context: Context,
    private val intraOpThreads: Int,
) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var detSession: OrtSession? = null
    private var detInputName: String = "x"
    private var recSession: OrtSession? = null
    private var recInputName: String = "x"
    private var recScriptKey: String? = null
    private var recDict: List<String> = emptyList()

    private data class Box(val x0: Int, val y0: Int, val x1: Int, val y1: Int)

    private fun makeSessionOptions(): OrtSession.SessionOptions =
        OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(intraOpThreads)
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }

    fun initForScript(script: String) {
        val key = scriptToModelKey(script)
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
            recDict = parseCharacterDict(ymlFile)
            makeSessionOptions().use { opts ->
                recSession = env.createSession(recFile.absolutePath, opts)
            }
            recInputName = recSession!!.inputNames.first()
            recScriptKey = key
        }
    }

    fun recognize(bitmap: Bitmap, script: String): List<String> {
        initForScript(script)
        val boxes = detectBoxes(bitmap)
        if (boxes.isEmpty()) return emptyList()
        val out = ArrayList<String>(boxes.size)
        for (b in boxes) {
            val cw = (b.x1 - b.x0).coerceAtLeast(1)
            val ch = (b.y1 - b.y0).coerceAtLeast(1)
            val crop = Bitmap.createBitmap(bitmap, b.x0, b.y0, cw, ch)
            val text = try {
                recognizeLine(crop)
            } finally {
                crop.recycle()
            }
            if (text.isNotBlank()) out.add(text)
        }
        return out
    }

    /** Closes active ONNX Runtime sessions without calling mallopt(M_PURGE). */
    fun closeSessionsOnly() {
        recSession?.close()
        recSession = null
        recScriptKey = null
        detSession?.close()
        detSession = null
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

    // ---- DB text detection (resize to mult-of-32, ImageNet norm, threshold + CC + unclip) ----

    private fun detectBoxes(src: Bitmap): List<Box> {
        val session = detSession ?: return emptyList()
        val origW = src.width
        val origH = src.height
        val maxSide = 960
        val ratio = if (max(origW, origH) > maxSide) maxSide.toFloat() / max(origW, origH).toFloat() else 1.0f
        val rw = (((origW * ratio) / 32f).roundToInt() * 32).coerceAtLeast(32)
        val rh = (((origH * ratio) / 32f).roundToInt() * 32).coerceAtLeast(32)

        val resized = if (rw == origW && rh == origH) src else Bitmap.createScaledBitmap(src, rw, rh, true)
        val pixels = IntArray(rw * rh)
        resized.getPixels(pixels, 0, rw, 0, 0, rw, rh)
        if (resized !== src) resized.recycle()

        // ImageNet mean/std in RGB order (NCHW)
        val hw = rw * rh
        val inputBuf = FloatBuffer.allocate(3 * hw)
        val arr = inputBuf.array()
        val meanR = 0.485f; val meanG = 0.456f; val meanB = 0.406f
        val stdR = 0.229f; val stdG = 0.224f; val stdB = 0.225f
        for (i in 0 until hw) {
            val p = pixels[i]
            val r = ((p ushr 16) and 0xFF) / 255f
            val g = ((p ushr 8) and 0xFF) / 255f
            val b = (p and 0xFF) / 255f
            arr[i] = (r - meanR) / stdR
            arr[hw + i] = (g - meanG) / stdG
            arr[2 * hw + i] = (b - meanB) / stdB
        }

        val probMap: FloatArray
        val mapH: Int
        val mapW: Int
        OnnxTensor.createTensor(env, inputBuf, longArrayOf(1L, 3L, rh.toLong(), rw.toLong())).use { tensor ->
            session.run(mapOf(detInputName to tensor)).use { result ->
                val outTensor = result[0] as OnnxTensor
                val shape = outTensor.info.shape
                mapH = shape[shape.size - 2].toInt()
                mapW = shape[shape.size - 1].toInt()
                val fb = outTensor.floatBuffer
                probMap = FloatArray(fb.remaining())
                fb.get(probMap)
            }
        }

        // Connected components on probMap >= 0.3, score filter >= 0.5, DB unclip ratio 1.5
        val thresh = 0.3f
        val boxThresh = 0.5f
        val unclipRatio = 1.5f
        val visited = BooleanArray(mapW * mapH)
        val queue = IntArray(mapW * mapH)
        val boxes = ArrayList<Box>()
        val scaleX = origW.toFloat() / mapW.toFloat()
        val scaleY = origH.toFloat() / mapH.toFloat()

        for (y in 0 until mapH) {
            val rowOff = y * mapW
            for (x in 0 until mapW) {
                val startIdx = rowOff + x
                if (visited[startIdx] || probMap[startIdx] < thresh) continue

                var head = 0
                var tail = 0
                queue[tail++] = startIdx
                visited[startIdx] = true

                var minX = x; var maxX = x
                var minY = y; var maxY = y
                var area = 0

                while (head < tail) {
                    val cur = queue[head++]
                    val cy = cur / mapW
                    val cx = cur - cy * mapW
                    area++
                    if (cx < minX) minX = cx
                    if (cx > maxX) maxX = cx
                    if (cy < minY) minY = cy
                    if (cy > maxY) maxY = cy

                    if (cx > 0) {
                        val n = cur - 1
                        if (!visited[n] && probMap[n] >= thresh) { visited[n] = true; queue[tail++] = n }
                    }
                    if (cx + 1 < mapW) {
                        val n = cur + 1
                        if (!visited[n] && probMap[n] >= thresh) { visited[n] = true; queue[tail++] = n }
                    }
                    if (cy > 0) {
                        val n = cur - mapW
                        if (!visited[n] && probMap[n] >= thresh) { visited[n] = true; queue[tail++] = n }
                    }
                    if (cy + 1 < mapH) {
                        val n = cur + mapW
                        if (!visited[n] && probMap[n] >= thresh) { visited[n] = true; queue[tail++] = n }
                    }
                }

                val bw = maxX - minX + 1
                val bh = maxY - minY + 1
                if (bw < 3 || bh < 3 || area < 9) continue

                // Mean probability inside bounding rect
                var sum = 0f
                var cnt = 0
                for (yy in minY..maxY) {
                    val ro = yy * mapW
                    for (xx in minX..maxX) {
                        sum += probMap[ro + xx]
                        cnt++
                    }
                }
                if (cnt == 0 || (sum / cnt) < boxThresh) continue

                // Standard DB unclip distance: d = area * unclipRatio / perimeter
                val rectArea = (bw * bh).toFloat()
                val perimeter = 2f * (bw + bh).toFloat()
                val d = rectArea * unclipRatio / perimeter
                val ux0 = ((minX - d) * scaleX).roundToInt().coerceIn(0, origW - 1)
                val uy0 = ((minY - d) * scaleY).roundToInt().coerceIn(0, origH - 1)
                val ux1 = ((maxX + 1 + d) * scaleX).roundToInt().coerceIn(ux0 + 1, origW)
                val uy1 = ((maxY + 1 + d) * scaleY).roundToInt().coerceIn(uy0 + 1, origH)
                if (ux1 - ux0 >= 4 && uy1 - uy0 >= 4) {
                    boxes.add(Box(ux0, uy0, ux1, uy1))
                }
            }
        }

        // Reading order: top-to-bottom, grouping lines within 12 px vertical band left-to-right.
        boxes.sortWith(Comparator { a, b ->
            val dy = a.y0 - b.y0
            if (kotlin.math.abs(dy) <= 12) a.x0.compareTo(b.x0) else dy
        })
        return boxes
    }

    // ---- CTC greedy line recognizer ----

    private fun recognizeLine(crop: Bitmap): String {
        val session = recSession ?: return ""
        val targetH = 48
        val targetW = ((crop.width.toFloat() * targetH / crop.height.toFloat()).roundToInt())
            .coerceIn(targetH, 1024)
        val resized = Bitmap.createScaledBitmap(crop, targetW, targetH, true)
        val pixels = IntArray(targetW * targetH)
        resized.getPixels(pixels, 0, targetW, 0, 0, targetW, targetH)
        resized.recycle()

        val hw = targetW * targetH
        val inputBuf = FloatBuffer.allocate(3 * hw)
        val arr = inputBuf.array()
        // PP-OCRv5/v6 rec normalization: (pixel / 255 - 0.5) / 0.5 in RGB/BGR symmetric range [-1, 1]
        for (i in 0 until hw) {
            val p = pixels[i]
            val r = (((p ushr 16) and 0xFF) / 255f - 0.5f) / 0.5f
            val g = (((p ushr 8) and 0xFF) / 255f - 0.5f) / 0.5f
            val b = ((p and 0xFF) / 255f - 0.5f) / 0.5f
            arr[i] = r
            arr[hw + i] = g
            arr[2 * hw + i] = b
        }

        OnnxTensor.createTensor(env, inputBuf, longArrayOf(1L, 3L, targetH.toLong(), targetW.toLong())).use { tensor ->
            session.run(mapOf(recInputName to tensor)).use { result ->
                val outTensor = result[0] as OnnxTensor
                val shape = outTensor.info.shape
                val steps = shape[shape.size - 2].toInt()
                val classes = shape[shape.size - 1].toInt()
                val fb = outTensor.floatBuffer
                val logits = FloatArray(fb.remaining())
                fb.get(logits)

                val sb = StringBuilder()
                var prev = 0
                for (t in 0 until steps) {
                    val base = t * classes
                    var bestIdx = 0
                    var bestVal = logits[base]
                    for (c in 1 until classes) {
                        val v = logits[base + c]
                        if (v > bestVal) {
                            bestVal = v
                            bestIdx = c
                        }
                    }
                    if (bestIdx != 0 && bestIdx != prev) {
                        val dictIdx = bestIdx - 1
                        if (dictIdx in recDict.indices) {
                            sb.append(recDict[dictIdx])
                        }
                    }
                    prev = bestIdx
                }
                return sb.toString().trim()
            }
        }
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
}
