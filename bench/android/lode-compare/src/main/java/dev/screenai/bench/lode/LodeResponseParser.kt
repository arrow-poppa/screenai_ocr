// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Chimahon chimahon-local-ocr/src/main/java/chimahon/local/ocr/LensResponseParser.kt (GPL-3.0).
package dev.screenai.bench.lode

import java.nio.ByteBuffer
import java.nio.ByteOrder

data class LodeParseResult(
    val lines: List<String>,
    val dirCounts: Map<Int, Int>,
)

internal object LodeResponseParser {
    private data class Field(
        val number: Int,
        val wireType: Int,
        val text: String? = null,
        val numberValue: Double? = null,
        val child: Message? = null,
    )

    private class Message(val depth: Int) {
        val fields = mutableListOf<Field>()
    }

    private const val DIR_LINE = 4
    private const val DIR_LINE_ALT = 3
    private const val DIR_CHAR = 2
    private const val DIR_CHAR_ALT = 0

    private val blockedTexts = setOf(
        "Jpan", "Hani", "Kore", "Latn", "Arab", "Cyrl", "Grek",
        "Hebr", "Thai", "Deva", "Beng", "Gujr", "Guru", "Geor",
        "Knda", "Mlym", "Taml", "Telu", "Sinh",
        "google_ocr", "Unsupported", "Request", "mediapipe",
    )

    fun parseLines(data: ByteArray): List<String> = parseWithDiag(data).lines

    fun parseWithDiag(data: ByteArray): LodeParseResult {
        val emptyCounts = mapOf(0 to 0, 2 to 0, 3 to 0, 4 to 0)
        val root = parseMessage(data, 0, data.size, 0) ?: return LodeParseResult(emptyList(), emptyCounts)
        val inner = findInnerDataMessage(root) ?: return LodeParseResult(emptyList(), emptyCounts)
        val imageInfo = inner.fields.firstOrNull { it.number == 2 }?.child ?: return LodeParseResult(emptyList(), emptyCounts)
        val entries = imageInfo.fields.filter { it.number == 7 && it.child != null }

        data class RawEntry(val dir: Int, val text: String?)
        val dirCounts = linkedMapOf(0 to 0, 2 to 0, 3 to 0, 4 to 0)
        val parsed = entries.mapNotNull { entry ->
            val msg = entry.child ?: return@mapNotNull null
            val dir = msg.fields.firstOrNull { it.number == 4 }?.numberValue?.toInt() ?: return@mapNotNull null
            if (dir != DIR_LINE && dir != DIR_LINE_ALT && dir != DIR_CHAR && dir != DIR_CHAR_ALT) {
                return@mapNotNull null
            }
            dirCounts[dir] = (dirCounts[dir] ?: 0) + 1
            val text = msg.fields.firstOrNull { it.number == 15 }?.text?.let { cleanText(it) }
            RawEntry(dir, text)
        }

        val out = ArrayList<String>()
        var i = 0
        while (i < parsed.size) {
            if (parsed[i].dir != DIR_LINE && parsed[i].dir != DIR_LINE_ALT) {
                i++
                continue
            }
            val lineEntry = parsed[i++]
            var emitted = false
            if (!lineEntry.text.isNullOrEmpty() && lineEntry.text !in blockedTexts) {
                out.add(lineEntry.text)
                emitted = true
            }
            // Per line group, emit ONLY the line-level entry (first valid entry in the group)
            // and drop the per-word entries that follow it.
            while (i < parsed.size && parsed[i].dir != DIR_LINE && parsed[i].dir != DIR_LINE_ALT) {
                val e = parsed[i++]
                if (!emitted && (e.dir == DIR_CHAR || e.dir == DIR_CHAR_ALT) && !e.text.isNullOrEmpty() && e.text !in blockedTexts) {
                    out.add(e.text)
                    emitted = true
                }
            }
        }
        return LodeParseResult(out, dirCounts)
    }

    private fun findInnerDataMessage(root: Message): Message? {
        fun visit(message: Message): Message? {
            val imgInfo = message.fields.firstOrNull { it.number == 2 }?.child ?: return null
            val hasWidth = imgInfo.fields.any { it.number == 1 && it.numberValue != null && it.numberValue.toInt() in 100..20000 }
            val hasHeight = imgInfo.fields.any { it.number == 2 && it.numberValue != null && it.numberValue.toInt() in 100..20000 }
            val hasEntries = imgInfo.fields.count { it.number == 7 && it.child != null } >= 2
            if (hasWidth && hasHeight && hasEntries) return message
            for (field in message.fields) {
                field.child?.let { visit(it) }?.let { return it }
            }
            return null
        }
        return visit(root)
    }

    private fun cleanText(text: String): String {
        val cleaned = text.replace('\u0000', ' ').replace('\n', ' ').replace('\r', ' ').trim()
        if (cleaned.isEmpty()) return ""
        val printable = cleaned.count { it.code in 0x20..0x7E || it.code >= 0xA0 }
        return if (printable >= cleaned.length * 9 / 10) cleaned else ""
    }

    private fun parseMessage(data: ByteArray, start: Int, end: Int, depth: Int): Message? {
        if (depth > 14 || start >= end) return null
        var pos = start
        val message = Message(depth)
        while (pos < end) {
            val keyRead = readVarint(data, pos, end) ?: return null
            val key = keyRead.first
            pos = keyRead.second
            val fieldNumber = (key ushr 3).toInt()
            val wireType = (key and 7L).toInt()
            if (fieldNumber == 0) return null
            when (wireType) {
                0 -> {
                    val v = readVarint(data, pos, end) ?: return null
                    pos = v.second
                    message.fields += Field(fieldNumber, wireType, numberValue = v.first.toDouble())
                }
                1 -> {
                    if (pos + 8 > end) return null
                    val v = ByteBuffer.wrap(data, pos, 8).order(ByteOrder.LITTLE_ENDIAN).double
                    pos += 8
                    message.fields += Field(fieldNumber, wireType, numberValue = v)
                }
                2 -> {
                    val lenRead = readVarint(data, pos, end) ?: return null
                    val len = lenRead.first
                    if (len < 0L || len > Int.MAX_VALUE) return null
                    pos = lenRead.second
                    val next = pos + len.toInt()
                    if (next < pos || next > end) return null
                    val text = readableText(data, pos, next)
                    val child = parseMessage(data, pos, next, depth + 1)
                    message.fields += Field(fieldNumber, wireType, text = text, child = child)
                    pos = next
                }
                5 -> {
                    if (pos + 4 > end) return null
                    val v = ByteBuffer.wrap(data, pos, 4).order(ByteOrder.LITTLE_ENDIAN).float.toDouble()
                    pos += 4
                    message.fields += Field(fieldNumber, wireType, numberValue = v)
                }
                else -> return null
            }
        }
        return if (pos == end && message.fields.isNotEmpty()) message else null
    }

    private fun readVarint(data: ByteArray, start: Int, end: Int): Pair<Long, Int>? {
        var pos = start
        var shift = 0
        var value = 0L
        while (pos < end && shift < 64) {
            val b = data[pos++].toInt() and 0xFF
            value = value or ((b and 0x7F).toLong() shl shift)
            if ((b and 0x80) == 0) return value to pos
            shift += 7
        }
        return null
    }

    private fun readableText(data: ByteArray, start: Int, end: Int): String? {
        val size = end - start
        if (size !in 1..500) return null
        val text = try {
            String(data, start, size, Charsets.UTF_8)
        } catch (_: Throwable) {
            return null
        }
        if ('\uFFFD' in text) return null
        val cleaned = cleanText(text)
        return cleaned.ifEmpty { null }
    }
}
