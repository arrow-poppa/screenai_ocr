// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import android.os.Build
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.InputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone

/**
 * Self-diagnosing crash forensics on device without adb:
 * - Reads `ActivityManager.getHistoricalProcessExitReasons` for main and `:ocr` (API 30+).
 * - Includes `filesDir/last_crash.txt` (Java stack trace) for REASON_CRASH.
 * - Extracts printable strings (signal, abort, .so frames, functions, capped at ~150 lines)
 *   from native tombstones (including API 31+ protobuf tombstones) for REASON_CRASH_NATIVE.
 * - Shows trace head for REASON_ANR.
 * - Labels REASON_LOW_MEMORY or SIGNALED with signal 9 as "killed by the system (memory)".
 */
object CrashForensics {
    private const val MAX_TOMBSTONE_LINES = 150
    private const val MAX_ANR_LINES = 100
    private const val MAX_TRACE_READ_BYTES = 1024 * 1024 // 1 MiB safety cap

    fun latestExitSummary(context: Context): String {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) {
            val f = File(context.filesDir, "last_crash.txt")
            return if (f.isFile) "Java crash (see last_crash.txt)" else "exit reason unavailable (API < 30)"
        }
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager ?: return "ActivityManager unavailable"
        val exits = try {
            am.getHistoricalProcessExitReasons(context.packageName, 0, 10)
        } catch (t: Throwable) {
            return "getHistoricalProcessExitReasons failed: ${t.message}"
        }
        val first = exits.firstOrNull { isAbnormalReason(it.reason, it.status) } ?: exits.firstOrNull()
            ?: return "no historical exit recorded"
        val rName = reasonName(first.reason)
        val memTag = if (isMemoryKill(first.reason, first.status)) " — killed by the system (memory)" else ""
        val pssMb = first.pss / 1024.0
        val rssMb = first.rss / 1024.0
        return String.format(
            Locale.US,
            "%s [%s] status=%d%s (PSS=%.1f MB, RSS=%.1f MB, desc=%s)",
            first.processName, rName, first.status, memTag, pssMb, rssMb, first.description ?: "-",
        )
    }

    fun hasNotableExit(context: Context): Boolean {
        if (File(context.filesDir, "last_crash.txt").isFile) return true
        if (File(context.filesDir, "last_crash_ocr.txt").isFile) return true
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return false
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager ?: return false
        val exits = try {
            am.getHistoricalProcessExitReasons(context.packageName, 0, 5)
        } catch (_: Throwable) {
            return false
        }
        return exits.any { isAbnormalReason(it.reason, it.status) }
    }

    fun buildCrashReport(context: Context): String = buildString {
        appendLine("## Crash Forensics Report")
        val fmt = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US).apply {
            timeZone = TimeZone.getTimeZone("UTC")
        }

        val lastCrashFile = File(context.filesDir, "last_crash.txt")
        val lastCrashOcrFile = File(context.filesDir, "last_crash_ocr.txt")
        val checkpoint = BenchCheckpoint.loadState(context)
        if (checkpoint != null) {
            appendLine("- **Last checkpoint:** inProgress=${checkpoint.inProgress}, section=`${checkpoint.section}`, engine=`${checkpoint.engine}`, threads=`${checkpoint.threads}`, page=${checkpoint.pageIndex}, stepId=`${checkpoint.currentStepId}`")
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
            val exits = try {
                am?.getHistoricalProcessExitReasons(context.packageName, 0, 10).orEmpty()
            } catch (t: Throwable) {
                appendLine("- `getHistoricalProcessExitReasons` error: `${t.message}`")
                emptyList()
            }
            if (exits.isEmpty()) {
                appendLine("- No historical process exit entries returned by ActivityManager.")
            } else {
                appendLine()
                appendLine("### Historical Process Exits (main & `:ocr`, last ${exits.size})")
                var shownJavaCrash = false
                for ((idx, info) in exits.withIndex()) {
                    val reasonStr = reasonName(info.reason)
                    val memNote = if (isMemoryKill(info.reason, info.status)) " **[killed by the system (memory)]**" else ""
                    val ts = fmt.format(Date(info.timestamp))
                    val pssMb = info.pss / 1024.0
                    val rssMb = info.rss / 1024.0
                    appendLine(
                        String.format(
                            Locale.US,
                            "%d. **%s** (`%s`) — **%s** (status/sig=%d)%s | importance=%d | PSS=%.1f MB, RSS=%.1f MB | desc=`%s`",
                            idx + 1, ts, info.processName, reasonStr, info.status, memNote,
                            info.importance, pssMb, rssMb, info.description ?: "-",
                        )
                    )

                    if (info.reason == ApplicationExitInfo.REASON_CRASH && !shownJavaCrash) {
                        val cf = if (info.processName.endsWith(":ocr")) lastCrashOcrFile else lastCrashFile
                        if (cf.isFile) {
                            shownJavaCrash = true
                            appendLine("```text")
                            appendLine(cf.readText(Charsets.UTF_8).lines().take(120).joinToString("\n"))
                            appendLine("```")
                        }
                    } else if (info.reason == ApplicationExitInfo.REASON_CRASH_NATIVE) {
                        val tombstoneLines = extractNativeTombstone(info)
                        if (tombstoneLines.isNotEmpty()) {
                            appendLine("```text")
                            tombstoneLines.forEach { appendLine(it) }
                            appendLine("```")
                        } else {
                            appendLine("  - *(No tombstone trace stream available from ActivityManager)*")
                        }
                    } else if (info.reason == ApplicationExitInfo.REASON_ANR) {
                        val anrLines = extractTextTraceHead(info, MAX_ANR_LINES)
                        if (anrLines.isNotEmpty()) {
                            appendLine("```text")
                            anrLines.forEach { appendLine(it) }
                            appendLine("```")
                        }
                    }
                }
            }
        } else {
            appendLine("- `getHistoricalProcessExitReasons` requires Android 11+ (current API ${Build.VERSION.SDK_INT}).")
        }

        if (lastCrashFile.isFile) {
            appendLine()
            appendLine("### Saved Java Crash (`last_crash.txt`)")
            appendLine("```text")
            appendLine(lastCrashFile.readText(Charsets.UTF_8).lines().take(120).joinToString("\n"))
            appendLine("```")
        }
        if (lastCrashOcrFile.isFile) {
            appendLine()
            appendLine("### Saved `:ocr` Java Crash (`last_crash_ocr.txt`)")
            appendLine("```text")
            appendLine(lastCrashOcrFile.readText(Charsets.UTF_8).lines().take(120).joinToString("\n"))
            appendLine("```")
        }
    }

    private fun isAbnormalReason(reason: Int, status: Int): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return false
        return reason == ApplicationExitInfo.REASON_CRASH ||
            reason == ApplicationExitInfo.REASON_CRASH_NATIVE ||
            reason == ApplicationExitInfo.REASON_ANR ||
            reason == ApplicationExitInfo.REASON_LOW_MEMORY ||
            reason == ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE ||
            (reason == ApplicationExitInfo.REASON_SIGNALED && status == 9) ||
            reason == ApplicationExitInfo.REASON_SIGNALED
    }

    private fun isMemoryKill(reason: Int, status: Int): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return false
        return reason == ApplicationExitInfo.REASON_LOW_MEMORY ||
            (reason == ApplicationExitInfo.REASON_SIGNALED && status == 9)
    }

    private fun reasonName(reason: Int): String {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return "UNKNOWN($reason)"
        return when (reason) {
            ApplicationExitInfo.REASON_EXIT_SELF -> "REASON_EXIT_SELF"
            ApplicationExitInfo.REASON_SIGNALED -> "REASON_SIGNALED"
            ApplicationExitInfo.REASON_LOW_MEMORY -> "REASON_LOW_MEMORY"
            ApplicationExitInfo.REASON_CRASH -> "REASON_CRASH"
            ApplicationExitInfo.REASON_CRASH_NATIVE -> "REASON_CRASH_NATIVE"
            ApplicationExitInfo.REASON_ANR -> "REASON_ANR"
            ApplicationExitInfo.REASON_INITIALIZATION_FAILURE -> "REASON_INITIALIZATION_FAILURE"
            ApplicationExitInfo.REASON_PERMISSION_CHANGE -> "REASON_PERMISSION_CHANGE"
            ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE -> "REASON_EXCESSIVE_RESOURCE_USAGE"
            ApplicationExitInfo.REASON_USER_REQUESTED -> "REASON_USER_REQUESTED"
            ApplicationExitInfo.REASON_USER_STOPPED -> "REASON_USER_STOPPED"
            ApplicationExitInfo.REASON_DEPENDENCY_DIED -> "REASON_DEPENDENCY_DIED"
            ApplicationExitInfo.REASON_OTHER -> "REASON_OTHER"
            14 -> "REASON_FREEZER"
            15 -> "REASON_PACKAGE_STATE_CHANGE"
            16 -> "REASON_PACKAGE_UPDATED"
            else -> "REASON_$reason"
        }
    }

    private fun readStreamCapped(stream: InputStream): ByteArray {
        val out = ByteArrayOutputStream()
        val buf = ByteArray(16384)
        var total = 0
        while (total < MAX_TRACE_READ_BYTES) {
            val n = stream.read(buf, 0, minOf(buf.size, MAX_TRACE_READ_BYTES - total))
            if (n <= 0) break
            out.write(buf, 0, n)
            total += n
        }
        return out.toByteArray()
    }

    private fun extractTextTraceHead(info: ApplicationExitInfo, maxLines: Int): List<String> {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return emptyList()
        return try {
            info.traceInputStream?.use { ins ->
                val bytes = readStreamCapped(ins)
                String(bytes, Charsets.UTF_8).lines().take(maxLines)
            }.orEmpty()
        } catch (_: Throwable) {
            emptyList()
        }
    }

    /**
     * Extracts readable diagnostic lines from either plain-text tombstones (API 30)
     * or protobuf tombstones (API 31+), prioritizing signal, abort message, .so paths,
     * and function symbols, capped at [MAX_TOMBSTONE_LINES].
     */
    private fun extractNativeTombstone(info: ApplicationExitInfo): List<String> {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return emptyList()
        val raw = try {
            info.traceInputStream?.use { readStreamCapped(it) }
        } catch (_: Throwable) {
            null
        } ?: return emptyList()
        if (raw.isEmpty()) return emptyList()

        // Detect plain-text tombstone (starts with "*** *** ***" or mostly printable ASCII)
        val headText = String(raw, 0, minOf(raw.size, 256), Charsets.ISO_8859_1)
        if (headText.contains("*** *** ***") || headText.contains("backtrace:")) {
            return String(raw, Charsets.UTF_8).lines().take(MAX_TOMBSTONE_LINES)
        }

        // Protobuf tombstone (API 31+): scan printable ASCII runs (>= 4 chars)
        val strings = ArrayList<String>(512)
        val sb = StringBuilder()
        for (b in raw) {
            val c = b.toInt() and 0xFF
            if (c in 0x20..0x7E) {
                sb.append(c.toChar())
            } else {
                if (sb.length >= 4) {
                    val s = sb.toString().trim()
                    if (s.length >= 4) strings.add(s)
                }
                sb.setLength(0)
            }
        }
        if (sb.length >= 4) {
            val s = sb.toString().trim()
            if (s.length >= 4) strings.add(s)
        }

        // Prioritize signal, abort, fault, .so paths, C++/JNI/Java function names, and process/thread names
        val interesting = ArrayList<String>(MAX_TOMBSTONE_LINES)
        val seen = HashSet<String>()
        fun isInteresting(s: String): Boolean {
            if (s.startsWith("SIG") || s.contains("SEGV") || s.contains("ABRT") || s.contains("BUS") || s.contains("ILL") || s.contains("FPE")) return true
            if (s.contains("Abort") || s.contains("abort") || s.contains("Fatal") || s.contains("fatal") || s.contains("Check failed") || s.contains("JNI") || s.contains("fortify")) return true
            if (s.contains(".so") || s.contains(".oat") || s.contains(".vdex") || s.contains("/lib/")) return true
            if (s.startsWith("_Z") || s.contains("::") || s.contains("Java_") || s.contains("ncnn") || s.contains("onnx") || s.contains("ort") || s.contains("screenai") || s.contains("tflite") || s.contains("lens") || s.contains("ppocr")) return true
            if (s.contains("screenai.bench") || s.contains("DefaultDispatch") || s.contains("BenchStep")) return true
            return false
        }

        for (s in strings) {
            if (interesting.size >= MAX_TOMBSTONE_LINES) break
            if (isInteresting(s) && seen.add(s)) {
                interesting.add(s.take(200))
            }
        }
        // If very few matched keywords, fall back to the first printable strings
        if (interesting.size < 20) {
            for (s in strings) {
                if (interesting.size >= MAX_TOMBSTONE_LINES) break
                if (seen.add(s)) interesting.add(s.take(200))
            }
        }
        return interesting
    }
}
