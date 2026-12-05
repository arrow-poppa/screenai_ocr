// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

import android.app.Application
import android.os.Build
import android.os.Process
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone

/**
 * Installs a process-wide uncaught exception handler that persists the Java stack trace
 * to `filesDir/last_crash.txt` (or `last_crash_ocr.txt` in `:ocr`) before delegating
 * to the platform default handler.
 */
class BenchApp : Application() {
    override fun onCreate() {
        super.onCreate()
        val prev = Thread.getDefaultUncaughtExceptionHandler()
        val dir = filesDir
        val procName = if (Build.VERSION.SDK_INT >= 28) getProcessName() else packageName
        val isOcr = procName.endsWith(":ocr")
        val targetName = if (isOcr) "last_crash_ocr.txt" else "last_crash.txt"

        Thread.setDefaultUncaughtExceptionHandler { thread, throwable ->
            try {
                val fmt = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSS'Z'", Locale.US).apply {
                    timeZone = TimeZone.getTimeZone("UTC")
                }
                val text = buildString {
                    appendLine("Timestamp: ${fmt.format(Date())}")
                    appendLine("Process: $procName (pid=${Process.myPid()})")
                    appendLine("Thread: ${thread.name} (id=${thread.id})")
                    appendLine("Exception: ${throwable.javaClass.name}: ${throwable.message}")
                    appendLine()
                    append(throwable.stackTraceToString())
                }
                File(dir, targetName).writeText(text, Charsets.UTF_8)
            } catch (_: Throwable) {
                // Never mask the original crash
            }
            prev?.uncaughtException(thread, throwable)
        }
    }
}
