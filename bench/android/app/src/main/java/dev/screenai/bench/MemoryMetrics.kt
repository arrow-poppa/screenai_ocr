// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.Debug
import java.util.Locale

data class MemSample(
    val totalPssKb: Int,
    val nativePssKb: Int,
    val nativeHeapAllocKb: Long,
    val vmRssKb: Long,
    val vmHwmKb: Long,
) {
    fun pssMb(): Double = totalPssKb / 1024.0
    fun nativeHeapMb(): Double = nativeHeapAllocKb / 1024.0
    fun formatShort(): String = String.format(
        Locale.US,
        "PSS %.1f MB (natHeap %.1f MB)",
        pssMb(),
        nativeHeapMb(),
    )
}

data class DeviceSummary(
    val model: String,
    val androidVersion: String,
    val sdkInt: Int,
    val totalRamMb: Long,
    val abis: String,
) {
    fun formatLine(): String =
        "$model | Android $androidVersion (API $sdkInt) | RAM ${totalRamMb} MB | ABI $abis"
}

object MemoryMetrics {
    fun sampleSelf(): MemSample {
        val mi = Debug.MemoryInfo()
        Debug.getMemoryInfo(mi)
        val proc = ScreenAiNative.nativeGetProcStatusKb()
        return MemSample(
            totalPssKb = mi.totalPss,
            nativePssKb = mi.nativePss,
            nativeHeapAllocKb = Debug.getNativeHeapAllocatedSize() / 1024L,
            vmRssKb = proc.getOrElse(0) { -1L },
            vmHwmKb = proc.getOrElse(1) { -1L },
        )
    }

    /** Device model, Android version, total RAM, and ABI only (never serials or identifiers). */
    fun deviceSummary(context: Context): DeviceSummary {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        am.getMemoryInfo(memInfo)
        val model = listOf(Build.MANUFACTURER, Build.MODEL)
            .filter { it.isNotBlank() }
            .distinct()
            .joinToString(" ")
        return DeviceSummary(
            model = model,
            androidVersion = Build.VERSION.RELEASE ?: "unknown",
            sdkInt = Build.VERSION.SDK_INT,
            totalRamMb = memInfo.totalMem / (1024L * 1024L),
            abis = Build.SUPPORTED_ABIS.joinToString(","),
        )
    }
}
