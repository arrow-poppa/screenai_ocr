// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.Debug
import java.io.File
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

data class CpuTopology(
    val totalCores: Int,
    val maxFreqKhzPerCore: List<Long?>,
    val perfCoreCount: Int,
    val usedFallback: Boolean,
) {
    fun formatLine(): String {
        val freqs = maxFreqKhzPerCore.mapIndexed { idx, khz ->
            val mhz = if (khz != null && khz > 0L) "${khz / 1000L}MHz" else "?"
            "cpu$idx=$mhz"
        }.joinToString(", ")
        val src = if (usedFallback) "fallback" else "cpufreq>=85%"
        return "cores=$totalCores, perfCores=$perfCoreCount ($src) [$freqs]"
    }
}

data class DeviceSummary(
    val model: String,
    val androidVersion: String,
    val sdkInt: Int,
    val totalRamMb: Long,
    val abis: String,
    val cpu: CpuTopology,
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

    /**
     * Performance-core heuristic:
     * Count cores whose `cpuinfo_max_freq` is within 15% of the fastest core, clamped to 1..4;
     * fall back to 4 if there are 8+ cores, else half the cores (clamped to 1..4).
     */
    fun detectCpuTopology(): CpuTopology {
        val total = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
        val freqs = ArrayList<Long?>(total)
        for (i in 0 until total) {
            val khz = readLongFile("/sys/devices/system/cpu/cpu$i/cpufreq/cpuinfo_max_freq")
                ?: readLongFile("/sys/devices/system/cpu/cpu$i/cpufreq/scaling_max_freq")
            freqs.add(khz)
        }
        val valid = freqs.filterNotNull().filter { it > 0L }
        if (valid.isNotEmpty()) {
            val fastest = valid.max()
            val threshold = (fastest * 85L) / 100L
            val perfCount = valid.count { it >= threshold }.coerceIn(1, 4)
            return CpuTopology(total, freqs, perfCount, usedFallback = false)
        }
        val fallback = (if (total >= 8) 4 else (total / 2)).coerceIn(1, 4)
        return CpuTopology(total, freqs, fallback, usedFallback = true)
    }

    private fun readLongFile(path: String): Long? = try {
        val f = File(path)
        if (f.isFile && f.canRead()) f.readText().trim().toLongOrNull() else null
    } catch (_: Throwable) {
        null
    }

    /** Device model, Android version, total RAM, ABI, and CPU frequencies (never serials or identifiers). */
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
            cpu = detectCpuTopology(),
        )
    }
}
