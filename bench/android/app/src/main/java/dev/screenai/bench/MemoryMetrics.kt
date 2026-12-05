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
    val capacityPerCore: List<Long?>,
    val cpuPartPerCore: List<String?>,
    val autoHalfCores: Int,
    val perfCoreCount: Int,
    val usedFreqFallback: Boolean,
    val capacityRuleCount: Int?,
) {
    /** 0-based CPU indices whose cpu_capacity >= 85% of max capacity (empty if cpu_capacity unreadable). */
    fun bigCoreIndices(): List<Int> {
        val validCaps = capacityPerCore.filterNotNull().filter { it > 0L }
        if (validCaps.isEmpty()) return emptyList()
        val maxCap = validCaps.max()
        val thresh = (maxCap * 85L) / 100L
        return capacityPerCore.mapIndexedNotNull { idx, cap ->
            if (cap != null && cap >= thresh) idx else null
        }
    }

    fun formatLine(): String {
        val perCore = (0 until totalCores).joinToString(", ") { i ->
            val f = maxFreqKhzPerCore.getOrNull(i)?.takeIf { it > 0L }?.let { "${it / 1000L}MHz" } ?: "?"
            val c = capacityPerCore.getOrNull(i)?.toString() ?: "?"
            val p = cpuPartPerCore.getOrNull(i) ?: "?"
            "cpu$i=$f/cap=$c/part=$p"
        }
        val freqSrc = if (usedFreqFallback) "fallback" else "cpufreq>=85%"
        val capStr = capacityRuleCount?.toString() ?: "n/a"
        return "cores=$totalCores, auto(half)=$autoHalfCores, freqRule=$perfCoreCount ($freqSrc), capacityRule=$capStr (cpu_capacity>=85%) [$perCore]"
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
     * Reads per-core cpufreq max, cpu_capacity, and /proc/cpuinfo CPU part.
     * Computes both:
     *  - freqRule (used for `auto` for now): cores with max freq >= 85% of fastest, clamped to 1..4
     *    (fallback: 4 if >= 8 cores else cores/2, clamped to 1..4).
     *  - capacityRule: cores with cpu_capacity >= 85% of max capacity, clamped to 1..4.
     */
    fun detectCpuTopology(): CpuTopology {
        val total = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
        val freqs = ArrayList<Long?>(total)
        val caps = ArrayList<Long?>(total)
        for (i in 0 until total) {
            val khz = readLongFile("/sys/devices/system/cpu/cpu$i/cpufreq/cpuinfo_max_freq")
                ?: readLongFile("/sys/devices/system/cpu/cpu$i/cpufreq/scaling_max_freq")
            freqs.add(khz)
            caps.add(readLongFile("/sys/devices/system/cpu/cpu$i/cpu_capacity"))
        }
        val partsMap = parseCpuInfoParts()
        val parts = (0 until total).map { partsMap[it] }

        val validFreqs = freqs.filterNotNull().filter { it > 0L }
        val freqRule: Int
        val usedFallback: Boolean
        if (validFreqs.isNotEmpty()) {
            val fastest = validFreqs.max()
            val threshold = (fastest * 85L) / 100L
            freqRule = validFreqs.count { it >= threshold }.coerceIn(1, 4)
            usedFallback = false
        } else {
            freqRule = (if (total >= 8) 4 else (total / 2)).coerceIn(1, 4)
            usedFallback = true
        }

        val validCaps = caps.filterNotNull().filter { it > 0L }
        val capRule: Int? = if (validCaps.isNotEmpty()) {
            val maxCap = validCaps.max()
            val capThresh = (maxCap * 85L) / 100L
            validCaps.count { it >= capThresh }.coerceIn(1, 4)
        } else {
            null
        }

        val autoHalf = (total / 2).coerceIn(1, 4)

        return CpuTopology(
            totalCores = total,
            maxFreqKhzPerCore = freqs,
            capacityPerCore = caps,
            cpuPartPerCore = parts,
            autoHalfCores = autoHalf,
            perfCoreCount = freqRule,
            usedFreqFallback = usedFallback,
            capacityRuleCount = capRule,
        )
    }

    private fun parseCpuInfoParts(): Map<Int, String> {
        val out = HashMap<Int, String>()
        try {
            val f = File("/proc/cpuinfo")
            if (!f.isFile || !f.canRead()) return out
            var currentCpu = -1
            f.forEachLine { line ->
                val colon = line.indexOf(':')
                if (colon <= 0) return@forEachLine
                val key = line.substring(0, colon).trim().lowercase(Locale.US)
                val valStr = line.substring(colon + 1).trim()
                when (key) {
                    "processor" -> currentCpu = valStr.toIntOrNull() ?: -1
                    "cpu part" -> if (currentCpu >= 0) out[currentCpu] = valStr
                }
            }
        } catch (_: Throwable) {
        }
        return out
    }

    private fun readLongFile(path: String): Long? = try {
        val f = File(path)
        if (f.isFile && f.canRead()) f.readText().trim().toLongOrNull() else null
    } catch (_: Throwable) {
        null
    }

    /** Device model, Android version, total RAM, ABI, and CPU topology (never serials or identifiers). */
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
