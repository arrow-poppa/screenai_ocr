// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.Message
import android.os.Messenger
import dev.screenai.bench.lode.LodeBenchEngine
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeout
import org.json.JSONObject
import java.util.Locale

data class BenchPage(
    val file: String,
    val category: String,
    val lang: String,
    val script: String,
    val layout: String,
    val width: Int,
    val height: Int,
    val groundTruth: String,
    val macArm64Sha256: String,
    val macArm64BaseSha256: String,
    val linuxArm64Sha256: String,
    val linuxArm64BaseSha256: String,
)

data class BenchConfig(
    val label: String,
    val threads: Int,
    val pool: Int,
    val lightMode: Boolean,
    val shared: Boolean,
    val recBatch: Int = 8,
    val enabledScripts: String? = "NONE",
)

data class ConfigResult(
    val config: BenchConfig,
    val pageCount: Int,
    val coldInitMs: Double,
    val firstPageMs: Double,
    val medianPageMs: Double,
    val reinitMs: Double,
    val reinitPageMs: Double,
    val pssStart: MemSample,
    val pssAfterInit: MemSample,
    val pssAfterFirst: MemSample,
    val pssPeak: MemSample,
    val pssAfterPurge: MemSample,
    val pssAfterReinitPage: MemSample,
    val purgeRc: Int,
    val perLangCerPct: Map<String, Double>,
)

data class EngineCompareRow(
    val engineName: String,
    val initMs: Double,
    val firstPageMs: Double,
    val medianPageMs: Double,
    val pssStart: MemSample,
    val pssAfterInit: MemSample,
    val pssAfterFirst: MemSample,
    val pssPeak: MemSample,
    val pssAfterUnload: MemSample,
    val perLangCerPct: Map<String, Double>,
)

data class AllowlistCompareResult(
    val allEnabledPeakPssMb: Double,
    val allEnabledMeanCerPct: Double,
    val scopedPeakPssMb: Double,
    val scopedMeanCerPct: Double,
    val scopedPeakByScriptMb: Map<String, Double>,
    val installedCount: Int,
)

data class IsolationResult(
    val mainBefore: MemSample,
    val mainDuring: MemSample,
    val mainAfter: MemSample,
    val childPssKb: Int,
    val childNativeHeapKb: Long,
    val childInitMs: Double,
    val childOcrMs: Double,
    val childMatchedLinux: Boolean,
    val error: String?,
)

object BenchRunner {
    // Best SCREENAI_REC_BATCH values from CI arm64 experiment (batch=4 fastest, batch=2 lowest peak).
    val EXPOSED_REC_BATCHES = listOf(4, 2)

    fun loadPages(context: Context): List<BenchPage> {
        val text = context.assets.open("bench_pages/pages_manifest.json")
            .bufferedReader().use { it.readText() }
        val root = JSONObject(text)
        val arr = root.getJSONArray("pages")
        val out = ArrayList<BenchPage>(arr.length())
        for (i in 0 until arr.length()) {
            val o = arr.getJSONObject(i)
            out.add(
                BenchPage(
                    file = o.getString("file"),
                    category = o.optString("category", ""),
                    lang = o.optString("lang", ""),
                    script = o.optString("script", ""),
                    layout = o.optString("layout", ""),
                    width = o.optInt("width", 0),
                    height = o.optInt("height", 0),
                    groundTruth = o.optString("ground_truth", ""),
                    macArm64Sha256 = o.optString("mac_arm64_sha256", ""),
                    macArm64BaseSha256 = o.optString("mac_arm64_base_sha256", ""),
                    linuxArm64Sha256 = o.optString("linux_arm64_sha256", ""),
                    linuxArm64BaseSha256 = o.optString("linux_arm64_base_sha256", ""),
                )
            )
        }
        return out
    }

    fun decodeAssetBitmap(context: Context, assetPath: String): Bitmap {
        val opts = BitmapFactory.Options().apply {
            inScaled = false
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inPremultiplied = false
        }
        return context.assets.open(assetPath).use {
            BitmapFactory.decodeStream(it, null, opts)
                ?: throw IllegalStateException("Failed to decode asset: $assetPath")
        }
    }

    suspend fun runAll(
        context: Context,
        onProgress: (String) -> Unit,
    ): String {
        val device = MemoryMetrics.deviceSummary(context)
        val modelManifest = CipdRangeDownloader.loadManifest(context)
        val modelDir = CipdRangeDownloader.modelsDir(context).absolutePath
        val installed = CipdRangeDownloader.installedScripts(context)
        val allPages = loadPages(context)

        val euroLatn = allPages.filter { it.category == "euro_latn" }
        val euroCyrl = allPages.filter { it.category == "euro_cyrl" }
        val euroGrek = allPages.filter { it.category == "euro_grek" }
        val euroAll = euroLatn + euroCyrl + euroGrek
        val jaPages = allPages.filter { it.category == "ja" }

        if (!ScreenAiNative.ensureLoaded(context)) {
            throw IllegalStateException("Failed to load libchromescreenai.so")
        }
        val libVer = ScreenAiNative.nativeGetVersion()
        val appStartMem = MemoryMetrics.sampleSelf()

        // 1. Separate correctness hash pass (not counted in Engine Comparison memory)
        val correctnessPages = euroAll + if ("Jpan" in installed) jaPages else emptyList()
        onProgress("Checking linux-arm64 hash parity on ${correctnessPages.size} pages...")
        val (macMatches, linuxMatches) = runCorrectnessPass(context, modelDir, installed, correctnessPages)

        // 2. Fair Engine Comparison on euro pages only, with continuous 50 ms PSS sampler:
        //    (a) Production ScreenAI row: per-page-script allowlist (Latn->NONE, Cyrl->Cyrl, Grek->Grek)
        onProgress("Running ScreenAI (2t/2p shared, scoped allowlist) on ${euroAll.size} European pages...")
        val (saScopedRow, scopedPeakByScriptMb) = runScreenAiEuroScoped(context, modelDir, euroAll, onProgress)

        //    (b) Reference ScreenAI row: all downloaded scripts enabled on euro pages only
        onProgress("Running ScreenAI (all scripts enabled) on ${euroAll.size} European pages...")
        val saAllEnabledRow = runScreenAiEuroAllEnabled(context, modelDir, euroAll, onProgress)

        val allowlistCompare = AllowlistCompareResult(
            allEnabledPeakPssMb = saAllEnabledRow.pssPeak.pssMb(),
            allEnabledMeanCerPct = saAllEnabledRow.perLangCerPct.values.filter { !it.isNaN() }.average(),
            scopedPeakPssMb = saScopedRow.pssPeak.pssMb(),
            scopedMeanCerPct = saScopedRow.perLangCerPct.values.filter { !it.isNaN() }.average(),
            scopedPeakByScriptMb = scopedPeakByScriptMb,
            installedCount = installed.size,
        )

        // 3. Official ML Kit (Latin) on the exact same European pages (50 ms sampler)
        onProgress("Running official ML Kit (Latin) on ${euroAll.size} European pages...")
        val mlKitRow = runMlKitBench(context, euroAll, onProgress)

        // 4. Optional LODE (if user imported models.zip via SAF) on the exact same European pages (50 ms sampler)
        val lodeRow = if (LodeBenchEngine(context).isInstalled()) {
            onProgress("Running imported LODE on ${euroAll.size} European pages...")
            runLodeBench(context, euroAll, onProgress)
        } else {
            null
        }

        // 5. Primary Latin benchmark matrix (no light on/off for Latin; includes REC_BATCH configs)
        val latinConfigs = mutableListOf(
            BenchConfig("4t/4p shared=on batch=8", 4, 4, lightMode = false, shared = true, recBatch = 8, enabledScripts = "NONE"),
            BenchConfig("2t/2p shared=on batch=8", 2, 2, lightMode = false, shared = true, recBatch = 8, enabledScripts = "NONE"),
            BenchConfig("1t/1p shared=on batch=8", 1, 1, lightMode = false, shared = true, recBatch = 8, enabledScripts = "NONE"),
            BenchConfig("4t/4p shared=off batch=8 (base)", 4, 4, lightMode = false, shared = false, recBatch = 8, enabledScripts = "NONE"),
        )
        for (b in EXPOSED_REC_BATCHES) {
            latinConfigs.add(
                BenchConfig("2t/2p shared=on batch=$b", 2, 2, lightMode = false, shared = true, recBatch = b, enabledScripts = "NONE")
            )
        }

        val latinResults = ArrayList<ConfigResult>(latinConfigs.size)
        for ((idx, cfg) in latinConfigs.withIndex()) {
            onProgress("ScreenAI Latin ${idx + 1}/${latinConfigs.size}: ${cfg.label}...")
            latinResults.add(runSingleConfig(context, modelDir, cfg, euroLatn, onProgress))
        }

        // 6. Optional Japanese light=off vs light=on (only if Jpan pack is downloaded)
        val jaResults = ArrayList<ConfigResult>()
        if ("Jpan" in installed && jaPages.isNotEmpty()) {
            val jaCfgs = listOf(
                BenchConfig("Jpan 2t/2p light=off shared=on", 2, 2, lightMode = false, shared = true, recBatch = 4, enabledScripts = "Jpan"),
                BenchConfig("Jpan 2t/2p light=on  shared=on", 2, 2, lightMode = true, shared = true, recBatch = 4, enabledScripts = "Jpan"),
            )
            for (cfg in jaCfgs) {
                onProgress("ScreenAI Optional Jpan: ${cfg.label}...")
                jaResults.add(runSingleConfig(context, modelDir, cfg, jaPages, onProgress))
            }
        }

        // 7. Process isolation (:ocr remote service)
        onProgress("Running :ocr isolated process test...")
        val isoPage = euroLatn.firstOrNull() ?: allPages.first()
        val isolation = runIsolationTest(context, modelDir, isoPage)

        return formatFullReport(
            device = device,
            libVer = libVer,
            manifest = modelManifest,
            installed = installed,
            appStartMem = appStartMem,
            correctnessTotal = correctnessPages.size,
            macMatches = macMatches,
            linuxMatches = linuxMatches,
            hasMacHashes = correctnessPages.any { it.macArm64Sha256.isNotEmpty() },
            latinResults = latinResults,
            jaResults = jaResults,
            allowlistCompare = allowlistCompare,
            saScopedRow = saScopedRow,
            saAllEnabledRow = saAllEnabledRow,
            mlKitRow = mlKitRow,
            lodeRow = lodeRow,
            isolation = isolation,
        )
    }

    private suspend fun runCorrectnessPass(
        context: Context,
        modelDir: String,
        installed: Set<String>,
        correctnessPages: List<BenchPage>,
    ): Pair<Int, Int> {
        ScreenAiNative.nativeUninit()
        ScreenAiNative.nativeMalloptPurge()
        System.gc()
        delay(80)

        ScreenAiNative.configureEnv(
            numThreads = 2,
            poolSize = 2,
            sharedModel = true,
            sharedWeightsCache = true,
            recBatch = 8,
            enabledScripts = null,
        )
        if (!ScreenAiNative.nativeInit(modelDir)) {
            throw IllegalStateException("InitOCRUsingCallback failed in correctness pass")
        }
        ScreenAiNative.nativeSetLightMode(false)

        var macMatches = 0
        var linuxMatches = 0
        try {
            for (page in correctnessPages) {
                val bmp = decodeAssetBitmap(context, "bench_pages/${page.file}")
                val rgba = ScreenAiNative.bitmapToRgbaBytes(bmp)
                val w = bmp.width
                val h = bmp.height
                bmp.recycle()

                val pb = ScreenAiNative.nativePerformOcr(rgba, w, h)
                    ?: throw IllegalStateException("PerformOCR null on ${page.file}")
                val sha = ScreenAiNative.sha256Hex(pb)
                val hasPack = page.script == "Latn" || page.script in installed
                val expectedMac = if (hasPack) page.macArm64Sha256 else page.macArm64BaseSha256
                val expectedLinux = if (hasPack) page.linuxArm64Sha256 else page.linuxArm64BaseSha256
                if (expectedMac.isNotEmpty() && sha == expectedMac) macMatches++
                if (expectedLinux.isNotEmpty() && sha == expectedLinux) linuxMatches++
            }
        } finally {
            ScreenAiNative.nativeUninit()
            ScreenAiNative.nativeMalloptPurge()
            System.gc()
            delay(150)
        }
        return macMatches to linuxMatches
    }

    /**
     * Production ScreenAI row on European pages only: enables only the page's script
     * (`Latn -> NONE`, `Cyrl -> Cyrl`, `Grek -> Grek`), 2t/2p shared, with continuous 50 ms PSS sampler.
     * Also returns per-script-group peak PSS (Latn, Cyrl, Grek).
     */
    private suspend fun runScreenAiEuroScoped(
        context: Context,
        modelDir: String,
        euroAll: List<BenchPage>,
        onProgress: (String) -> Unit,
    ): Pair<EngineCompareRow, Map<String, Double>> {
        ScreenAiNative.nativeUninit()
        ScreenAiNative.nativeMalloptPurge()
        System.gc()
        delay(150)

        val pssStart = MemoryMetrics.sampleSelf()
        val byScript = linkedMapOf(
            "Latn" to euroAll.filter { it.script == "Latn" },
            "Cyrl" to euroAll.filter { it.script == "Cyrl" },
            "Grek" to euroAll.filter { it.script == "Grek" },
        )

        var firstInitMs = 0.0
        var pssAfterInit = pssStart
        var pssAfterFirst = pssStart
        var overallPeak = pssStart
        val peakByScriptMb = LinkedHashMap<String, Double>()
        val times = ArrayList<Double>(euroAll.size)
        val perLang = LinkedHashMap<String, MutableList<Double>>()
        var globalIdx = 0

        for ((script, pages) in byScript) {
            if (pages.isEmpty()) continue
            val allow = if (script == "Latn") "NONE" else script
            ScreenAiNative.configureEnv(
                numThreads = 2,
                poolSize = 2,
                sharedModel = true,
                sharedWeightsCache = true,
                recBatch = 8,
                enabledScripts = allow,
            )

            val tInit0 = System.nanoTime()
            if (!ScreenAiNative.nativeInit(modelDir)) {
                throw IllegalStateException("InitOCRUsingCallback failed for scoped script=$script")
            }
            val initMs = (System.nanoTime() - tInit0) / 1e6
            ScreenAiNative.nativeSetLightMode(false)

            val afterInit = MemoryMetrics.sampleSelf()
            if (globalIdx == 0) {
                firstInitMs = initMs
                pssAfterInit = afterInit
            }
            var scriptPeak = afterInit
            if (afterInit.totalPssKb > overallPeak.totalPssKb) overallPeak = afterInit

            val sampler = CoroutineScope(Dispatchers.Default).launch {
                while (isActive) {
                    val s = MemoryMetrics.sampleSelf()
                    if (s.totalPssKb > scriptPeak.totalPssKb) scriptPeak = s
                    if (s.totalPssKb > overallPeak.totalPssKb) overallPeak = s
                    delay(50)
                }
            }

            try {
                for (page in pages) {
                    val bmp = decodeAssetBitmap(context, "bench_pages/${page.file}")
                    val rgba = ScreenAiNative.bitmapToRgbaBytes(bmp)
                    val w = bmp.width
                    val h = bmp.height
                    bmp.recycle()

                    val t0 = System.nanoTime()
                    val pb = ScreenAiNative.nativePerformOcr(rgba, w, h)
                        ?: throw IllegalStateException("PerformOCR null on ${page.file}")
                    val ms = (System.nanoTime() - t0) / 1e6
                    times.add(ms)

                    val s = MemoryMetrics.sampleSelf()
                    if (globalIdx == 0) pssAfterFirst = s
                    if (s.totalPssKb > scriptPeak.totalPssKb) scriptPeak = s
                    if (s.totalPssKb > overallPeak.totalPssKb) overallPeak = s

                    if (page.groundTruth.isNotEmpty()) {
                        val hyp = ScreenAiNative.decodeVisualAnnotationLines(pb).joinToString("")
                        perLang.getOrPut(page.lang) { ArrayList() }.add(CerUtils.cer(page.groundTruth, hyp) * 100.0)
                    }
                    globalIdx++
                    onProgress("ScreenAI scoped ($script): $globalIdx/${euroAll.size} (${"%.0f".format(Locale.US, ms)} ms)")
                }
            } finally {
                sampler.cancel()
            }

            peakByScriptMb[script] = scriptPeak.pssMb()
            ScreenAiNative.nativeUninit()
            ScreenAiNative.nativeMalloptPurge()
            System.gc()
            delay(150)
        }

        val pssAfterUnload = MemoryMetrics.sampleSelf()
        val row = EngineCompareRow(
            engineName = "ScreenAI (2t/2p shared, scoped)",
            initMs = firstInitMs,
            firstPageMs = times.firstOrNull() ?: 0.0,
            medianPageMs = medianOf(times),
            pssStart = pssStart,
            pssAfterInit = pssAfterInit,
            pssAfterFirst = pssAfterFirst,
            pssPeak = overallPeak,
            pssAfterUnload = pssAfterUnload,
            perLangCerPct = perLang.mapValues { it.value.average() },
        )
        return row to peakByScriptMb
    }

    /**
     * Reference ScreenAI row on European pages only with all downloaded scripts enabled (`enabledScripts = null`),
     * 2t/2p shared, continuous 50 ms PSS sampler.
     */
    private suspend fun runScreenAiEuroAllEnabled(
        context: Context,
        modelDir: String,
        euroAll: List<BenchPage>,
        onProgress: (String) -> Unit,
    ): EngineCompareRow {
        ScreenAiNative.nativeUninit()
        ScreenAiNative.nativeMalloptPurge()
        System.gc()
        delay(150)

        val pssStart = MemoryMetrics.sampleSelf()
        ScreenAiNative.configureEnv(
            numThreads = 2,
            poolSize = 2,
            sharedModel = true,
            sharedWeightsCache = true,
            recBatch = 8,
            enabledScripts = null,
        )
        val tInit0 = System.nanoTime()
        if (!ScreenAiNative.nativeInit(modelDir)) {
            throw IllegalStateException("InitOCRUsingCallback failed for all-enabled pass")
        }
        val initMs = (System.nanoTime() - tInit0) / 1e6
        ScreenAiNative.nativeSetLightMode(false)
        val pssAfterInit = MemoryMetrics.sampleSelf()

        var peak = pssAfterInit
        var pssFirst = pssAfterInit
        val sampler = CoroutineScope(Dispatchers.Default).launch {
            while (isActive) {
                val s = MemoryMetrics.sampleSelf()
                if (s.totalPssKb > peak.totalPssKb) peak = s
                delay(50)
            }
        }

        val times = ArrayList<Double>(euroAll.size)
        val perLang = LinkedHashMap<String, MutableList<Double>>()
        try {
            for ((i, page) in euroAll.withIndex()) {
                val bmp = decodeAssetBitmap(context, "bench_pages/${page.file}")
                val rgba = ScreenAiNative.bitmapToRgbaBytes(bmp)
                val w = bmp.width
                val h = bmp.height
                bmp.recycle()

                val t0 = System.nanoTime()
                val pb = ScreenAiNative.nativePerformOcr(rgba, w, h)
                    ?: throw IllegalStateException("PerformOCR null on ${page.file}")
                val ms = (System.nanoTime() - t0) / 1e6
                times.add(ms)

                val s = MemoryMetrics.sampleSelf()
                if (i == 0) pssFirst = s
                if (s.totalPssKb > peak.totalPssKb) peak = s

                if (page.groundTruth.isNotEmpty()) {
                    val hyp = ScreenAiNative.decodeVisualAnnotationLines(pb).joinToString("")
                    perLang.getOrPut(page.lang) { ArrayList() }.add(CerUtils.cer(page.groundTruth, hyp) * 100.0)
                }
                onProgress("ScreenAI all-enabled: ${i + 1}/${euroAll.size} (${"%.0f".format(Locale.US, ms)} ms)")
            }
        } finally {
            sampler.cancel()
        }

        ScreenAiNative.nativeUninit()
        ScreenAiNative.nativeMalloptPurge()
        System.gc()
        delay(150)
        val pssAfterUnload = MemoryMetrics.sampleSelf()

        return EngineCompareRow(
            engineName = "ScreenAI all scripts enabled",
            initMs = initMs,
            firstPageMs = times.firstOrNull() ?: 0.0,
            medianPageMs = medianOf(times),
            pssStart = pssStart,
            pssAfterInit = pssAfterInit,
            pssAfterFirst = pssFirst,
            pssPeak = peak,
            pssAfterUnload = pssAfterUnload,
            perLangCerPct = perLang.mapValues { it.value.average() },
        )
    }

    private suspend fun runSingleConfig(
        context: Context,
        modelDir: String,
        cfg: BenchConfig,
        pages: List<BenchPage>,
        onProgress: (String) -> Unit,
    ): ConfigResult {
        ScreenAiNative.nativeUninit()
        ScreenAiNative.nativeMalloptPurge()
        System.gc()
        delay(100)

        val pssStart = MemoryMetrics.sampleSelf()
        ScreenAiNative.configureEnv(
            numThreads = cfg.threads,
            poolSize = cfg.pool,
            sharedModel = cfg.shared,
            sharedWeightsCache = cfg.shared,
            recBatch = cfg.recBatch,
            enabledScripts = cfg.enabledScripts,
        )

        val tInit0 = System.nanoTime()
        if (!ScreenAiNative.nativeInit(modelDir)) {
            throw IllegalStateException("InitOCRUsingCallback failed for ${cfg.label}")
        }
        val coldInitMs = (System.nanoTime() - tInit0) / 1e6
        ScreenAiNative.nativeSetLightMode(cfg.lightMode)
        val pssAfterInit = MemoryMetrics.sampleSelf()

        var peakMem = pssAfterInit
        val samplerJob: Job = CoroutineScope(Dispatchers.Default).launch {
            while (isActive) {
                val s = MemoryMetrics.sampleSelf()
                if (s.totalPssKb > peakMem.totalPssKb) peakMem = s
                delay(50)
            }
        }

        val pageTimes = ArrayList<Double>(pages.size)
        var pssAfterFirst = pssAfterInit
        val perLang = LinkedHashMap<String, MutableList<Double>>()

        try {
            for ((i, page) in pages.withIndex()) {
                val bmp = decodeAssetBitmap(context, "bench_pages/${page.file}")
                val rgba = ScreenAiNative.bitmapToRgbaBytes(bmp)
                val w = bmp.width
                val h = bmp.height
                bmp.recycle()

                val t0 = System.nanoTime()
                val pb = ScreenAiNative.nativePerformOcr(rgba, w, h)
                    ?: throw IllegalStateException("PerformOCR returned null on ${page.file}")
                val elapsedMs = (System.nanoTime() - t0) / 1e6
                pageTimes.add(elapsedMs)

                val s = MemoryMetrics.sampleSelf()
                if (i == 0) pssAfterFirst = s
                if (s.totalPssKb > peakMem.totalPssKb) peakMem = s

                if (page.groundTruth.isNotEmpty()) {
                    val hyp = ScreenAiNative.decodeVisualAnnotationLines(pb).joinToString("")
                    perLang.getOrPut(page.lang) { ArrayList() }.add(CerUtils.cer(page.groundTruth, hyp) * 100.0)
                }
                if ((i + 1) % 3 == 0 || i == pages.lastIndex) {
                    onProgress("${cfg.label}: ${i + 1}/${pages.size} (${"%.0f".format(Locale.US, elapsedMs)} ms)")
                }
            }
        } finally {
            samplerJob.cancel()
        }

        ScreenAiNative.nativeUninit()
        val purgeRc = ScreenAiNative.nativeMalloptPurge()
        System.gc()
        delay(150)
        val pssAfterPurge = MemoryMetrics.sampleSelf()

        val tReinit0 = System.nanoTime()
        if (!ScreenAiNative.nativeInit(modelDir)) {
            throw IllegalStateException("Re-init failed for ${cfg.label}")
        }
        val reinitMs = (System.nanoTime() - tReinit0) / 1e6
        ScreenAiNative.nativeSetLightMode(cfg.lightMode)

        val firstPage = pages.first()
        val bmp = decodeAssetBitmap(context, "bench_pages/${firstPage.file}")
        val rgba = ScreenAiNative.bitmapToRgbaBytes(bmp)
        val w = bmp.width
        val h = bmp.height
        bmp.recycle()
        val tRePage0 = System.nanoTime()
        ScreenAiNative.nativePerformOcr(rgba, w, h)
            ?: throw IllegalStateException("Re-init PerformOCR failed")
        val reinitPageMs = (System.nanoTime() - tRePage0) / 1e6
        val pssAfterReinitPage = MemoryMetrics.sampleSelf()

        ScreenAiNative.nativeUninit()
        ScreenAiNative.nativeMalloptPurge()

        return ConfigResult(
            config = cfg,
            pageCount = pages.size,
            coldInitMs = coldInitMs,
            firstPageMs = pageTimes.first(),
            medianPageMs = medianOf(pageTimes),
            reinitMs = reinitMs,
            reinitPageMs = reinitPageMs,
            pssStart = pssStart,
            pssAfterInit = pssAfterInit,
            pssAfterFirst = pssAfterFirst,
            pssPeak = peakMem,
            pssAfterPurge = pssAfterPurge,
            pssAfterReinitPage = pssAfterReinitPage,
            purgeRc = purgeRc,
            perLangCerPct = perLang.mapValues { it.value.average() },
        )
    }

    private suspend fun runMlKitBench(
        context: Context,
        pages: List<BenchPage>,
        onProgress: (String) -> Unit,
    ): EngineCompareRow {
        System.gc()
        delay(150)
        val pssStart = MemoryMetrics.sampleSelf()

        val engine = MlKitBenchEngine()
        val tInit0 = System.nanoTime()
        engine.init()
        val initMs = (System.nanoTime() - tInit0) / 1e6
        val pssAfterInit = MemoryMetrics.sampleSelf()

        var peak = pssAfterInit
        var pssFirst = pssAfterInit
        val sampler = CoroutineScope(Dispatchers.Default).launch {
            while (isActive) {
                val s = MemoryMetrics.sampleSelf()
                if (s.totalPssKb > peak.totalPssKb) peak = s
                delay(50)
            }
        }

        val times = ArrayList<Double>(pages.size)
        val perLang = LinkedHashMap<String, MutableList<Double>>()
        try {
            for ((i, page) in pages.withIndex()) {
                val bmp = decodeAssetBitmap(context, "bench_pages/${page.file}")
                val t0 = System.nanoTime()
                val lines = try {
                    engine.recognize(bmp)
                } finally {
                    bmp.recycle()
                }
                val ms = (System.nanoTime() - t0) / 1e6
                times.add(ms)
                val s = MemoryMetrics.sampleSelf()
                if (i == 0) pssFirst = s
                if (s.totalPssKb > peak.totalPssKb) peak = s
                if (page.groundTruth.isNotEmpty()) {
                    perLang.getOrPut(page.lang) { ArrayList() }.add(
                        CerUtils.cer(page.groundTruth, lines.joinToString("")) * 100.0
                    )
                }
                onProgress("ML Kit (Latin): ${i + 1}/${pages.size} (${"%.0f".format(Locale.US, ms)} ms)")
            }
        } finally {
            sampler.cancel()
        }

        engine.closeAndPurge()
        System.gc()
        delay(200)
        val pssAfterUnload = MemoryMetrics.sampleSelf()

        return EngineCompareRow(
            engineName = "ML Kit (Latin)",
            initMs = initMs,
            firstPageMs = times.firstOrNull() ?: 0.0,
            medianPageMs = medianOf(times),
            pssStart = pssStart,
            pssAfterInit = pssAfterInit,
            pssAfterFirst = pssFirst,
            pssPeak = peak,
            pssAfterUnload = pssAfterUnload,
            perLangCerPct = perLang.mapValues { it.value.average() },
        )
    }

    private suspend fun runLodeBench(
        context: Context,
        pages: List<BenchPage>,
        onProgress: (String) -> Unit,
    ): EngineCompareRow? {
        val lode = LodeBenchEngine(context)
        if (!lode.isInstalled()) return null

        System.gc()
        delay(150)
        val pssStart = MemoryMetrics.sampleSelf()

        val tInit0 = System.nanoTime()
        if (!lode.init()) return null
        val initMs = (System.nanoTime() - tInit0) / 1e6
        val pssAfterInit = MemoryMetrics.sampleSelf()

        var peak = pssAfterInit
        var pssFirst = pssAfterInit
        val sampler = CoroutineScope(Dispatchers.Default).launch {
            while (isActive) {
                val s = MemoryMetrics.sampleSelf()
                if (s.totalPssKb > peak.totalPssKb) peak = s
                delay(50)
            }
        }

        val times = ArrayList<Double>(pages.size)
        val perLang = LinkedHashMap<String, MutableList<Double>>()
        try {
            for ((i, page) in pages.withIndex()) {
                val bmp = decodeAssetBitmap(context, "bench_pages/${page.file}")
                val t0 = System.nanoTime()
                val lines = try {
                    lode.recognize(bmp)
                } finally {
                    bmp.recycle()
                }
                val ms = (System.nanoTime() - t0) / 1e6
                times.add(ms)
                val s = MemoryMetrics.sampleSelf()
                if (i == 0) pssFirst = s
                if (s.totalPssKb > peak.totalPssKb) peak = s
                if (page.groundTruth.isNotEmpty()) {
                    perLang.getOrPut(page.lang) { ArrayList() }.add(
                        CerUtils.cer(page.groundTruth, lines.joinToString("")) * 100.0
                    )
                }
                onProgress("LODE: ${i + 1}/${pages.size} (${"%.0f".format(Locale.US, ms)} ms)")
            }
        } finally {
            sampler.cancel()
        }

        lode.destroyAndPurge()
        System.gc()
        delay(200)
        val pssAfterUnload = MemoryMetrics.sampleSelf()

        return EngineCompareRow(
            engineName = "LODE (imported)",
            initMs = initMs,
            firstPageMs = times.firstOrNull() ?: 0.0,
            medianPageMs = medianOf(times),
            pssStart = pssStart,
            pssAfterInit = pssAfterInit,
            pssAfterFirst = pssFirst,
            pssPeak = peak,
            pssAfterUnload = pssAfterUnload,
            perLangCerPct = perLang.mapValues { it.value.average() },
        )
    }

    private suspend fun runIsolationTest(
        context: Context,
        modelDir: String,
        page: BenchPage,
    ): IsolationResult {
        ScreenAiNative.nativeUninit()
        ScreenAiNative.nativeMalloptPurge()
        System.gc()
        delay(200)

        val mainBefore = MemoryMetrics.sampleSelf()
        val connected = CompletableDeferred<Messenger>()
        val replyDeferred = CompletableDeferred<Bundle>()

        val conn = object : ServiceConnection {
            override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
                if (!connected.isCompleted) connected.complete(Messenger(service))
            }
            override fun onServiceDisconnected(name: ComponentName?) {}
        }

        val intent = Intent(context, OcrRemoteService::class.java)
        if (!context.bindService(intent, conn, Context.BIND_AUTO_CREATE)) {
            return IsolationResult(mainBefore, mainBefore, mainBefore, 0, 0L, 0.0, 0.0, false, "bindService failed")
        }

        return try {
            val remote = withTimeout(15_000) { connected.await() }
            val replyMessenger = Messenger(object : Handler(Looper.getMainLooper()) {
                override fun handleMessage(msg: Message) {
                    if (msg.what == OcrRemoteService.MSG_RESULT && !replyDeferred.isCompleted) {
                        replyDeferred.complete(Bundle(msg.data))
                    }
                }
            })
            val req = Message.obtain(null, OcrRemoteService.MSG_RUN_SAMPLE).apply {
                replyTo = replyMessenger
                data = Bundle().apply {
                    putString(OcrRemoteService.KEY_MODEL_DIR, modelDir)
                    putString(OcrRemoteService.KEY_ASSET_PAGE, "bench_pages/${page.file}")
                }
            }
            remote.send(req)

            val res = withTimeout(60_000) { replyDeferred.await() }
            val mainDuring = MemoryMetrics.sampleSelf()

            try { remote.send(Message.obtain(null, OcrRemoteService.MSG_KILL_SELF)) } catch (_: Throwable) {}
            try { context.unbindService(conn) } catch (_: Throwable) {}
            context.stopService(intent)
            delay(400)
            System.gc()
            delay(150)
            val mainAfter = MemoryMetrics.sampleSelf()

            val ok = res.getBoolean(OcrRemoteService.KEY_OK, false)
            val err = if (ok) null else res.getString(OcrRemoteService.KEY_ERROR)
            val sha = res.getString(OcrRemoteService.KEY_SHA256).orEmpty()
            IsolationResult(
                mainBefore = mainBefore,
                mainDuring = mainDuring,
                mainAfter = mainAfter,
                childPssKb = res.getInt(OcrRemoteService.KEY_CHILD_PSS_KB, 0),
                childNativeHeapKb = res.getLong(OcrRemoteService.KEY_CHILD_NATIVE_HEAP_KB, 0L),
                childInitMs = res.getDouble(OcrRemoteService.KEY_INIT_MS, 0.0),
                childOcrMs = res.getDouble(OcrRemoteService.KEY_OCR_MS, 0.0),
                childMatchedLinux = sha.isNotEmpty() && (sha == page.linuxArm64Sha256 || sha == page.linuxArm64BaseSha256),
                error = err,
            )
        } catch (t: Throwable) {
            try { context.unbindService(conn) } catch (_: Throwable) {}
            context.stopService(intent)
            IsolationResult(mainBefore, MemoryMetrics.sampleSelf(), MemoryMetrics.sampleSelf(), 0, 0L, 0.0, 0.0, false, t.message ?: t.toString())
        }
    }

    private fun medianOf(values: List<Double>): Double {
        if (values.isEmpty()) return 0.0
        val s = values.sorted()
        return if (s.size % 2 == 1) s[s.size / 2] else (s[s.size / 2 - 1] + s[s.size / 2]) / 2.0
    }

    private fun formatFullReport(
        device: DeviceSummary,
        libVer: String,
        manifest: ModelManifest,
        installed: Set<String>,
        appStartMem: MemSample,
        correctnessTotal: Int,
        macMatches: Int,
        linuxMatches: Int,
        hasMacHashes: Boolean,
        latinResults: List<ConfigResult>,
        jaResults: List<ConfigResult>,
        allowlistCompare: AllowlistCompareResult,
        saScopedRow: EngineCompareRow,
        saAllEnabledRow: EngineCompareRow,
        mlKitRow: EngineCompareRow,
        lodeRow: EngineCompareRow?,
        isolation: IsolationResult,
    ): String = buildString {
        appendLine("## ScreenAI × ML Kit × LODE Android Bench Report (Stage 5F)")
        appendLine("- **Device:** ${device.formatLine()}")
        appendLine("- **ScreenAI lib:** `$libVer` (`arm64-v8a`), CIPD `${manifest.cipdPackage}` @ `${manifest.cipdVersion}` (`${manifest.cipdInstance}`)")
        appendLine("- **Installed packs:** `base` (${"%.2f".format(Locale.US, manifest.base.totalBytes / 1048576.0)} MiB) + ${installed.sorted().joinToString(",").ifEmpty { "none" }} (all-scripts total: ${"%.2f".format(Locale.US, manifest.allUniqueTotalBytes / 1048576.0)} MiB)")
        appendLine("- **App start memory:** ${appStartMem.formatShort()}")
        if (hasMacHashes) {
            appendLine("- **Correctness (separate pass, $correctnessTotal pages):** `$linuxMatches/$correctnessTotal` byte-identical to `linux-arm64`, `$macMatches/$correctnessTotal` to `mac-arm64`")
        } else {
            appendLine("- **Correctness (separate pass, $correctnessTotal pages):** `$linuxMatches/$correctnessTotal` byte-identical to `linux-arm64`")
        }
        appendLine()

        val langs = listOf("pt", "es", "fr", "de", "it", "pl", "ru", "uk", "el")
        val engines = listOfNotNull(saScopedRow, saAllEnabledRow, mlKitRow, lodeRow)
        appendLine("### Engine Comparison (9 European Pages: PT/ES/FR/DE/IT/PL + RU/UK + EL, 50 ms PSS sampler)")
        appendLine("| Engine | Init ms | 1st ms | Median ms | Start PSS | Init PSS | 1st PSS | Peak PSS (NatHeap) | After Unload+Purge |")
        appendLine("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for (e in engines) {
            appendLine(
                String.format(
                    Locale.US,
                    "| %s | %.0f | %.0f | %.0f | %.1f MB | %.1f MB | %.1f MB | %.1f MB (%.1f) | %.1f MB |",
                    e.engineName, e.initMs, e.firstPageMs, e.medianPageMs,
                    e.pssStart.pssMb(), e.pssAfterInit.pssMb(), e.pssAfterFirst.pssMb(),
                    e.pssPeak.pssMb(), e.pssPeak.nativeHeapMb(), e.pssAfterUnload.pssMb(),
                )
            )
        }
        appendLine()
        appendLine("### CER (%) per Language (lower is better)")
        appendLine("| Engine | " + langs.joinToString(" | ") { it.uppercase(Locale.US) } + " |")
        appendLine("| --- | " + langs.joinToString(" | ") { "---:" } + " |")
        for (e in engines) {
            val cells = langs.map { l ->
                val v = e.perLangCerPct[l]
                if (v == null || v.isNaN()) "-" else String.format(Locale.US, "%.2f%%", v)
            }
            appendLine("| ${e.engineName} | " + cells.joinToString(" | ") + " |")
        }
        appendLine()

        appendLine("### Download != Load (`SCREENAI_ENABLED_SCRIPTS`, ${allowlistCompare.installedCount} secondary packs on disk, 50 ms sampler)")
        appendLine(
            String.format(
                Locale.US,
                "- **All downloaded enabled:** Peak PSS **%.1f MB**, mean CER **%.2f%%**",
                allowlistCompare.allEnabledPeakPssMb, allowlistCompare.allEnabledMeanCerPct,
            )
        )
        val perGroup = listOf("Latn", "Cyrl", "Grek")
            .mapNotNull { g -> allowlistCompare.scopedPeakByScriptMb[g]?.let { "$g ${"%.1f".format(Locale.US, it)} MB" } }
            .joinToString(", ")
        appendLine(
            String.format(
                Locale.US,
                "- **Scoped per page script:** Peak PSS **%.1f MB** (%s), mean CER **%.2f%%**",
                allowlistCompare.scopedPeakPssMb, perGroup, allowlistCompare.scopedMeanCerPct,
            )
        )
        appendLine()

        appendLine("### ScreenAI Latin Matrix (6 EU Latin pages, PSS MB / NatHeap MB)")
        appendLine("| Config | Init ms | 1st ms | Median ms | Start | Init | 1st | Peak (NatHeap) | After Uninit+Purge (rc) | Re-init+1p (ms) |")
        appendLine("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for (r in latinResults) {
            appendLine(
                String.format(
                    Locale.US,
                    "| %s | %.0f | %.0f | %.0f | %.1f | %.1f | %.1f | %.1f (%.1f) | %.1f (rc=%d) | %.1f (%.0f+%.0f) |",
                    r.config.label, r.coldInitMs, r.firstPageMs, r.medianPageMs,
                    r.pssStart.pssMb(), r.pssAfterInit.pssMb(), r.pssAfterFirst.pssMb(),
                    r.pssPeak.pssMb(), r.pssPeak.nativeHeapMb(),
                    r.pssAfterPurge.pssMb(), r.purgeRc,
                    r.pssAfterReinitPage.pssMb(), r.reinitMs, r.reinitPageMs,
                )
            )
        }

        if (jaResults.isNotEmpty()) {
            appendLine()
            appendLine("### Optional Japanese Matrix (light=off vs light=on)")
            appendLine("> Known issue (unfixed in spike): Japanese `light=on` yields ~100% CER with ~33 MB natHeap (recognizer does not run); `light=off` yields ~38% CER on the generated Japanese pages.")
            appendLine("| Config | Init ms | Median ms | Peak PSS (NatHeap) | After Uninit+Purge | JA CER |")
            appendLine("| --- | ---: | ---: | ---: | ---: | ---: |")
            for (r in jaResults) {
                appendLine(
                    String.format(
                        Locale.US,
                        "| %s | %.0f | %.0f | %.1f MB (%.1f) | %.1f MB | %.2f%% |",
                        r.config.label, r.coldInitMs, r.medianPageMs,
                        r.pssPeak.pssMb(), r.pssPeak.nativeHeapMb(),
                        r.pssAfterPurge.pssMb(), r.perLangCerPct["ja"] ?: Double.NaN,
                    )
                )
            }
        }

        appendLine()
        appendLine("### Process Isolation (`android:process=\":ocr\"`)")
        if (isolation.error != null) {
            appendLine("- **Error:** `${isolation.error}`")
        } else {
            appendLine(
                String.format(
                    Locale.US,
                    "- Main process PSS: before **%.1f MB** -> during **%.1f MB** -> after kill **%.1f MB**",
                    isolation.mainBefore.pssMb(), isolation.mainDuring.pssMb(), isolation.mainAfter.pssMb(),
                )
            )
            appendLine(
                String.format(
                    Locale.US,
                    "- Child `:ocr`: PSS **%.1f MB** (natHeap %.1f MB), init %.0f ms, 1 page %.0f ms, linux-arm64 match=%s",
                    isolation.childPssKb / 1024.0, isolation.childNativeHeapKb / 1024.0,
                    isolation.childInitMs, isolation.childOcrMs, isolation.childMatchedLinux,
                )
            )
        }
    }
}
