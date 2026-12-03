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
    val script: String,
    val width: Int,
    val height: Int,
    val groundTruth: String,
    val macArm64Sha256: String,
    val linuxArm64Sha256: String,
)

data class BenchConfig(
    val label: String,
    val threads: Int,
    val pool: Int,
    val lightMode: Boolean,
    val shared: Boolean,
    val fullPageSet: Boolean = false,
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
    val macMatches: Int?,
    val linuxMatches: Int?,
    val jaCerPct: Double?,
    val latnCerPct: Double?,
)

data class IsolationResult(
    val mainBefore: MemSample,
    val mainDuring: MemSample,
    val mainAfter: MemSample,
    val childPssKb: Int,
    val childNativeHeapKb: Long,
    val childInitMs: Double,
    val childOcrMs: Double,
    val childMatchedMac: Boolean,
    val error: String?,
)

data class LodeBenchResult(
    val pageCount: Int,
    val coldInitMs: Double,
    val firstPageMs: Double,
    val medianPageMs: Double,
    val pssBefore: MemSample,
    val pssAfterInit: MemSample,
    val pssAfterFirst: MemSample,
    val pssPeak: MemSample,
    val pssAfterDestroyPurge: MemSample,
    val jaCerPct: Double,
    val latnCerPct: Double,
    val screenAiJaCerPct: Double?,
    val screenAiLatnCerPct: Double?,
    val error: String?,
)

object BenchRunner {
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
                    script = o.optString("script", ""),
                    width = o.optInt("width", 0),
                    height = o.optInt("height", 0),
                    groundTruth = o.optString("ground_truth", ""),
                    macArm64Sha256 = o.optString("mac_arm64_sha256", ""),
                    linuxArm64Sha256 = o.optString("linux_arm64_sha256", ""),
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

    suspend fun runAllScreenAi(
        context: Context,
        onProgress: (String) -> Unit,
    ): String {
        val device = MemoryMetrics.deviceSummary(context)
        val modelManifest = CipdRangeDownloader.loadManifest(context)
        val modelDir = CipdRangeDownloader.modelsDir(context).absolutePath
        val allPages = loadPages(context)
        val benchPages = allPages.filter { it.category == "ja" || it.category == "latn" }
            .ifEmpty { allPages }

        if (!ScreenAiNative.ensureLoaded(context)) {
            throw IllegalStateException("Failed to load libchromescreenai.so")
        }
        val libVer = ScreenAiNative.nativeGetVersion()
        val appStartMem = MemoryMetrics.sampleSelf()

        val configs = listOf(
            BenchConfig("4t/4p light=off shared=on", 4, 4, lightMode = false, shared = true, fullPageSet = true),
            BenchConfig("4t/4p light=on  shared=on", 4, 4, lightMode = true, shared = true),
            BenchConfig("2t/2p light=off shared=on", 2, 2, lightMode = false, shared = true),
            BenchConfig("2t/2p light=on  shared=on", 2, 2, lightMode = true, shared = true),
            BenchConfig("1t/1p light=off shared=on", 1, 1, lightMode = false, shared = true),
            BenchConfig("1t/1p light=on  shared=on", 1, 1, lightMode = true, shared = true),
            BenchConfig("4t/4p light=off shared=off (baseline)", 4, 4, lightMode = false, shared = false),
        )

        val results = ArrayList<ConfigResult>(configs.size)
        for ((idx, cfg) in configs.withIndex()) {
            val pagesToRun = if (cfg.fullPageSet) allPages else benchPages
            onProgress("Running config ${idx + 1}/${configs.size}: ${cfg.label} (${pagesToRun.size} pages)...")
            results.add(runSingleConfig(context, modelDir, cfg, pagesToRun, onProgress))
        }

        onProgress("Running :ocr isolated process test...")
        val isoPage = benchPages.firstOrNull { it.file.startsWith("ja_vertical_dense_1600") }
            ?: benchPages.first()
        val isolation = runIsolationTest(context, modelDir, isoPage)

        return formatScreenAiReport(device, libVer, modelManifest, appStartMem, allPages.size, results, isolation)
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
        var macMatches = 0
        var linuxMatches = 0
        val jaCers = ArrayList<Double>()
        val latnCers = ArrayList<Double>()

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

                if (cfg.fullPageSet) {
                    val sha = ScreenAiNative.sha256Hex(pb)
                    if (sha == page.macArm64Sha256) macMatches++
                    if (sha == page.linuxArm64Sha256) linuxMatches++
                    if (page.groundTruth.isNotEmpty()) {
                        val hyp = ScreenAiNative.decodeVisualAnnotationLines(pb).joinToString("")
                        val c = CerUtils.cer(page.groundTruth, hyp)
                        if (page.category == "ja") jaCers.add(c)
                        else if (page.category == "latn") latnCers.add(c)
                    }
                }
                if ((i + 1) % 5 == 0 || i == pages.lastIndex) {
                    onProgress("${cfg.label}: page ${i + 1}/${pages.size} (${"%.0f".format(Locale.US, elapsedMs)} ms)")
                }
            }
        } finally {
            samplerJob.cancel()
        }

        // Uninitialize + M_PURGE
        ScreenAiNative.nativeUninit()
        val purgeRc = ScreenAiNative.nativeMalloptPurge()
        System.gc()
        delay(150)
        val pssAfterPurge = MemoryMetrics.sampleSelf()

        // Re-init + 1 page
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

        // Clean up before next config
        ScreenAiNative.nativeUninit()
        ScreenAiNative.nativeMalloptPurge()

        val sorted = pageTimes.sorted()
        val median = if (sorted.size % 2 == 1) {
            sorted[sorted.size / 2]
        } else {
            (sorted[sorted.size / 2 - 1] + sorted[sorted.size / 2]) / 2.0
        }

        return ConfigResult(
            config = cfg,
            pageCount = pages.size,
            coldInitMs = coldInitMs,
            firstPageMs = pageTimes.first(),
            medianPageMs = median,
            reinitMs = reinitMs,
            reinitPageMs = reinitPageMs,
            pssStart = pssStart,
            pssAfterInit = pssAfterInit,
            pssAfterFirst = pssAfterFirst,
            pssPeak = peakMem,
            pssAfterPurge = pssAfterPurge,
            pssAfterReinitPage = pssAfterReinitPage,
            purgeRc = purgeRc,
            macMatches = if (cfg.fullPageSet) macMatches else null,
            linuxMatches = if (cfg.fullPageSet) linuxMatches else null,
            jaCerPct = if (jaCers.isNotEmpty()) jaCers.average() * 100.0 else null,
            latnCerPct = if (latnCers.isNotEmpty()) latnCers.average() * 100.0 else null,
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
        val bound = context.bindService(intent, conn, Context.BIND_AUTO_CREATE)
        if (!bound) {
            return IsolationResult(
                mainBefore, mainBefore, mainBefore, 0, 0L, 0.0, 0.0, false,
                "bindService failed",
            )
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

            // Ask child to kill itself, then unbind & stopService.
            try {
                remote.send(Message.obtain(null, OcrRemoteService.MSG_KILL_SELF))
            } catch (_: Throwable) {
            }
            try {
                context.unbindService(conn)
            } catch (_: Throwable) {
            }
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
                childMatchedMac = sha.isNotEmpty() && sha == page.macArm64Sha256,
                error = err,
            )
        } catch (t: Throwable) {
            try {
                context.unbindService(conn)
            } catch (_: Throwable) {
            }
            context.stopService(intent)
            IsolationResult(
                mainBefore, MemoryMetrics.sampleSelf(), MemoryMetrics.sampleSelf(),
                0, 0L, 0.0, 0.0, false, t.message ?: t.toString(),
            )
        }
    }

    suspend fun runLodeComparison(
        context: Context,
        onProgress: (String) -> Unit,
    ): String {
        val device = MemoryMetrics.deviceSummary(context)
        val allPages = loadPages(context)
        val benchPages = allPages.filter { it.category == "ja" || it.category == "latn" }
            .ifEmpty { allPages }

        // Optional ScreenAI baseline CER on the same pages if models are downloaded.
        var saJaCer: Double? = null
        var saLatnCer: Double? = null
        var saInitMs: Double? = null
        var saMedianMs: Double? = null
        var saPeakPssMb: Double? = null
        if (CipdRangeDownloader.areModelsPresent(context) && ScreenAiNative.ensureLoaded(context)) {
            onProgress("Running ScreenAI (2t/2p shared) baseline on ${benchPages.size} pages...")
            val res = runSingleConfig(
                context,
                CipdRangeDownloader.modelsDir(context).absolutePath,
                BenchConfig("2t/2p light=off shared=on", 2, 2, lightMode = false, shared = true, fullPageSet = true),
                benchPages,
                onProgress,
            )
            saJaCer = res.jaCerPct
            saLatnCer = res.latnCerPct
            saInitMs = res.coldInitMs
            saMedianMs = res.medianPageMs
            saPeakPssMb = res.pssPeak.pssMb()
        }

        val lode = LodeBenchEngine(context)
        if (!lode.isInstalled()) {
            throw IllegalStateException("LODE models not imported yet. Select models.zip first.")
        }

        System.gc()
        delay(150)
        val pssBefore = MemoryMetrics.sampleSelf()

        onProgress("Initializing LODE engine...")
        val tInit0 = System.nanoTime()
        val ok = lode.init()
        val coldInitMs = (System.nanoTime() - tInit0) / 1e6
        if (!ok) {
            throw IllegalStateException("LODE init() failed (check logcat for LENS_OCR / LensAssetInit)")
        }
        val pssAfterInit = MemoryMetrics.sampleSelf()
        var peakMem = pssAfterInit
        var pssAfterFirst = pssAfterInit

        val samplerJob: Job = CoroutineScope(Dispatchers.Default).launch {
            while (isActive) {
                val s = MemoryMetrics.sampleSelf()
                if (s.totalPssKb > peakMem.totalPssKb) peakMem = s
                delay(50)
            }
        }

        val times = ArrayList<Double>(benchPages.size)
        val jaCers = ArrayList<Double>()
        val latnCers = ArrayList<Double>()

        try {
            for ((i, page) in benchPages.withIndex()) {
                val bmp = decodeAssetBitmap(context, "bench_pages/${page.file}")
                val t0 = System.nanoTime()
                val lines = try {
                    lode.recognize(bmp)
                } finally {
                    bmp.recycle()
                }
                val elapsedMs = (System.nanoTime() - t0) / 1e6
                times.add(elapsedMs)

                val s = MemoryMetrics.sampleSelf()
                if (i == 0) pssAfterFirst = s
                if (s.totalPssKb > peakMem.totalPssKb) peakMem = s

                if (page.groundTruth.isNotEmpty()) {
                    val hyp = lines.joinToString("")
                    val c = CerUtils.cer(page.groundTruth, hyp)
                    if (page.category == "ja") jaCers.add(c)
                    else if (page.category == "latn") latnCers.add(c)
                }
                onProgress("LODE: page ${i + 1}/${benchPages.size} (${"%.0f".format(Locale.US, elapsedMs)} ms)")
            }
        } finally {
            samplerJob.cancel()
        }

        lode.destroyAndPurge()
        System.gc()
        delay(200)
        val pssAfterDestroy = MemoryMetrics.sampleSelf()

        val sorted = times.sorted()
        val median = if (sorted.size % 2 == 1) sorted[sorted.size / 2]
        else (sorted[sorted.size / 2 - 1] + sorted[sorted.size / 2]) / 2.0

        val res = LodeBenchResult(
            pageCount = benchPages.size,
            coldInitMs = coldInitMs,
            firstPageMs = times.first(),
            medianPageMs = median,
            pssBefore = pssBefore,
            pssAfterInit = pssAfterInit,
            pssAfterFirst = pssAfterFirst,
            pssPeak = peakMem,
            pssAfterDestroyPurge = pssAfterDestroy,
            jaCerPct = if (jaCers.isNotEmpty()) jaCers.average() * 100.0 else Double.NaN,
            latnCerPct = if (latnCers.isNotEmpty()) latnCers.average() * 100.0 else Double.NaN,
            screenAiJaCerPct = saJaCer,
            screenAiLatnCerPct = saLatnCer,
            error = null,
        )

        return buildString {
            appendLine("## LODE vs ScreenAI Comparison (Android)")
            appendLine("- **Device:** ${device.formatLine()}")
            appendLine("- **Pages:** ${res.pageCount} generated JA+Latn pages")
            appendLine()
            appendLine("| Engine | Init (ms) | 1st Page (ms) | Median (ms) | Start PSS | Init PSS | 1st PSS | Peak PSS (NatHeap) | After Destroy+Purge | JA CER | Latn CER |")
            appendLine("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            appendLine(
                String.format(
                    Locale.US,
                    "| LODE | %.0f | %.0f | %.0f | %.1f MB | %.1f MB | %.1f MB | %.1f MB (%.1f) | %.1f MB | %.2f%% | %.2f%% |",
                    res.coldInitMs,
                    res.firstPageMs,
                    res.medianPageMs,
                    res.pssBefore.pssMb(),
                    res.pssAfterInit.pssMb(),
                    res.pssAfterFirst.pssMb(),
                    res.pssPeak.pssMb(),
                    res.pssPeak.nativeHeapMb(),
                    res.pssAfterDestroyPurge.pssMb(),
                    res.jaCerPct,
                    res.latnCerPct,
                )
            )
            if (saInitMs != null && saMedianMs != null && saPeakPssMb != null) {
                appendLine(
                    String.format(
                        Locale.US,
                        "| ScreenAI (2t/2p shared) | %.0f | - | %.0f | - | - | - | %.1f MB | - | %.2f%% | %.2f%% |",
                        saInitMs,
                        saMedianMs,
                        saPeakPssMb,
                        saJaCer ?: Double.NaN,
                        saLatnCer ?: Double.NaN,
                    )
                )
            }
        }
    }

    private fun formatScreenAiReport(
        device: DeviceSummary,
        libVer: String,
        modelManifest: ModelManifest,
        appStartMem: MemSample,
        totalPages: Int,
        results: List<ConfigResult>,
        isolation: IsolationResult,
    ): String = buildString {
        appendLine("## ScreenAI Android Bench Report (Stage 5F)")
        appendLine("- **Device:** ${device.formatLine()}")
        appendLine("- **Library version:** `$libVer` (`arm64-v8a`, Base+Jpan ${modelManifest.files.size} files / ${"%.2f".format(Locale.US, modelManifest.totalBytes / 1048576.0)} MiB)")
        appendLine("- **CIPD pin:** `${modelManifest.cipdPackage}` @ `${modelManifest.cipdVersion}` (`${modelManifest.cipdInstance}`)")
        appendLine("- **App start memory:** ${appStartMem.formatShort()}")

        val full = results.firstOrNull { it.config.fullPageSet }
        if (full != null) {
            appendLine("- **Correctness (all $totalPages pages, 4t/4p light=off shared=on):**")
            appendLine("  - `${full.macMatches}/$totalPages` byte-identical to `mac-arm64`")
            appendLine("  - `${full.linuxMatches}/$totalPages` byte-identical to `linux-arm64`")
            if (full.jaCerPct != null && full.latnCerPct != null) {
                appendLine(
                    String.format(
                        Locale.US,
                        "  - CER vs ground truth: JA **%.2f%%**, Latn **%.2f%%**",
                        full.jaCerPct,
                        full.latnCerPct,
                    )
                )
            }
        }
        appendLine()
        appendLine("### Config Matrix (PSS MB / Native Heap MB)")
        appendLine("| Config | Pages | Init ms | 1st ms | Median ms | Start | After Init | After 1st | Peak (NatHeap) | After Uninit+Purge (rc) | Re-init+1p (ms) |")
        appendLine("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for (r in results) {
            appendLine(
                String.format(
                    Locale.US,
                    "| %s | %d | %.0f | %.0f | %.0f | %.1f | %.1f | %.1f | %.1f (%.1f) | %.1f (rc=%d) | %.1f (%.0f+%.0f) |",
                    r.config.label,
                    r.pageCount,
                    r.coldInitMs,
                    r.firstPageMs,
                    r.medianPageMs,
                    r.pssStart.pssMb(),
                    r.pssAfterInit.pssMb(),
                    r.pssAfterFirst.pssMb(),
                    r.pssPeak.pssMb(),
                    r.pssPeak.nativeHeapMb(),
                    r.pssAfterPurge.pssMb(),
                    r.purgeRc,
                    r.pssAfterReinitPage.pssMb(),
                    r.reinitMs,
                    r.reinitPageMs,
                )
            )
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
                    isolation.mainBefore.pssMb(),
                    isolation.mainDuring.pssMb(),
                    isolation.mainAfter.pssMb(),
                )
            )
            appendLine(
                String.format(
                    Locale.US,
                    "- Child `:ocr` process: PSS **%.1f MB** (natHeap %.1f MB), init %.0f ms, 1 page %.0f ms, mac-arm64 hash match=%s",
                    isolation.childPssKb / 1024.0,
                    isolation.childNativeHeapKb / 1024.0,
                    isolation.childInitMs,
                    isolation.childOcrMs,
                    isolation.childMatchedMac,
                )
            )
        }
    }
}
