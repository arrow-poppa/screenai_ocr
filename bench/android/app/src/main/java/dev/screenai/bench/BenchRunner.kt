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
import android.util.Log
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

data class StageBreakdown(
    val preMs: Double,
    val detInfMs: Double,
    val detPostMs: Double,
    val recInfMs: Double,
    val recPostMs: Double,
    val recPostCopyMs: Double,
    val recPostDecodeMs: Double,
    val computeMs: Double,
    val medianLines: Double = 0.0,
    val recClasses: Int = 0,
    val recStepsMean: Double = 0.0,
    val recStepsMax: Int = 0,
)

data class IndraPageDiag(
    val lang: String,
    val file: String,
    val adaptiveFired: Boolean,
    val adaptiveSide: Int,
    val lineCount: Int,
)

data class EngineCompareRow(
    val engineName: String,
    val threadsLabel: String,
    val initMs: Double,
    val firstPageMs: Double,
    val medianPageMs: Double,
    val pssStart: MemSample,
    val pssAfterInit: MemSample,
    val pssAfterFirst: MemSample,
    val pssPeak: MemSample,
    val pssAfterCloseOnly: MemSample?,
    val pssAfterUnload: MemSample,
    val perLangCerPct: Map<String, Double>,
    val perLangLineCerPct: Map<String, Double> = emptyMap(),
    val stages: StageBreakdown? = null,
)

data class AllowlistCompareResult(
    val allEnabledPeakPssMb: Double,
    val allEnabledMeanCerPct: Double,
    val scopedPeakPssMb: Double,
    val scopedMeanCerPct: Double,
    val scopedPeakByScriptMb: Map<String, Double>,
    val installedCount: Int,
)

data class EngineSwitchStep(
    val stepLabel: String,
    val pssBeforeLoad: MemSample,
    val pssPeak: MemSample,
    val pssAfterClose: MemSample,
    val pssAfterPurge: MemSample,
)

data class LodePageDiag(
    val lang: String,
    val file: String,
    val dirCounts: Map<Int, Int>,
    val lineCount: Int,
    val hypSnippet: String,
    val gtSnippet: String,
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
    private const val STEP_TAG = "BenchStep"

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
        enabledSections: Set<BenchSection> = BenchSection.values().toSet(),
        resume: Boolean = false,
        onProgress: (String) -> Unit,
    ): String {
        val device = MemoryMetrics.deviceSummary(context)
        val autoThreads = device.cpu.autoHalfCores
        val modelManifest = CipdRangeDownloader.loadManifest(context)
        val modelDir = CipdRangeDownloader.modelsDir(context).absolutePath
        val installed = CipdRangeDownloader.installedScripts(context)
        val paddleReady = PaddleModelDownloader.areModelsPresent(context)
        val paddleNcnnReady = PaddleNcnnDownloader.areModelsPresent(context)
        val indraReady = IndraModelDownloader.areModelsPresent(context)
        val allPages = loadPages(context)

        val euroLatn = allPages.filter { it.category == "euro_latn" }
        val euroCyrl = allPages.filter { it.category == "euro_cyrl" }
        val euroGrek = allPages.filter { it.category == "euro_grek" }
        val euroAll = euroLatn + euroCyrl + euroGrek
        val jaPages = allPages.filter { it.category == "ja" }

        val screenAiLoaded = if (CipdRangeDownloader.isBasePresent(context)) {
            ScreenAiNative.ensureLoaded(context)
        } else {
            false
        }
        val libVer = if (screenAiLoaded) ScreenAiNative.nativeGetVersion() else "(not loaded)"
        val appStartMem = MemoryMetrics.sampleSelf()

        val initialHeader = buildString {
            appendLine("## ScreenAI × Paddle ORT × Paddle NCNN × IndraOCR × ML Kit × LODE Android Bench Report (v4.1 — Incremental Log)")
            appendLine("- **Device:** ${device.formatLine()}")
            appendLine("- **CPU topology:** ${device.cpu.formatLine()}")
            appendLine("- **App start memory:** ${appStartMem.formatShort()}")
            appendLine("- **Sections enabled:** ${enabledSections.joinToString(", ") { it.label }}")
            appendLine()
        }

        var ckpt = if (resume) {
            BenchCheckpoint.prepareResume(context) ?: BenchCheckpoint.startFreshRun(context, initialHeader)
        } else {
            BenchCheckpoint.startFreshRun(context, initialHeader)
        }

        val failedSteps = LinkedHashMap<String, String>()
        val ncnnWarnings = ArrayList<String>()

        fun shouldRun(stepId: String): Boolean {
            if (stepId in ckpt.completedStepIds || stepId in ckpt.crashedSteps) {
                Log.i(STEP_TAG, "SKIP $stepId (already completed or crashed on previous run)")
                return false
            }
            return true
        }

        fun updatePage(stepId: String, section: String, engine: String, threads: String, pageIdx: Int) {
            ckpt = BenchCheckpoint.markStepProgress(context, ckpt, stepId, section, engine, threads, pageIdx)
        }

        suspend fun <T> runGuardedStep(
            stepId: String,
            section: String,
            engine: String,
            threads: String,
            formatChunk: (T) -> String,
            block: suspend (onPage: (Int) -> Unit) -> T,
        ): T? {
            if (!shouldRun(stepId)) return null
            Log.i(STEP_TAG, "START $stepId | $section | $engine | $threads")
            ckpt = BenchCheckpoint.markStepProgress(context, ckpt, stepId, section, engine, threads, 0)
            return try {
                val res = block { pageIdx -> updatePage(stepId, section, engine, threads, pageIdx) }
                val chunk = formatChunk(res)
                ckpt = BenchCheckpoint.markStepDone(context, ckpt, stepId, chunk)
                Log.i(STEP_TAG, "END $stepId | OK")
                res
            } catch (t: Throwable) {
                val err = "${t.javaClass.simpleName}: ${t.message ?: t.toString()}"
                Log.e(STEP_TAG, "END $stepId | FAILED: $err", t)
                failedSteps[stepId] = "$section / $engine ($threads) -> $err"
                ckpt = BenchCheckpoint.markStepDone(
                    context,
                    ckpt,
                    stepId,
                    "- **FAILED** `$stepId` ($section / $engine / $threads): `$err`\n",
                )
                null
            }
        }

        fun formatEngineChunk(e: EngineCompareRow): String {
            val stPart = e.stages?.let {
                String.format(
                    Locale.US,
                    " | compute=%.1f ms (pre=%.1f det=%.1f+%.1f rec=%.1f+[copy=%.1f+dec=%.1f])",
                    it.computeMs, it.preMs, it.detInfMs, it.detPostMs, it.recInfMs, it.recPostCopyMs, it.recPostDecodeMs,
                )
            } ?: ""
            val meanCer = e.perLangCerPct.values.filter { !it.isNaN() }.takeIf { it.isNotEmpty() }?.average()
            val meanLineCer = e.perLangLineCerPct.values.filter { !it.isNaN() }.takeIf { it.isNotEmpty() }?.average()
            val cerPart = if (meanCer != null && meanLineCer != null) {
                String.format(Locale.US, " | CER=%.2f%% (line=%.2f%%)", meanCer, meanLineCer)
            } else ""
            return String.format(
                Locale.US,
                "- **%s** (%s): init=%.0f ms, 1st=%.0f ms, **total=%.0f ms**%s | PSS start=%.1f peak=%.1f (nat=%.1f) unload=%.1f MB%s\n",
                e.engineName, e.threadsLabel, e.initMs, e.firstPageMs, e.medianPageMs,
                stPart, e.pssStart.pssMb(), e.pssPeak.pssMb(), e.pssPeak.nativeHeapMb(), e.pssAfterUnload.pssMb(), cerPart,
            )
        }

        // =========================================================================
        // 0. Runtime A/B (v4.2) — fair, tuned Paddle ORT vs Paddle NCNN (2 reversed rounds)
        // =========================================================================
        val abSuite = if (BenchSection.RUNTIME_AB in enabledSections && (paddleReady || paddleNcnnReady)) {
            RuntimeAbRunner.runSuite(
                context = context,
                device = device,
                euroAll = euroAll,
                paddleReady = paddleReady,
                paddleNcnnReady = paddleNcnnReady,
                warningsOut = ncnnWarnings,
                runGuarded = { stepId, section, engine, threads, fmt, blk ->
                    runGuardedStep(stepId, section, engine, threads, fmt, blk)
                },
                onProgress = onProgress,
            )
        } else null

        // =========================================================================
        // 1. ALL ScreenAI measurements FIRST (before ML Kit / Paddle / LODE touch process RAM)
        // =========================================================================
        val correctnessPages = euroAll + if ("Jpan" in installed) jaPages else emptyList()
        var macMatches = 0
        var linuxMatches = 0
        var saScopedRow: EngineCompareRow? = null
        var scopedPeakByScriptMb: Map<String, Double> = emptyMap()
        var saAllEnabledRow: EngineCompareRow? = null
        val latinResults = ArrayList<ConfigResult>()
        val jaResults = ArrayList<ConfigResult>()

        if (BenchSection.SCREENAI in enabledSections && screenAiLoaded) {
            runGuardedStep(
                stepId = "screenai_correctness",
                section = BenchSection.SCREENAI.label,
                engine = "ScreenAI correctness",
                threads = "2t/2p",
                formatChunk = { (m, l) -> "- **ScreenAI correctness:** linux-arm64=`$l/${correctnessPages.size}`, mac-arm64=`$m/${correctnessPages.size}`\n" },
            ) { onPage ->
                onProgress("Checking linux-arm64 hash parity on ${correctnessPages.size} pages...")
                runCorrectnessPass(context, modelDir, installed, correctnessPages, onPage)
            }?.let { (m, l) ->
                macMatches = m
                linuxMatches = l
            }

            runGuardedStep(
                stepId = "screenai_scoped",
                section = BenchSection.SCREENAI.label,
                engine = "ScreenAI scoped",
                threads = "${autoThreads}t/${autoThreads}p",
                formatChunk = { (row, _) -> formatEngineChunk(row) },
            ) { onPage ->
                onProgress("Running ScreenAI (auto half cores=${autoThreads}t/${autoThreads}p shared, scoped) on ${euroAll.size} European pages...")
                runScreenAiEuroScoped(context, modelDir, autoThreads, euroAll, onProgress, onPage)
            }?.let { (row, peaks) ->
                saScopedRow = row
                scopedPeakByScriptMb = peaks
            }

            saAllEnabledRow = runGuardedStep(
                stepId = "screenai_all_enabled",
                section = BenchSection.SCREENAI.label,
                engine = "ScreenAI all-enabled",
                threads = "${autoThreads}t/${autoThreads}p",
                formatChunk = { formatEngineChunk(it) },
            ) { onPage ->
                onProgress("Running ScreenAI (all scripts enabled) on ${euroAll.size} European pages...")
                runScreenAiEuroAllEnabled(context, modelDir, autoThreads, euroAll, onProgress, onPage)
            }

            val latinConfigs = mutableListOf(
                BenchConfig("auto (half cores=${autoThreads}t/${autoThreads}p) shared=on batch=8", autoThreads, autoThreads, lightMode = false, shared = true, recBatch = 8, enabledScripts = "NONE"),
                BenchConfig("4t/4p shared=on batch=8", 4, 4, lightMode = false, shared = true, recBatch = 8, enabledScripts = "NONE"),
                BenchConfig("3t/3p shared=on batch=8", 3, 3, lightMode = false, shared = true, recBatch = 8, enabledScripts = "NONE"),
                BenchConfig("2t/2p shared=on batch=8", 2, 2, lightMode = false, shared = true, recBatch = 8, enabledScripts = "NONE"),
                BenchConfig("1t/1p shared=on batch=8", 1, 1, lightMode = false, shared = true, recBatch = 8, enabledScripts = "NONE"),
                BenchConfig("4t/4p shared=off batch=8 (base)", 4, 4, lightMode = false, shared = false, recBatch = 8, enabledScripts = "NONE"),
            )
            for (b in EXPOSED_REC_BATCHES) {
                latinConfigs.add(
                    BenchConfig("2t/2p shared=on batch=$b", 2, 2, lightMode = false, shared = true, recBatch = b, enabledScripts = "NONE")
                )
            }

            for ((idx, cfg) in latinConfigs.withIndex()) {
                runGuardedStep(
                    stepId = "screenai_latin_$idx",
                    section = BenchSection.SCREENAI.label,
                    engine = "ScreenAI Latin: ${cfg.label}",
                    threads = "${cfg.threads}t/${cfg.pool}p",
                    formatChunk = { r ->
                        String.format(
                            Locale.US,
                            "- **ScreenAI Latin %s:** init=%.0f ms, med=%.0f ms, peak=%.1f MB (nat=%.1f), purge=%.1f MB\n",
                            r.config.label, r.coldInitMs, r.medianPageMs, r.pssPeak.pssMb(), r.pssPeak.nativeHeapMb(), r.pssAfterPurge.pssMb(),
                        )
                    },
                ) { onPage ->
                    onProgress("ScreenAI Latin ${idx + 1}/${latinConfigs.size}: ${cfg.label}...")
                    runSingleConfig(context, modelDir, cfg, euroLatn, onProgress, onPage)
                }?.let { latinResults.add(it) }
            }

            if ("Jpan" in installed && jaPages.isNotEmpty()) {
                val jaCfgs = listOf(
                    BenchConfig("Jpan 2t/2p light=off shared=on", 2, 2, lightMode = false, shared = true, recBatch = 4, enabledScripts = "Jpan"),
                    BenchConfig("Jpan 2t/2p light=on  shared=on", 2, 2, lightMode = true, shared = true, recBatch = 4, enabledScripts = "Jpan"),
                )
                for ((idx, cfg) in jaCfgs.withIndex()) {
                    runGuardedStep(
                        stepId = "screenai_jpan_$idx",
                        section = BenchSection.SCREENAI.label,
                        engine = cfg.label,
                        threads = "${cfg.threads}t/${cfg.pool}p",
                        formatChunk = { r ->
                            String.format(
                                Locale.US,
                                "- **%s:** med=%.0f ms, peak=%.1f MB, CER=%.2f%%\n",
                                r.config.label, r.medianPageMs, r.pssPeak.pssMb(), r.perLangCerPct["ja"] ?: Double.NaN,
                            )
                        },
                    ) { onPage ->
                        onProgress("ScreenAI Optional Jpan: ${cfg.label}...")
                        runSingleConfig(context, modelDir, cfg, jaPages, onProgress, onPage)
                    }?.let { jaResults.add(it) }
                }
            }
        }

        val allowlistCompare = if (saScopedRow != null && saAllEnabledRow != null) {
            AllowlistCompareResult(
                allEnabledPeakPssMb = saAllEnabledRow!!.pssPeak.pssMb(),
                allEnabledMeanCerPct = saAllEnabledRow!!.perLangCerPct.values.filter { !it.isNaN() }.average(),
                scopedPeakPssMb = saScopedRow!!.pssPeak.pssMb(),
                scopedMeanCerPct = saScopedRow!!.perLangCerPct.values.filter { !it.isNaN() }.average(),
                scopedPeakByScriptMb = scopedPeakByScriptMb,
                installedCount = installed.size,
            )
        } else null

        // =========================================================================
        // 2. Clean-unload engines BEFORE leaking engines
        // =========================================================================
        val paddleRows = ArrayList<EngineCompareRow>()
        var xnnpackNote: String? = null
        if (paddleReady) {
            if (BenchSection.PADDLE_ORT_UNBATCHED in enabledSections) {
                for (t in listOf(2, 3, 4)) {
                    runGuardedStep(
                        stepId = "paddle_ort_unbatched_${t}t",
                        section = BenchSection.PADDLE_ORT_UNBATCHED.label,
                        engine = "Paddle ORT unbatched",
                        threads = "${t}t",
                        formatChunk = { formatEngineChunk(it) },
                    ) { onPage ->
                        onProgress("Running Paddle ORT unbatched (${t}t) on ${euroAll.size} European pages...")
                        runPaddleBench(context, t, "Paddle ORT unbatched (${t}t)", euroAll, batched = false, useXnnpack = false, onProgress, onPage)
                    }?.let { paddleRows.add(it) }
                }
            }
            if (BenchSection.PADDLE_ORT_BATCHED in enabledSections) {
                for (t in listOf(2, 3, 4)) {
                    runGuardedStep(
                        stepId = "paddle_ort_batched_${t}t",
                        section = BenchSection.PADDLE_ORT_BATCHED.label,
                        engine = "Paddle ORT batched",
                        threads = "${t}t",
                        formatChunk = { formatEngineChunk(it) },
                    ) { onPage ->
                        onProgress("Running Paddle ORT batched (${t}t) on ${euroAll.size} European pages...")
                        runPaddleBench(context, t, "Paddle ORT batched (${t}t)", euroAll, batched = true, useXnnpack = false, onProgress, onPage)
                    }?.let { paddleRows.add(it) }
                }
            }
            if (BenchSection.XNNPACK in enabledSections) {
                runGuardedStep(
                    stepId = "paddle_ort_xnnpack_3t",
                    section = BenchSection.XNNPACK.label,
                    engine = "Paddle ORT batched + XNNPACK",
                    threads = "3t",
                    formatChunk = { row -> row?.let { formatEngineChunk(it) } ?: "- **Paddle ORT + XNNPACK (3t):** $xnnpackNote\n" },
                ) { onPage ->
                    onProgress("Running Paddle ORT batched + XNNPACK EP (3t) on ${euroAll.size} European pages...")
                    try {
                        runPaddleBench(context, 3, "Paddle ORT batched + XNNPACK (3t)", euroAll, batched = true, useXnnpack = true, onProgress, onPage)
                    } catch (t: Throwable) {
                        xnnpackNote = "Paddle ORT + XNNPACK EP (3t) unavailable: ${t.message}"
                        null
                    }
                }?.let { paddleRows.add(it) }
            }
        }

        val indraRows = ArrayList<EngineCompareRow>()
        val indraDiags = ArrayList<IndraPageDiag>()
        if (indraReady && BenchSection.INDRA in enabledSections) {
            for (t in listOf(2, 3, 4)) {
                runGuardedStep(
                    stepId = "indra_${t}t",
                    section = BenchSection.INDRA.label,
                    engine = "IndraOCR",
                    threads = "${t}t",
                    formatChunk = { formatEngineChunk(it) },
                ) { onPage ->
                    onProgress("Running IndraOCR (${t}t) on ${euroAll.size} European pages...")
                    val diagTarget = if (t == 3) indraDiags else null
                    runIndraBench(context, t, "IndraOCR (${t}t)", euroAll, diagTarget, onProgress, onPage)
                }?.let { indraRows.add(it) }
            }
        }

        val paddleNcnnRows = ArrayList<EngineCompareRow>()
        if (paddleNcnnReady) {
            if (BenchSection.PADDLE_NCNN in enabledSections) {
                for (t in listOf(2, 3, 4)) {
                    runGuardedStep(
                        stepId = "paddle_ncnn_unbatched_${t}t",
                        section = BenchSection.PADDLE_NCNN.label,
                        engine = "Paddle NCNN unbatched",
                        threads = "${t}t",
                        formatChunk = { formatEngineChunk(it) },
                    ) { onPage ->
                        onProgress("Running Paddle NCNN unbatched (${t}t) on ${euroAll.size} European pages...")
                        runPaddleNcnnBench(context, t, 1, "Paddle NCNN unbatched (${t}t)", euroAll, ncnnWarnings, onProgress, onPage)
                    }?.let { paddleNcnnRows.add(it) }
                }
            }
            if (BenchSection.NCNN_PARALLEL in enabledSections) {
                for (t in listOf(2, 3, 4)) {
                    val perEx = maxOf(1, t / 2)
                    runGuardedStep(
                        stepId = "paddle_ncnn_parallel_${t}t",
                        section = BenchSection.NCNN_PARALLEL.label,
                        engine = "Paddle NCNN 2x parallel",
                        threads = "${t}t (${perEx}+${perEx})",
                        formatChunk = { formatEngineChunk(it) },
                    ) { onPage ->
                        onProgress("Running Paddle NCNN 2x parallel (${t}t: det=${t}t, rec=${perEx}+${perEx}) on ${euroAll.size} European pages...")
                        runPaddleNcnnBench(context, t, 2, "Paddle NCNN 2x parallel (${t}t: ${perEx}+${perEx})", euroAll, ncnnWarnings, onProgress, onPage)
                    }?.let { paddleNcnnRows.add(it) }
                }
            }
        }

        // =========================================================================
        // 3. Leaking engines LAST: ML Kit -> DSM-style -> LODE -> Engine-Switch -> :ocr isolation
        // =========================================================================
        val mlKitRow = if (BenchSection.MLKIT in enabledSections) {
            runGuardedStep(
                stepId = "mlkit_latin",
                section = BenchSection.MLKIT.label,
                engine = "ML Kit (Latin)",
                threads = "internal",
                formatChunk = { formatEngineChunk(it) },
            ) { onPage ->
                onProgress("Running official ML Kit (Latin) on ${euroAll.size} European pages...")
                runMlKitBench(context, euroAll, onProgress, onPage)
            }
        } else null

        val dsmRow = if (paddleReady && BenchSection.DSM in enabledSections) {
            runGuardedStep(
                stepId = "dsm_style",
                section = BenchSection.DSM.label,
                engine = "DSM-style",
                threads = "ML Kit + Paddle 3t",
                formatChunk = { formatEngineChunk(it) },
            ) { onPage ->
                onProgress("Running DSM-style (ML Kit Latn + Paddle 3t Cyrl/Grek)...")
                runDsmStyleBench(context, euroLatn, euroCyrl + euroGrek, onProgress, onPage)
            }
        } else null

        val lodeDiags = ArrayList<LodePageDiag>()
        val lodeRow = if (BenchSection.LODE in enabledSections && LodeBenchEngine(context).isInstalled()) {
            runGuardedStep(
                stepId = "lode_imported",
                section = BenchSection.LODE.label,
                engine = "LODE",
                threads = "internal",
                formatChunk = { row -> row?.let { formatEngineChunk(it) } ?: "- **LODE:** init failed\n" },
            ) { onPage ->
                onProgress("Running imported LODE on ${euroAll.size} European pages...")
                runLodeBench(context, euroAll, lodeDiags, onProgress, onPage)
            }
        } else null

        val switchPages = euroLatn.take(2)
        val hasAnySecondary = paddleReady || indraReady || paddleNcnnReady
        val switchCloseAll = if (BenchSection.ENGINE_SWITCH in enabledSections && screenAiLoaded && hasAnySecondary && switchPages.size >= 2) {
            runGuardedStep(
                stepId = "engine_switch_close_all",
                section = BenchSection.ENGINE_SWITCH.label,
                engine = "Engine-Switch (close all)",
                threads = "${autoThreads}t",
                formatChunk = { steps -> "- **Engine-Switch (close all):** ${steps.size} steps completed\n" },
            ) {
                onProgress("Running Engine-Switch test (close all + purge)...")
                runEngineSwitchTest(context, modelDir, autoThreads, switchPages, paddleReady, indraReady, paddleNcnnReady, keepMlKitOpen = false)
            }.orEmpty()
        } else emptyList()

        val switchKeepMlKit = if (BenchSection.ENGINE_SWITCH in enabledSections && screenAiLoaded && hasAnySecondary && switchPages.size >= 2) {
            runGuardedStep(
                stepId = "engine_switch_keep_mlkit",
                section = BenchSection.ENGINE_SWITCH.label,
                engine = "Engine-Switch (keep ML Kit)",
                threads = "${autoThreads}t",
                formatChunk = { steps -> "- **Engine-Switch (keep ML Kit):** ${steps.size} steps completed\n" },
            ) {
                onProgress("Running Engine-Switch test (ML Kit kept open/cached)...")
                runEngineSwitchTest(context, modelDir, autoThreads, switchPages, paddleReady, indraReady, paddleNcnnReady, keepMlKitOpen = true)
            }.orEmpty()
        } else emptyList()

        val isolation = if (BenchSection.ISOLATION in enabledSections && screenAiLoaded) {
            runGuardedStep(
                stepId = "ocr_isolation",
                section = BenchSection.ISOLATION.label,
                engine = ":ocr isolation",
                threads = "2t",
                formatChunk = { iso ->
                    if (iso.error != null) "- **:ocr isolation:** error=`${iso.error}`\n"
                    else String.format(Locale.US, "- **:ocr isolation:** main %.1f -> %.1f -> %.1f MB, child %.1f MB\n", iso.mainBefore.pssMb(), iso.mainDuring.pssMb(), iso.mainAfter.pssMb(), iso.childPssKb / 1024.0)
                },
            ) {
                onProgress("Running :ocr isolated process test...")
                val isoPage = euroLatn.firstOrNull() ?: allPages.first()
                runIsolationTest(context, modelDir, isoPage)
            }
        } else null

        val summaryReport = formatFullReport(
            device = device,
            libVer = libVer,
            manifest = modelManifest,
            installed = installed,
            paddleReady = paddleReady,
            paddleNcnnReady = paddleNcnnReady,
            indraReady = indraReady,
            appStartMem = appStartMem,
            correctnessTotal = correctnessPages.size,
            macMatches = macMatches,
            linuxMatches = linuxMatches,
            hasMacHashes = correctnessPages.any { it.macArm64Sha256.isNotEmpty() },
            latinResults = latinResults,
            jaResults = jaResults,
            allowlistCompare = allowlistCompare,
            engines = listOfNotNull(saScopedRow, saAllEnabledRow) + paddleRows + indraRows + paddleNcnnRows + listOfNotNull(mlKitRow, dsmRow, lodeRow),
            xnnpackNote = xnnpackNote,
            indraDiags = indraDiags,
            lodeDiags = lodeDiags,
            switchCloseAll = switchCloseAll,
            switchKeepMlKit = switchKeepMlKit,
            isolation = isolation,
            crashedSteps = ckpt.crashedSteps,
            failedSteps = failedSteps,
            ncnnWarnings = ncnnWarnings,
            abSuite = abSuite,
        )

        val finalReport = if (resume) {
            val prior = BenchCheckpoint.readPartialResults(context)
            "$summaryReport\n\n---\n\n### Incremental Partial Log (including pre-resume steps)\n$prior"
        } else {
            summaryReport
        }
        BenchCheckpoint.markFinished(context, ckpt, finalReport)
        return finalReport
    }

    private suspend fun runCorrectnessPass(
        context: Context,
        modelDir: String,
        installed: Set<String>,
        correctnessPages: List<BenchPage>,
        onPage: (Int) -> Unit = {},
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
            for ((idx, page) in correctnessPages.withIndex()) {
                onPage(idx)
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

    private suspend fun runScreenAiEuroScoped(
        context: Context,
        modelDir: String,
        perfCores: Int,
        euroAll: List<BenchPage>,
        onProgress: (String) -> Unit,
        onPage: (Int) -> Unit = {},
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
        val perLangLine = LinkedHashMap<String, MutableList<Double>>()
        var globalIdx = 0

        for ((script, pages) in byScript) {
            if (pages.isEmpty()) continue
            val allow = if (script == "Latn") "NONE" else script
            ScreenAiNative.configureEnv(
                numThreads = perfCores,
                poolSize = perfCores,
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
                    onPage(globalIdx)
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
                        val hypLines = ScreenAiNative.decodeVisualAnnotationLines(pb)
                        perLang.getOrPut(page.lang) { ArrayList() }.add(CerUtils.cer(page.groundTruth, hypLines.joinToString("")) * 100.0)
                        perLangLine.getOrPut(page.lang) { ArrayList() }.add(CerUtils.lineMatchedCer(page.groundTruth, hypLines) * 100.0)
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
            engineName = "ScreenAI (auto half cores=${perfCores}t/${perfCores}p shared, scoped)",
            threadsLabel = "auto (half cores) ${perfCores}t/${perfCores}p",
            initMs = firstInitMs,
            firstPageMs = times.firstOrNull() ?: 0.0,
            medianPageMs = medianOf(times),
            pssStart = pssStart,
            pssAfterInit = pssAfterInit,
            pssAfterFirst = pssAfterFirst,
            pssPeak = overallPeak,
            pssAfterCloseOnly = null,
            pssAfterUnload = pssAfterUnload,
            perLangCerPct = perLang.mapValues { it.value.average() },
            perLangLineCerPct = perLangLine.mapValues { it.value.average() },
        )
        return row to peakByScriptMb
    }

    private suspend fun runScreenAiEuroAllEnabled(
        context: Context,
        modelDir: String,
        perfCores: Int,
        euroAll: List<BenchPage>,
        onProgress: (String) -> Unit,
        onPage: (Int) -> Unit = {},
    ): EngineCompareRow {
        ScreenAiNative.nativeUninit()
        ScreenAiNative.nativeMalloptPurge()
        System.gc()
        delay(150)

        val pssStart = MemoryMetrics.sampleSelf()
        ScreenAiNative.configureEnv(
            numThreads = perfCores,
            poolSize = perfCores,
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
        val perLangLine = LinkedHashMap<String, MutableList<Double>>()
        try {
            for ((i, page) in euroAll.withIndex()) {
                onPage(i)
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
                    val hypLines = ScreenAiNative.decodeVisualAnnotationLines(pb)
                    perLang.getOrPut(page.lang) { ArrayList() }.add(CerUtils.cer(page.groundTruth, hypLines.joinToString("")) * 100.0)
                    perLangLine.getOrPut(page.lang) { ArrayList() }.add(CerUtils.lineMatchedCer(page.groundTruth, hypLines) * 100.0)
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
            threadsLabel = "auto (half cores) ${perfCores}t/${perfCores}p",
            initMs = initMs,
            firstPageMs = times.firstOrNull() ?: 0.0,
            medianPageMs = medianOf(times),
            pssStart = pssStart,
            pssAfterInit = pssAfterInit,
            pssAfterFirst = pssFirst,
            pssPeak = peak,
            pssAfterCloseOnly = null,
            pssAfterUnload = pssAfterUnload,
            perLangCerPct = perLang.mapValues { it.value.average() },
            perLangLineCerPct = perLangLine.mapValues { it.value.average() },
        )
    }

    private suspend fun runPaddleBench(
        context: Context,
        intraThreads: Int,
        label: String,
        pages: List<BenchPage>,
        batched: Boolean,
        useXnnpack: Boolean,
        onProgress: (String) -> Unit,
        onPage: (Int) -> Unit = {},
        warningsOut: MutableList<String>? = null,
    ): EngineCompareRow {
        System.gc()
        delay(150)
        val pssStart = MemoryMetrics.sampleSelf()

                val engine = PaddleOnnxEngine(context, intraThreads, batched = batched, useXnnpack = useXnnpack)
        val firstScript = pages.firstOrNull()?.script ?: "Latn"
        val tInit0 = System.nanoTime()
        engine.initForScript(firstScript)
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
        val preTimes = ArrayList<Double>(pages.size)
        val detInfTimes = ArrayList<Double>(pages.size)
        val detPostTimes = ArrayList<Double>(pages.size)
        val recInfTimes = ArrayList<Double>(pages.size)
        val recPostTimes = ArrayList<Double>(pages.size)
        val recPostCopyTimes = ArrayList<Double>(pages.size)
        val recPostDecTimes = ArrayList<Double>(pages.size)
        val computeTimes = ArrayList<Double>(pages.size)
        val lineCounts = ArrayList<Double>(pages.size)
        val stepsMeans = ArrayList<Double>(pages.size)
        var recClassesMax = 0
        var recStepsMax = 0
        val perLang = LinkedHashMap<String, MutableList<Double>>()
        val perLangLine = LinkedHashMap<String, MutableList<Double>>()
        try {
            for ((i, page) in pages.withIndex()) {
                onPage(i)
                val bmp = decodeAssetBitmap(context, "bench_pages/${page.file}")
                val t0 = System.nanoTime()
                val res = try {
                    engine.recognizeTimed(bmp, page.script)
                } finally {
                    bmp.recycle()
                }
                val ms = (System.nanoTime() - t0) / 1e6
                times.add(ms)
                preTimes.add(res.preMs)
                detInfTimes.add(res.detInfMs)
                detPostTimes.add(res.detPostMs)
                recInfTimes.add(res.recInfMs)
                recPostTimes.add(res.recPostMs)
                recPostCopyTimes.add(res.recPostCopyMs)
                recPostDecTimes.add(res.recPostDecodeMs)
                computeTimes.add(res.computeMs)
                lineCounts.add(res.lines.size.toDouble())
                stepsMeans.add(res.recStepsMean)
                if (res.recClasses > recClassesMax) recClassesMax = res.recClasses
                if (res.recStepsMax > recStepsMax) recStepsMax = res.recStepsMax
                Log.i(
                    STEP_TAG,
                    String.format(
                        Locale.US,
                        "%s [%s]: tot=%.1f cmp=%.1f lines=%d cls=%d stepsMean=%.1f stepsMax=%d (recCopy=%.1f recDec=%.1f)",
                        label, page.file, ms, res.computeMs, res.lines.size, res.recClasses, res.recStepsMean, res.recStepsMax,
                        res.recPostCopyMs, res.recPostDecodeMs,
                    )
                )
                if (res.warning != null) {
                    warningsOut?.add("$label [${page.file}]: ${res.warning}")
                }

                val s = MemoryMetrics.sampleSelf()
                if (i == 0) pssFirst = s
                if (s.totalPssKb > peak.totalPssKb) peak = s
                if (page.groundTruth.isNotEmpty()) {
                    perLang.getOrPut(page.lang) { ArrayList() }.add(
                        CerUtils.cer(page.groundTruth, res.lines.joinToString("")) * 100.0
                    )
                    perLangLine.getOrPut(page.lang) { ArrayList() }.add(
                        CerUtils.lineMatchedCer(page.groundTruth, res.lines) * 100.0
                    )
                }
                onProgress("$label: ${i + 1}/${pages.size} (tot ${"%.0f".format(Locale.US, ms)} / cmp ${"%.0f".format(Locale.US, res.computeMs)} ms)")
            }
        } finally {
            sampler.cancel()
        }

        engine.closeSessionsOnly()
        System.gc()
        delay(150)
        val pssAfterCloseOnly = MemoryMetrics.sampleSelf()

        ScreenAiNative.nativeMalloptPurge()
        System.gc()
        delay(150)
        val pssAfterPurge = MemoryMetrics.sampleSelf()

        val epTag = if (useXnnpack) "XNNPACK ${intraThreads}t" else "$intraThreads intra-op / 1 inter-op"
        return EngineCompareRow(
            engineName = label,
            threadsLabel = epTag,
            initMs = initMs,
            firstPageMs = times.firstOrNull() ?: 0.0,
            medianPageMs = medianOf(times),
            pssStart = pssStart,
            pssAfterInit = pssAfterInit,
            pssAfterFirst = pssFirst,
            pssPeak = peak,
            pssAfterCloseOnly = pssAfterCloseOnly,
            pssAfterUnload = pssAfterPurge,
            perLangCerPct = perLang.mapValues { it.value.average() },
            perLangLineCerPct = perLangLine.mapValues { it.value.average() },
            stages = StageBreakdown(
                preMs = medianOf(preTimes),
                detInfMs = medianOf(detInfTimes),
                detPostMs = medianOf(detPostTimes),
                recInfMs = medianOf(recInfTimes),
                recPostMs = medianOf(recPostTimes),
                recPostCopyMs = medianOf(recPostCopyTimes),
                recPostDecodeMs = medianOf(recPostDecTimes),
                computeMs = medianOf(computeTimes),
                medianLines = medianOf(lineCounts),
                recClasses = recClassesMax,
                recStepsMean = medianOf(stepsMeans),
                recStepsMax = recStepsMax,
            ),
        )
    }

    private suspend fun runPaddleNcnnBench(
        context: Context,
        numThreads: Int,
        parallelExtractors: Int,
        label: String,
        pages: List<BenchPage>,
        warningsOut: MutableList<String>,
        onProgress: (String) -> Unit,
        onPage: (Int) -> Unit = {},
    ): EngineCompareRow {
        System.gc()
        delay(150)
        val pssStart = MemoryMetrics.sampleSelf()

        val engine = PaddleNcnnEngine(context, numThreads, parallelExtractors)
        val firstScript = pages.firstOrNull()?.script ?: "Latn"
        val tInit0 = System.nanoTime()
        engine.initForScript(firstScript)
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
        val preTimes = ArrayList<Double>(pages.size)
        val detInfTimes = ArrayList<Double>(pages.size)
        val detPostTimes = ArrayList<Double>(pages.size)
        val recInfTimes = ArrayList<Double>(pages.size)
        val recPostTimes = ArrayList<Double>(pages.size)
        val recPostCopyTimes = ArrayList<Double>(pages.size)
        val recPostDecTimes = ArrayList<Double>(pages.size)
        val computeTimes = ArrayList<Double>(pages.size)
        val lineCounts = ArrayList<Double>(pages.size)
        val stepsMeans = ArrayList<Double>(pages.size)
        var recClassesMax = 0
        var recStepsMax = 0
        val perLang = LinkedHashMap<String, MutableList<Double>>()
        val perLangLine = LinkedHashMap<String, MutableList<Double>>()
        try {
            for ((i, page) in pages.withIndex()) {
                onPage(i)
                val bmp = decodeAssetBitmap(context, "bench_pages/${page.file}")
                val t0 = System.nanoTime()
                val res = try {
                    engine.recognizeTimed(bmp, page.script)
                } finally {
                    bmp.recycle()
                }
                val ms = (System.nanoTime() - t0) / 1e6
                times.add(ms)
                preTimes.add(res.preMs)
                detInfTimes.add(res.detInfMs)
                detPostTimes.add(res.detPostMs)
                recInfTimes.add(res.recInfMs)
                recPostTimes.add(res.recPostMs)
                recPostCopyTimes.add(res.recPostCopyMs)
                recPostDecTimes.add(res.recPostDecodeMs)
                computeTimes.add(res.computeMs)
                lineCounts.add(res.lines.size.toDouble())
                stepsMeans.add(res.recStepsMean)
                if (res.recClasses > recClassesMax) recClassesMax = res.recClasses
                if (res.recStepsMax > recStepsMax) recStepsMax = res.recStepsMax
                Log.i(
                    STEP_TAG,
                    String.format(
                        Locale.US,
                        "%s [%s]: tot=%.1f cmp=%.1f lines=%d cls=%d stepsMean=%.1f stepsMax=%d (recCopy=%.1f recDec=%.1f)",
                        label, page.file, ms, res.computeMs, res.lines.size, res.recClasses, res.recStepsMean, res.recStepsMax,
                        res.recPostCopyMs, res.recPostDecodeMs,
                    )
                )
                if (res.warning != null) {
                    warningsOut?.add("$label [${page.file}]: ${res.warning}")
                }

                val s = MemoryMetrics.sampleSelf()
                if (i == 0) pssFirst = s
                if (s.totalPssKb > peak.totalPssKb) peak = s
                if (page.groundTruth.isNotEmpty()) {
                    perLang.getOrPut(page.lang) { ArrayList() }.add(
                        CerUtils.cer(page.groundTruth, res.lines.joinToString("")) * 100.0
                    )
                    perLangLine.getOrPut(page.lang) { ArrayList() }.add(
                        CerUtils.lineMatchedCer(page.groundTruth, res.lines) * 100.0
                    )
                }
                onProgress("$label: ${i + 1}/${pages.size} (tot ${"%.0f".format(Locale.US, ms)} / cmp ${"%.0f".format(Locale.US, res.computeMs)} ms)")
            }
        } finally {
            sampler.cancel()
        }

        engine.closeSessionsOnly()
        System.gc()
        delay(150)
        val pssAfterCloseOnly = MemoryMetrics.sampleSelf()

        ScreenAiNative.nativeMalloptPurge()
        System.gc()
        delay(150)
        val pssAfterPurge = MemoryMetrics.sampleSelf()

        val thrDesc = if (parallelExtractors >= 2) {
            val perEx = maxOf(1, numThreads / 2)
            "det=${numThreads}t, rec=2x${perEx}t FP16"
        } else {
            "$numThreads threads FP16"
        }
        return EngineCompareRow(
            engineName = label,
            threadsLabel = thrDesc,
            initMs = initMs,
            firstPageMs = times.firstOrNull() ?: 0.0,
            medianPageMs = medianOf(times),
            pssStart = pssStart,
            pssAfterInit = pssAfterInit,
            pssAfterFirst = pssFirst,
            pssPeak = peak,
            pssAfterCloseOnly = pssAfterCloseOnly,
            pssAfterUnload = pssAfterPurge,
            perLangCerPct = perLang.mapValues { it.value.average() },
            perLangLineCerPct = perLangLine.mapValues { it.value.average() },
            stages = StageBreakdown(
                preMs = medianOf(preTimes),
                detInfMs = medianOf(detInfTimes),
                detPostMs = medianOf(detPostTimes),
                recInfMs = medianOf(recInfTimes),
                recPostMs = medianOf(recPostTimes),
                recPostCopyMs = medianOf(recPostCopyTimes),
                recPostDecodeMs = medianOf(recPostDecTimes),
                computeMs = medianOf(computeTimes),
                medianLines = medianOf(lineCounts),
                recClasses = recClassesMax,
                recStepsMean = medianOf(stepsMeans),
                recStepsMax = recStepsMax,
            ),
        )
    }

    /** DSM-style hybrid: ML Kit Latin for Latin pages + Paddle ONNX (3t) for Cyrl/Grek pages. */
    private suspend fun runDsmStyleBench(
        context: Context,
        latnPages: List<BenchPage>,
        nonLatnPages: List<BenchPage>,
        onProgress: (String) -> Unit,
        onPage: (Int) -> Unit = {},
    ): EngineCompareRow {
        System.gc()
        delay(150)
        val pssStart = MemoryMetrics.sampleSelf()

        val mlKit = MlKitBenchEngine()
        val tInit0 = System.nanoTime()
        mlKit.init()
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

        val times = ArrayList<Double>(latnPages.size + nonLatnPages.size)
        val perLang = LinkedHashMap<String, MutableList<Double>>()
        val perLangLine = LinkedHashMap<String, MutableList<Double>>()
        val paddle = PaddleOnnxEngine(context, 3, batched = true)

        try {
            for ((i, page) in latnPages.withIndex()) {
                onPage(i)
                val bmp = decodeAssetBitmap(context, "bench_pages/${page.file}")
                val t0 = System.nanoTime()
                val lines = try { mlKit.recognize(bmp) } finally { bmp.recycle() }
                val ms = (System.nanoTime() - t0) / 1e6
                times.add(ms)
                val s = MemoryMetrics.sampleSelf()
                if (i == 0) pssFirst = s
                if (s.totalPssKb > peak.totalPssKb) peak = s
                if (page.groundTruth.isNotEmpty()) {
                    perLang.getOrPut(page.lang) { ArrayList() }.add(CerUtils.cer(page.groundTruth, lines.joinToString("")) * 100.0)
                    perLangLine.getOrPut(page.lang) { ArrayList() }.add(CerUtils.lineMatchedCer(page.groundTruth, lines) * 100.0)
                }
                onProgress("DSM-style (ML Kit): ${i + 1}/${latnPages.size + nonLatnPages.size}")
            }
            mlKit.closeAndPurge()

            for ((j, page) in nonLatnPages.withIndex()) {
                onPage(latnPages.size + j)
                val bmp = decodeAssetBitmap(context, "bench_pages/${page.file}")
                val t0 = System.nanoTime()
                val lines = try { paddle.recognize(bmp, page.script) } finally { bmp.recycle() }
                val ms = (System.nanoTime() - t0) / 1e6
                times.add(ms)
                val s = MemoryMetrics.sampleSelf()
                if (s.totalPssKb > peak.totalPssKb) peak = s
                if (page.groundTruth.isNotEmpty()) {
                    perLang.getOrPut(page.lang) { ArrayList() }.add(CerUtils.cer(page.groundTruth, lines.joinToString("")) * 100.0)
                    perLangLine.getOrPut(page.lang) { ArrayList() }.add(CerUtils.lineMatchedCer(page.groundTruth, lines) * 100.0)
                }
                onProgress("DSM-style (Paddle 3t): ${latnPages.size + j + 1}/${latnPages.size + nonLatnPages.size}")
            }
        } finally {
            sampler.cancel()
        }

        paddle.closeSessionsOnly()
        System.gc()
        delay(150)
        val pssAfterCloseOnly = MemoryMetrics.sampleSelf()

        ScreenAiNative.nativeMalloptPurge()
        System.gc()
        delay(150)
        val pssAfterPurge = MemoryMetrics.sampleSelf()

        return EngineCompareRow(
            engineName = "DSM-style (ML Kit Latn + Paddle 3t)",
            threadsLabel = "ML Kit internal + Paddle 3t batched",
            initMs = initMs,
            firstPageMs = times.firstOrNull() ?: 0.0,
            medianPageMs = medianOf(times),
            pssStart = pssStart,
            pssAfterInit = pssAfterInit,
            pssAfterFirst = pssFirst,
            pssPeak = peak,
            pssAfterCloseOnly = pssAfterCloseOnly,
            pssAfterUnload = pssAfterPurge,
            perLangCerPct = perLang.mapValues { it.value.average() },
            perLangLineCerPct = perLangLine.mapValues { it.value.average() },
        )
    }

    private suspend fun runIndraBench(
        context: Context,
        intraThreads: Int,
        label: String,
        pages: List<BenchPage>,
        diagOut: MutableList<IndraPageDiag>?,
        onProgress: (String) -> Unit,
        onPage: (Int) -> Unit = {},
    ): EngineCompareRow {
        System.gc()
        delay(150)
        val pssStart = MemoryMetrics.sampleSelf()

        val engine = IndraOnnxEngine(context, intraThreads)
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
        val preTimes = ArrayList<Double>(pages.size)
        val detInfTimes = ArrayList<Double>(pages.size)
        val detPostTimes = ArrayList<Double>(pages.size)
        val recInfTimes = ArrayList<Double>(pages.size)
        val recPostTimes = ArrayList<Double>(pages.size)
        val recPostCopyTimes = ArrayList<Double>(pages.size)
        val recPostDecTimes = ArrayList<Double>(pages.size)
        val computeTimes = ArrayList<Double>(pages.size)
        val lineCounts = ArrayList<Double>(pages.size)
        val stepsMeans = ArrayList<Double>(pages.size)
        var recClassesMax = 0
        var recStepsMax = 0
        val perLang = LinkedHashMap<String, MutableList<Double>>()
        val perLangLine = LinkedHashMap<String, MutableList<Double>>()
        try {
            for ((i, page) in pages.withIndex()) {
                onPage(i)
                val bmp = decodeAssetBitmap(context, "bench_pages/${page.file}")
                val t0 = System.nanoTime()
                val res = try {
                    engine.recognizeTimed(bmp)
                } finally {
                    bmp.recycle()
                }
                val ms = (System.nanoTime() - t0) / 1e6
                times.add(ms)
                preTimes.add(res.preMs)
                detInfTimes.add(res.detInfMs)
                detPostTimes.add(res.detPostMs)
                recInfTimes.add(res.recInfMs)
                recPostTimes.add(res.recPostMs)
                recPostCopyTimes.add(res.recPostCopyMs)
                recPostDecTimes.add(res.recPostDecodeMs)
                computeTimes.add(res.computeMs)
                lineCounts.add(res.lines.size.toDouble())
                stepsMeans.add(res.recStepsMean)
                if (res.recClasses > recClassesMax) recClassesMax = res.recClasses
                if (res.recStepsMax > recStepsMax) recStepsMax = res.recStepsMax
                Log.i(
                    STEP_TAG,
                    String.format(
                        Locale.US,
                        "%s [%s]: tot=%.1f cmp=%.1f lines=%d cls=%d stepsMean=%.1f stepsMax=%d (recCopy=%.1f recDec=%.1f)",
                        label, page.file, ms, res.computeMs, res.lines.size, res.recClasses, res.recStepsMean, res.recStepsMax,
                        res.recPostCopyMs, res.recPostDecodeMs,
                    )
                )

                diagOut?.add(
                    IndraPageDiag(
                        lang = page.lang,
                        file = page.file,
                        adaptiveFired = res.adaptiveFired,
                        adaptiveSide = res.adaptiveSide,
                        lineCount = res.lines.size,
                    )
                )

                val s = MemoryMetrics.sampleSelf()
                if (i == 0) pssFirst = s
                if (s.totalPssKb > peak.totalPssKb) peak = s
                if (page.groundTruth.isNotEmpty()) {
                    perLang.getOrPut(page.lang) { ArrayList() }.add(
                        CerUtils.cer(page.groundTruth, res.lines.joinToString("")) * 100.0
                    )
                    perLangLine.getOrPut(page.lang) { ArrayList() }.add(
                        CerUtils.lineMatchedCer(page.groundTruth, res.lines) * 100.0
                    )
                }
                onProgress("$label: ${i + 1}/${pages.size} (tot ${"%.0f".format(Locale.US, ms)} / cmp ${"%.0f".format(Locale.US, res.computeMs)} ms)")
            }
        } finally {
            sampler.cancel()
        }

        engine.closeSessionsOnly()
        System.gc()
        delay(150)
        val pssAfterCloseOnly = MemoryMetrics.sampleSelf()

        ScreenAiNative.nativeMalloptPurge()
        System.gc()
        delay(150)
        val pssAfterPurge = MemoryMetrics.sampleSelf()

        return EngineCompareRow(
            engineName = label,
            threadsLabel = "$intraThreads intra-op / 1 inter-op",
            initMs = initMs,
            firstPageMs = times.firstOrNull() ?: 0.0,
            medianPageMs = medianOf(times),
            pssStart = pssStart,
            pssAfterInit = pssAfterInit,
            pssAfterFirst = pssFirst,
            pssPeak = peak,
            pssAfterCloseOnly = pssAfterCloseOnly,
            pssAfterUnload = pssAfterPurge,
            perLangCerPct = perLang.mapValues { it.value.average() },
            perLangLineCerPct = perLangLine.mapValues { it.value.average() },
            stages = StageBreakdown(
                preMs = medianOf(preTimes),
                detInfMs = medianOf(detInfTimes),
                detPostMs = medianOf(detPostTimes),
                recInfMs = medianOf(recInfTimes),
                recPostMs = medianOf(recPostTimes),
                recPostCopyMs = medianOf(recPostCopyTimes),
                recPostDecodeMs = medianOf(recPostDecTimes),
                computeMs = medianOf(computeTimes),
                medianLines = medianOf(lineCounts),
                recClasses = recClassesMax,
                recStepsMean = medianOf(stepsMeans),
                recStepsMax = recStepsMax,
            ),
        )
    }

    /**
     * Engine-switch test in a single process: ScreenAI -> ML Kit -> Paddle -> Indra -> ScreenAI (2 euro pages each).
     * When [keepMlKitOpen] is true, ML Kit stays open/cached across the switch (DSM pattern).
     */
    private suspend fun runEngineSwitchTest(
        context: Context,
        modelDir: String,
        perfCores: Int,
        pages: List<BenchPage>,
        paddleReady: Boolean,
        indraReady: Boolean,
        paddleNcnnReady: Boolean,
        keepMlKitOpen: Boolean,
    ): List<EngineSwitchStep> {
        val steps = ArrayList<EngineSwitchStep>(6)
        var cachedMlKit: MlKitBenchEngine? = null

        suspend fun sampleRun(label: String, runBlock: suspend () -> Unit, closeBlock: () -> Unit, purgeBlock: () -> Unit) {
            System.gc()
            delay(120)
            val before = MemoryMetrics.sampleSelf()
            var peak = before
            val sampler = CoroutineScope(Dispatchers.Default).launch {
                while (isActive) {
                    val s = MemoryMetrics.sampleSelf()
                    if (s.totalPssKb > peak.totalPssKb) peak = s
                    delay(50)
                }
            }
            try {
                runBlock()
                val s = MemoryMetrics.sampleSelf()
                if (s.totalPssKb > peak.totalPssKb) peak = s
            } finally {
                sampler.cancel()
            }
            closeBlock()
            System.gc()
            delay(150)
            val afterClose = MemoryMetrics.sampleSelf()

            purgeBlock()
            System.gc()
            delay(150)
            val afterPurge = MemoryMetrics.sampleSelf()
            steps.add(EngineSwitchStep(label, before, peak, afterClose, afterPurge))
        }

        // Step 1: ScreenAI
        sampleRun(
            label = "1. ScreenAI (${perfCores}t/${perfCores}p)",
            runBlock = {
                ScreenAiNative.configureEnv(perfCores, perfCores, sharedModel = true, sharedWeightsCache = true, recBatch = 8, enabledScripts = "NONE")
                ScreenAiNative.nativeInit(modelDir)
                ScreenAiNative.nativeSetLightMode(false)
                for (p in pages) {
                    val bmp = decodeAssetBitmap(context, "bench_pages/${p.file}")
                    val rgba = ScreenAiNative.bitmapToRgbaBytes(bmp)
                    ScreenAiNative.nativePerformOcr(rgba, bmp.width, bmp.height)
                    bmp.recycle()
                }
            },
            closeBlock = { ScreenAiNative.nativeUninit() },
            purgeBlock = { ScreenAiNative.nativeMalloptPurge() },
        )

        // Step 2: ML Kit (either closed or left open/cached)
        sampleRun(
            label = if (keepMlKitOpen) "2. ML Kit (kept open)" else "2. ML Kit (closed)",
            runBlock = {
                val ml = MlKitBenchEngine()
                ml.init()
                cachedMlKit = ml
                for (p in pages) {
                    val bmp = decodeAssetBitmap(context, "bench_pages/${p.file}")
                    try { ml.recognize(bmp) } finally { bmp.recycle() }
                }
            },
            closeBlock = {
                if (!keepMlKitOpen) {
                    cachedMlKit?.closeOnly()
                    cachedMlKit = null
                }
            },
            purgeBlock = { ScreenAiNative.nativeMalloptPurge() },
        )

        // Step 3: Paddle ONNX (3t)
        if (paddleReady) {
            var paddleRef: PaddleOnnxEngine? = null
            sampleRun(
                label = "3. Paddle ONNX (3t)",
                runBlock = {
                    val pad = PaddleOnnxEngine(context, 3)
                    paddleRef = pad
                    for (p in pages) {
                        val bmp = decodeAssetBitmap(context, "bench_pages/${p.file}")
                        try { pad.recognize(bmp, p.script) } finally { bmp.recycle() }
                    }
                },
                closeBlock = {
                    paddleRef?.closeSessionsOnly()
                    paddleRef = null
                },
                purgeBlock = { ScreenAiNative.nativeMalloptPurge() },
            )
        }

        // Step 4: IndraOCR (3t)
        if (indraReady) {
            var indraRef: IndraOnnxEngine? = null
            sampleRun(
                label = "4. IndraOCR (3t)",
                runBlock = {
                    val indra = IndraOnnxEngine(context, 3)
                    indraRef = indra
                    for (p in pages) {
                        val bmp = decodeAssetBitmap(context, "bench_pages/${p.file}")
                        try { indra.recognize(bmp) } finally { bmp.recycle() }
                    }
                },
                closeBlock = {
                    indraRef?.closeSessionsOnly()
                    indraRef = null
                },
                purgeBlock = { ScreenAiNative.nativeMalloptPurge() },
            )
        }

        // Step 5: Paddle NCNN (3t)
        if (paddleNcnnReady) {
            var ncnnRef: PaddleNcnnEngine? = null
            sampleRun(
                label = "5. Paddle NCNN (3t)",
                runBlock = {
                    val ncnn = PaddleNcnnEngine(context, 3, 1)
                    ncnnRef = ncnn
                    for (p in pages) {
                        val bmp = decodeAssetBitmap(context, "bench_pages/${p.file}")
                        try { ncnn.recognize(bmp, p.script) } finally { bmp.recycle() }
                    }
                },
                closeBlock = {
                    ncnnRef?.closeSessionsOnly()
                    ncnnRef = null
                },
                purgeBlock = { ScreenAiNative.nativeMalloptPurge() },
            )
        }

        // Step 6: ScreenAI again
        sampleRun(
            label = "6. ScreenAI (${perfCores}t/${perfCores}p)",
            runBlock = {
                ScreenAiNative.configureEnv(perfCores, perfCores, sharedModel = true, sharedWeightsCache = true, recBatch = 8, enabledScripts = "NONE")
                ScreenAiNative.nativeInit(modelDir)
                ScreenAiNative.nativeSetLightMode(false)
                for (p in pages) {
                    val bmp = decodeAssetBitmap(context, "bench_pages/${p.file}")
                    val rgba = ScreenAiNative.bitmapToRgbaBytes(bmp)
                    ScreenAiNative.nativePerformOcr(rgba, bmp.width, bmp.height)
                    bmp.recycle()
                }
            },
            closeBlock = { ScreenAiNative.nativeUninit() },
            purgeBlock = { ScreenAiNative.nativeMalloptPurge() },
        )

        cachedMlKit?.closeAndPurge()
        cachedMlKit = null
        return steps
    }

    private suspend fun runSingleConfig(
        context: Context,
        modelDir: String,
        cfg: BenchConfig,
        pages: List<BenchPage>,
        onProgress: (String) -> Unit,
        onPage: (Int) -> Unit = {},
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
                onPage(i)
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
        onPage: (Int) -> Unit = {},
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
        val perLangLine = LinkedHashMap<String, MutableList<Double>>()
        try {
            for ((i, page) in pages.withIndex()) {
                onPage(i)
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
                    perLangLine.getOrPut(page.lang) { ArrayList() }.add(
                        CerUtils.lineMatchedCer(page.groundTruth, lines) * 100.0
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
            threadsLabel = "internal (not configurable)",
            initMs = initMs,
            firstPageMs = times.firstOrNull() ?: 0.0,
            medianPageMs = medianOf(times),
            pssStart = pssStart,
            pssAfterInit = pssAfterInit,
            pssAfterFirst = pssFirst,
            pssPeak = peak,
            pssAfterCloseOnly = null,
            pssAfterUnload = pssAfterUnload,
            perLangCerPct = perLang.mapValues { it.value.average() },
            perLangLineCerPct = perLangLine.mapValues { it.value.average() },
        )
    }

    private suspend fun runLodeBench(
        context: Context,
        pages: List<BenchPage>,
        diagOut: MutableList<LodePageDiag>,
        onProgress: (String) -> Unit,
        onPage: (Int) -> Unit = {},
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

        val diagLangs = setOf("en", "pt", "ru", "el")
        val seenDiagLangs = HashSet<String>()
        val times = ArrayList<Double>(pages.size)
        val perLang = LinkedHashMap<String, MutableList<Double>>()
        val perLangLine = LinkedHashMap<String, MutableList<Double>>()
        try {
            for ((i, page) in pages.withIndex()) {
                onPage(i)
                val bmp = decodeAssetBitmap(context, "bench_pages/${page.file}")
                val t0 = System.nanoTime()
                val parsed = try {
                    lode.recognizeWithDiag(bmp)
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
                        CerUtils.cer(page.groundTruth, parsed.lines.joinToString("")) * 100.0
                    )
                    perLangLine.getOrPut(page.lang) { ArrayList() }.add(
                        CerUtils.lineMatchedCer(page.groundTruth, parsed.lines) * 100.0
                    )
                }
                if (page.lang in diagLangs && seenDiagLangs.add(page.lang)) {
                    fun oneLine160(raw: String): String =
                        raw.replace(Regex("[\\r\\n\\t]+"), " ").trim().take(160)
                    diagOut.add(
                        LodePageDiag(
                            lang = page.lang,
                            file = page.file,
                            dirCounts = parsed.dirCounts,
                            lineCount = parsed.lines.size,
                            hypSnippet = oneLine160(parsed.lines.joinToString(" | ")),
                            gtSnippet = oneLine160(page.groundTruth),
                        )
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
            threadsLabel = "internal (not configurable)",
            initMs = initMs,
            firstPageMs = times.firstOrNull() ?: 0.0,
            medianPageMs = medianOf(times),
            pssStart = pssStart,
            pssAfterInit = pssAfterInit,
            pssAfterFirst = pssFirst,
            pssPeak = peak,
            pssAfterCloseOnly = null,
            pssAfterUnload = pssAfterUnload,
            perLangCerPct = perLang.mapValues { it.value.average() },
            perLangLineCerPct = perLangLine.mapValues { it.value.average() },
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
        paddleReady: Boolean,
        paddleNcnnReady: Boolean,
        indraReady: Boolean,
        appStartMem: MemSample,
        correctnessTotal: Int,
        macMatches: Int,
        linuxMatches: Int,
        hasMacHashes: Boolean,
        latinResults: List<ConfigResult>,
        jaResults: List<ConfigResult>,
        allowlistCompare: AllowlistCompareResult?,
        engines: List<EngineCompareRow>,
        xnnpackNote: String?,
        indraDiags: List<IndraPageDiag>,
        lodeDiags: List<LodePageDiag>,
        switchCloseAll: List<EngineSwitchStep>,
        switchKeepMlKit: List<EngineSwitchStep>,
        isolation: IsolationResult?,
        crashedSteps: Map<String, String>,
        failedSteps: Map<String, String>,
        ncnnWarnings: List<String>,
        abSuite: AbSuiteResult?,
    ): String = buildString {
        appendLine("## ScreenAI × Paddle ORT × Paddle NCNN × IndraOCR × ML Kit × LODE Android Bench Report (v4.2)")
        appendLine("- **Device:** ${device.formatLine()}")
        appendLine("- **CPU topology:** ${device.cpu.formatLine()}")
        appendLine("- **ScreenAI lib:** `$libVer` (`arm64-v8a`), CIPD `${manifest.cipdPackage}` @ `${manifest.cipdVersion}` (`${manifest.cipdInstance}`)")
        appendLine("- **Installed packs:** `base` (${"%.2f".format(Locale.US, manifest.base.totalBytes / 1048576.0)} MiB) + ${installed.sorted().joinToString(",").ifEmpty { "none" }} | Paddle ORT: ${if (paddleReady) "ready" else "missing"} | Paddle NCNN: ${if (paddleNcnnReady) "ready" else "missing"} | IndraOCR: ${if (indraReady) "ready" else "missing"}")
        appendLine("- **App start memory:** ${appStartMem.formatShort()}")
        appendLine("- **Run order:** ScreenAI (all) -> Paddle ORT (unbatched & batched) -> IndraOCR -> Paddle NCNN (unbatched & 2x parallel) -> ML Kit -> DSM-style -> LODE -> Engine-Switch -> `:ocr` isolation")
        appendLine("- **ORT/NCNN parity:** Paddle ORT & Paddle NCNN share identical C++ pre/post (`ppocr_common.cpp`, `detMaxSide=960`, `recHeight=48`). ORT runs both unbatched (1 line/run, parity with NCNN) and Lookitan-style batched (narrowest-first, <=16 lines, <=12000 cols). Both Paddle ORT and IndraOCR set `memory.enable_memory_arena_shrinkage = \"cpu:0\"` on every `session.run`.")
        if (xnnpackNote != null) {
            appendLine("- **XNNPACK EP note:** $xnnpackNote")
        }
        if (crashedSteps.isNotEmpty()) {
            appendLine()
            appendLine("### CRASHED Steps (skipped on Resume)")
            for ((k, v) in crashedSteps) {
                appendLine("- **CRASHED** `$k`: $v")
            }
        }
        if (failedSteps.isNotEmpty()) {
            appendLine()
            appendLine("### FAILED Steps (caught Java exception/OOM)")
            for ((k, v) in failedSteps) {
                appendLine("- **FAILED** `$k`: $v")
            }
        }
        if (ncnnWarnings.isNotEmpty()) {
            appendLine()
            appendLine("### NCNN Output Layout Warnings")
            for (w in ncnnWarnings.distinct().take(20)) {
                appendLine("- $w")
            }
        }
        if (hasMacHashes) {
            appendLine("- **Correctness (separate pass, $correctnessTotal pages):** `$linuxMatches/$correctnessTotal` byte-identical to `linux-arm64`, `$macMatches/$correctnessTotal` to `mac-arm64`")
        } else {
            appendLine("- **Correctness (separate pass, $correctnessTotal pages):** `$linuxMatches/$correctnessTotal` byte-identical to `linux-arm64`")
        }
        appendLine()

        appendLine("### Threads Used per Engine")
        for (e in engines) {
            appendLine("- **${e.engineName}:** ${e.threadsLabel}")
        }
        appendLine()

        val langs = listOf("en", "pt", "es", "fr", "de", "it", "pl", "ru", "uk", "el")
        appendLine("### Engine Comparison (10 European Pages: EN/PT/ES/FR/DE/IT/PL + RU/UK + EL, 50 ms PSS sampler)")
        appendLine("| Engine | Threads | Init ms | 1st ms | Median ms | Start | Init | 1st | Peak (NatHeap) | After Close Only | After Close+Purge | Residual vs app start |")
        appendLine("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for (e in engines) {
            val closeOnly = e.pssAfterCloseOnly?.let { String.format(Locale.US, "%.1f MB", it.pssMb()) } ?: "-"
            val residualMb = e.pssAfterUnload.pssMb() - appStartMem.pssMb()
            appendLine(
                String.format(
                    Locale.US,
                    "| %s | %s | %.0f | %.0f | %.0f | %.1f MB | %.1f MB | %.1f MB | %.1f MB (%.1f) | %s | %.1f MB | %+.1f MB |",
                    e.engineName, e.threadsLabel, e.initMs, e.firstPageMs, e.medianPageMs,
                    e.pssStart.pssMb(), e.pssAfterInit.pssMb(), e.pssAfterFirst.pssMb(),
                    e.pssPeak.pssMb(), e.pssPeak.nativeHeapMb(), closeOnly, e.pssAfterUnload.pssMb(), residualMb,
                )
            )
        }
        if (abSuite != null && abSuite.roundResults.isNotEmpty()) {
            appendLine()
            append(RuntimeAbRunner.formatSectionMarkdown(abSuite))
        }
        appendLine()
        val stagedEngines = engines.filter { it.stages != null }
        if (stagedEngines.isNotEmpty()) {
            appendLine("### Per-Stage Timing Breakdown (Median ms — Headline: Total ms & Compute = Inf + Post)")
            appendLine("| Engine | **Total ms** | **Compute ms** | Preprocess | Det Inf | Det Post | Rec Inf | Rec Post (`Copy` + `Dec`) | Lines / Cls / Steps(mean,max) |")
            appendLine("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
            for (e in stagedEngines) {
                val st = e.stages!!
                appendLine(
                    String.format(
                        Locale.US,
                        "| %s | **%.1f** | **%.1f** | %.1f | %.1f | %.1f | %.1f | %.1f (%.1f+%.1f) | %.0f / %d / %.0f,%d |",
                        e.engineName, e.medianPageMs, st.computeMs,
                        st.preMs, st.detInfMs, st.detPostMs, st.recInfMs,
                        st.recPostMs, st.recPostCopyMs, st.recPostDecodeMs,
                        st.medianLines, st.recClasses, st.recStepsMean, st.recStepsMax,
                    )
                )
            }
            appendLine()
        }

        appendLine("### Reading-Order CER (%) per Language (lower is better)")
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
        appendLine("### Line-Matched CER (%) per Language (order-independent, lower is better)")
        appendLine("| Engine | " + langs.joinToString(" | ") { it.uppercase(Locale.US) } + " |")
        appendLine("| --- | " + langs.joinToString(" | ") { "---:" } + " |")
        for (e in engines) {
            val cells = langs.map { l ->
                val v = e.perLangLineCerPct[l]
                if (v == null || v.isNaN()) "-" else String.format(Locale.US, "%.2f%%", v)
            }
            appendLine("| ${e.engineName} | " + cells.joinToString(" | ") + " |")
        }
        if (indraDiags.isNotEmpty()) {
            appendLine()
            appendLine("### IndraOCR Adaptive Re-read Diagnostics (3t pass)")
            appendLine("| Lang | Page | Adaptive Fired | Det Side (px) | Lines |")
            appendLine("| --- | --- | --- | ---: | ---: |")
            for (d in indraDiags) {
                appendLine("| ${d.lang.uppercase(Locale.US)} | `${d.file}` | ${if (d.adaptiveFired) "YES" else "no"} | ${d.adaptiveSide} | ${d.lineCount} |")
            }
        }
        if (lodeDiags.isNotEmpty()) {
            appendLine()
            appendLine("### LODE Parser Diagnostics (EN / PT / RU / EL)")
            for (d in lodeDiags) {
                val c0 = d.dirCounts[0] ?: 0
                val c2 = d.dirCounts[2] ?: 0
                val c3 = d.dirCounts[3] ?: 0
                val c4 = d.dirCounts[4] ?: 0
                appendLine("- **${d.lang.uppercase(Locale.US)}** (`${d.file}`): entries `dir0=$c0, dir2=$c2, dir3=$c3, dir4=$c4`, emitted lines=${d.lineCount}")
                appendLine("  - HYP[0..160]: `${d.hypSnippet}`")
                appendLine("  - GT [0..160]: `${d.gtSnippet}`")
            }
        }
        appendLine()

        if (allowlistCompare != null) {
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
        }

        if (switchCloseAll.isNotEmpty()) {
            appendLine()
            appendLine("### Engine-Switch Test (ScreenAI -> ML Kit -> Paddle ORT -> Indra -> Paddle NCNN -> ScreenAI, 2 euro pages each)")
            appendLine("#### Variant 1: Close & Purge Every Engine on Switch")
            appendLine("| Step | Before Load | Peak (50 ms) | After Close | After Purge |")
            appendLine("| --- | ---: | ---: | ---: | ---: |")
            for (s in switchCloseAll) {
                appendLine(
                    String.format(
                        Locale.US,
                        "| %s | %.1f MB | %.1f MB | %.1f MB | %.1f MB |",
                        s.stepLabel, s.pssBeforeLoad.pssMb(), s.pssPeak.pssMb(),
                        s.pssAfterClose.pssMb(), s.pssAfterPurge.pssMb(),
                    )
                )
            }
            if (switchKeepMlKit.isNotEmpty()) {
                appendLine()
                appendLine("#### Variant 2: ML Kit Left Open & Cached on Switch (DSM pattern)")
                appendLine("| Step | Before Load | Peak (50 ms) | After Close | After Purge |")
                appendLine("| --- | ---: | ---: | ---: | ---: |")
                for (s in switchKeepMlKit) {
                    appendLine(
                        String.format(
                            Locale.US,
                            "| %s | %.1f MB | %.1f MB | %.1f MB | %.1f MB |",
                            s.stepLabel, s.pssBeforeLoad.pssMb(), s.pssPeak.pssMb(),
                            s.pssAfterClose.pssMb(), s.pssAfterPurge.pssMb(),
                        )
                    )
                }
            }
        }
        appendLine()

        appendLine("### ScreenAI Latin Matrix (7 EU Latin pages: EN/PT/ES/FR/DE/IT/PL, PSS MB / NatHeap MB)")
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

        if (isolation != null) {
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
}
