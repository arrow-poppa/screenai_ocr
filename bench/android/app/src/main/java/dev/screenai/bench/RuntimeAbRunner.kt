// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

import android.content.Context
import android.util.Log
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.util.Locale
import java.util.concurrent.Executors

data class AbPageSample(
    val pageFile: String,
    val lang: String,
    val totalMs: Double,
    val computeMs: Double,
    val preMs: Double,
    val detInfMs: Double,
    val detPostMs: Double,
    val recInfMs: Double,
    val recPostMs: Double,
    val recPostCopyMs: Double,
    val recPostDecodeMs: Double,
    val lineCount: Int,
    val recClasses: Int,
    val recStepsMean: Double,
    val recStepsMax: Int,
    val cerPct: Double,
    val lineCerPct: Double,
    val joinedText: String,
)

data class AbRoundRowResult(
    val rowId: Int,
    val round: Int,
    val label: String,
    val runtimeGroup: String, // "ORT" or "NCNN"
    val configNote: String,
    val samples: List<AbPageSample>,
    val pssStart: MemSample,
    val pssPeak: MemSample,
    val pssAfterCloseOnly: MemSample,
    val pssAfterPurge: MemSample,
)

data class AbSuiteResult(
    val roundResults: List<AbRoundRowResult>,
    val ortAffinityNote: String,
    val ncnnBigCpuCount: Int,
    val ncnnThreadIsolationNote: String,
    val textParityNotes: List<String>,
)

/**
 * Runtime A/B (v4.2): fair, tuned Paddle ORT vs Paddle NCNN comparison on the 10 European pages
 * (unbatched, identical C++ pre/post and stage buckets) across 2 reversed rounds (1->5, 5->1).
 */
object RuntimeAbRunner {
    private const val STEP_TAG = "BenchStep"

    data class AbRowSpec(
        val id: Int,
        val key: String,
        val label: String,
        val runtimeGroup: String,
    )

    val ROW_SPECS = listOf(
        AbRowSpec(1, "ort_2t_default", "1. ORT 2t default", "ORT"),
        AbRowSpec(2, "ort_2t_tuned", "2. ORT 2t tuned", "ORT"),
        AbRowSpec(3, "ncnn_2t_default", "3. NCNN 2t default", "NCNN"),
        AbRowSpec(4, "ncnn_big_cores", "4. NCNN big cores", "NCNN"),
        AbRowSpec(5, "ncnn_big_blocktime0", "5. NCNN big cores (blocktime=0)", "NCNN"),
    )

    suspend fun runSuite(
        context: Context,
        device: DeviceSummary,
        euroAll: List<BenchPage>,
        paddleReady: Boolean,
        paddleNcnnReady: Boolean,
        warningsOut: MutableList<String>,
        runGuarded: suspend (
            stepId: String,
            section: String,
            engine: String,
            threads: String,
            formatChunk: (AbRoundRowResult) -> String,
            block: suspend (onPage: (Int) -> Unit) -> AbRoundRowResult,
        ) -> AbRoundRowResult?,
        onProgress: (String) -> Unit,
    ): AbSuiteResult {
        val bigCores0 = device.cpu.bigCoreIndices()
        // ORT session.intra_op_thread_affinities uses 1-based CPU IDs; for 2 threads,
        // intra_op_num_threads - 1 = 1 helper thread group, pinned to all big cores (e.g. "7,8").
        val ortAffinityStr = if (bigCores0.isNotEmpty()) {
            bigCores0.joinToString(",") { (it + 1).toString() }
        } else {
            null
        }
        val ncnnBigCount = if (paddleNcnnReady) {
            runCatching { PpocrNative.nativeNcnnGetBigCpuCount() }.getOrDefault(2).coerceAtLeast(1)
        } else {
            0
        }

        val allRoundResults = ArrayList<AbRoundRowResult>(10)
        var ortAffinityNote = if (ortAffinityStr == null) {
            "skipped (cpu_capacity unreadable)"
        } else {
            "not run"
        }

        val schedule = listOf(
            1 to ROW_SPECS,
            2 to ROW_SPECS.reversed(),
        )

        for ((round, specs) in schedule) {
            for (spec in specs) {
                if (spec.runtimeGroup == "ORT" && !paddleReady) continue
                if (spec.runtimeGroup == "NCNN" && !paddleNcnnReady) continue

                val stepId = "ab_r${round}_${spec.key}"
                val threadsDesc = when (spec.id) {
                    1 -> "2t default"
                    2 -> "2t tuned (spin=0, directBuf, aff=${ortAffinityStr ?: "none"})"
                    3 -> "2t default"
                    4 -> "${ncnnBigCount}t powersave=2"
                    5 -> "${ncnnBigCount}t powersave=2, blocktime=0"
                    else -> "-"
                }

                val res = runGuarded(
                    stepId,
                    BenchSection.RUNTIME_AB.label,
                    "R$round ${spec.label}",
                    threadsDesc,
                    { r -> formatSingleRoundChunk(r) },
                ) { onPage ->
                    val r = when (spec.id) {
                        1 -> runOrtRow(
                            context = context,
                            round = round,
                            spec = spec,
                            pages = euroAll,
                            allowSpinning = true,
                            useDirectBuffer = false,
                            affinityConfig = null,
                            onProgress = onProgress,
                            onPage = onPage,
                        )
                        2 -> {
                            val pair = runOrtRowWithStatus(
                                context = context,
                                round = round,
                                spec = spec,
                                pages = euroAll,
                                allowSpinning = false,
                                useDirectBuffer = true,
                                affinityConfig = ortAffinityStr,
                                onProgress = onProgress,
                                onPage = onPage,
                            )
                            ortAffinityNote = pair.second
                            pair.first
                        }
                        3 -> runNcnnRow(
                            context = context,
                            round = round,
                            spec = spec,
                            pages = euroAll,
                            numThreads = 2,
                            useBigCoresPowersave = false,
                            openmpBlocktime = -1,
                            warningsOut = warningsOut,
                            onProgress = onProgress,
                            onPage = onPage,
                        )
                        4 -> runNcnnRow(
                            context = context,
                            round = round,
                            spec = spec,
                            pages = euroAll,
                            numThreads = ncnnBigCount,
                            useBigCoresPowersave = true,
                            openmpBlocktime = -1,
                            warningsOut = warningsOut,
                            onProgress = onProgress,
                            onPage = onPage,
                        )
                        5 -> runNcnnRow(
                            context = context,
                            round = round,
                            spec = spec,
                            pages = euroAll,
                            numThreads = ncnnBigCount,
                            useBigCoresPowersave = true,
                            openmpBlocktime = 0,
                            warningsOut = warningsOut,
                            onProgress = onProgress,
                            onPage = onPage,
                        )
                        else -> error("Unknown A/B row id ${spec.id}")
                    }
                    r
                }
                if (res != null) {
                    allRoundResults.add(res)
                }
            }
        }

        val parityNotes = checkTextParity(allRoundResults)
        return AbSuiteResult(
            roundResults = allRoundResults,
            ortAffinityNote = ortAffinityNote,
            ncnnBigCpuCount = ncnnBigCount,
            ncnnThreadIsolationNote = "NCNN big-core rows (4 & 5) run on a dedicated single-thread executor AND explicitly call ncnn::set_cpu_powersave(0) in finally before shutting down that thread.",
            textParityNotes = parityNotes,
        )
    }

    private suspend fun runOrtRow(
        context: Context,
        round: Int,
        spec: AbRowSpec,
        pages: List<BenchPage>,
        allowSpinning: Boolean,
        useDirectBuffer: Boolean,
        affinityConfig: String?,
        onProgress: (String) -> Unit,
        onPage: (Int) -> Unit,
    ): AbRoundRowResult = runOrtRowWithStatus(
        context, round, spec, pages, allowSpinning, useDirectBuffer, affinityConfig, onProgress, onPage
    ).first

    private suspend fun runOrtRowWithStatus(
        context: Context,
        round: Int,
        spec: AbRowSpec,
        pages: List<BenchPage>,
        allowSpinning: Boolean,
        useDirectBuffer: Boolean,
        affinityConfig: String?,
        onProgress: (String) -> Unit,
        onPage: (Int) -> Unit,
    ): Pair<AbRoundRowResult, String> {
        System.gc()
        delay(150)
        val pssStart = MemoryMetrics.sampleSelf()

        val engine = PaddleOnnxEngine(
            context = context,
            intraOpThreads = 2,
            batched = false,
            useXnnpack = false,
            allowSpinning = allowSpinning,
            useDirectBuffer = useDirectBuffer,
            affinityConfig = affinityConfig,
        )
        engine.initForScript(pages.firstOrNull()?.script ?: "Latn")
        var peak = MemoryMetrics.sampleSelf()
        val sampler = CoroutineScope(Dispatchers.Default).launch {
            while (isActive) {
                val s = MemoryMetrics.sampleSelf()
                if (s.totalPssKb > peak.totalPssKb) peak = s
                delay(50)
            }
        }

        val samples = ArrayList<AbPageSample>(pages.size)
        try {
            for ((i, page) in pages.withIndex()) {
                onPage(i)
                val bmp = BenchRunner.decodeAssetBitmap(context, "bench_pages/${page.file}")
                val res = try {
                    engine.recognizeTimed(bmp, page.script)
                } finally {
                    bmp.recycle()
                }
                val s = MemoryMetrics.sampleSelf()
                if (s.totalPssKb > peak.totalPssKb) peak = s

                val joined = res.lines.joinToString("")
                val cerPct = if (page.groundTruth.isNotEmpty()) CerUtils.cer(page.groundTruth, joined) * 100.0 else Double.NaN
                val lineCerPct = if (page.groundTruth.isNotEmpty()) CerUtils.lineMatchedCer(page.groundTruth, res.lines) * 100.0 else Double.NaN
                samples.add(
                    AbPageSample(
                        pageFile = page.file,
                        lang = page.lang,
                        totalMs = res.totalMs,
                        computeMs = res.computeMs,
                        preMs = res.preMs,
                        detInfMs = res.detInfMs,
                        detPostMs = res.detPostMs,
                        recInfMs = res.recInfMs,
                        recPostMs = res.recPostMs,
                        recPostCopyMs = res.recPostCopyMs,
                        recPostDecodeMs = res.recPostDecodeMs,
                        lineCount = res.lines.size,
                        recClasses = res.recClasses,
                        recStepsMean = res.recStepsMean,
                        recStepsMax = res.recStepsMax,
                        cerPct = cerPct,
                        lineCerPct = lineCerPct,
                        joinedText = joined,
                    )
                )
                Log.i(
                    STEP_TAG,
                    String.format(
                        Locale.US,
                        "AB R%d %s [%s]: tot=%.1f cmp=%.1f pre=%.1f det=%.1f+%.1f rec=%.1f+(copy=%.1f+dec=%.1f) lines=%d cls=%d stepsMean=%.1f stepsMax=%d",
                        round, spec.label, page.file, res.totalMs, res.computeMs, res.preMs,
                        res.detInfMs, res.detPostMs, res.recInfMs, res.recPostCopyMs, res.recPostDecodeMs,
                        res.lines.size, res.recClasses, res.recStepsMean, res.recStepsMax,
                    )
                )
                onProgress("A/B R$round ${spec.label}: ${i + 1}/${pages.size} (tot ${"%.0f".format(Locale.US, res.totalMs)} ms)")
            }
        } finally {
            sampler.cancel()
        }

        val affStatus = engine.affinityStatus
        engine.closeSessionsOnly()
        System.gc()
        delay(150)
        val pssAfterCloseOnly = MemoryMetrics.sampleSelf()

        ScreenAiNative.nativeMalloptPurge()
        System.gc()
        delay(150)
        val pssAfterPurge = MemoryMetrics.sampleSelf()

        val note = if (allowSpinning && !useDirectBuffer) {
            "2t default (v4.1)"
        } else {
            "2t spin=0, directBuf, affinity=$affStatus"
        }
        return AbRoundRowResult(
            rowId = spec.id,
            round = round,
            label = spec.label,
            runtimeGroup = spec.runtimeGroup,
            configNote = note,
            samples = samples,
            pssStart = pssStart,
            pssPeak = peak,
            pssAfterCloseOnly = pssAfterCloseOnly,
            pssAfterPurge = pssAfterPurge,
        ) to affStatus
    }

    private suspend fun runNcnnRow(
        context: Context,
        round: Int,
        spec: AbRowSpec,
        pages: List<BenchPage>,
        numThreads: Int,
        useBigCoresPowersave: Boolean,
        openmpBlocktime: Int,
        warningsOut: MutableList<String>,
        onProgress: (String) -> Unit,
        onPage: (Int) -> Unit,
    ): AbRoundRowResult {
        System.gc()
        delay(150)
        val pssStart = MemoryMetrics.sampleSelf()

        var peak = pssStart
        val sampler = CoroutineScope(Dispatchers.Default).launch {
            while (isActive) {
                val s = MemoryMetrics.sampleSelf()
                if (s.totalPssKb > peak.totalPssKb) peak = s
                delay(50)
            }
        }

        val samples = ArrayList<AbPageSample>(pages.size)
        val engine = PaddleNcnnEngine(
            context = context,
            numThreads = numThreads,
            parallelExtractors = 1,
            openmpBlocktime = openmpBlocktime,
        )

        // For NCNN big-core rows (4 & 5), run on a dedicated thread AND restore set_cpu_powersave(0)
        // in finally so Kotlin coroutine worker threads never inherit altered CPU affinity.
        val dedicatedExec = if (useBigCoresPowersave) Executors.newSingleThreadExecutor { r ->
            Thread(r, "ncnn-ab-bigcore").apply { isDaemon = true }
        } else null

        fun <T> runOnWorker(block: () -> T): T {
            return if (dedicatedExec != null) {
                dedicatedExec.submit(block).get()
            } else {
                block()
            }
        }

        try {
            if (useBigCoresPowersave) {
                runOnWorker { PpocrNative.nativeNcnnSetPowersave(2) }
            }
            runOnWorker { engine.initForScript(pages.firstOrNull()?.script ?: "Latn") }
            val afterInit = MemoryMetrics.sampleSelf()
            if (afterInit.totalPssKb > peak.totalPssKb) peak = afterInit

            for ((i, page) in pages.withIndex()) {
                onPage(i)
                val bmp = BenchRunner.decodeAssetBitmap(context, "bench_pages/${page.file}")
                val res = try {
                    runOnWorker { engine.recognizeTimed(bmp, page.script) }
                } finally {
                    bmp.recycle()
                }
                if (res.warning != null) {
                    warningsOut.add("AB R$round ${spec.label} [${page.file}]: ${res.warning}")
                }
                val s = MemoryMetrics.sampleSelf()
                if (s.totalPssKb > peak.totalPssKb) peak = s

                val joined = res.lines.joinToString("")
                val cerPct = if (page.groundTruth.isNotEmpty()) CerUtils.cer(page.groundTruth, joined) * 100.0 else Double.NaN
                val lineCerPct = if (page.groundTruth.isNotEmpty()) CerUtils.lineMatchedCer(page.groundTruth, res.lines) * 100.0 else Double.NaN
                samples.add(
                    AbPageSample(
                        pageFile = page.file,
                        lang = page.lang,
                        totalMs = res.totalMs,
                        computeMs = res.computeMs,
                        preMs = res.preMs,
                        detInfMs = res.detInfMs,
                        detPostMs = res.detPostMs,
                        recInfMs = res.recInfMs,
                        recPostMs = res.recPostMs,
                        recPostCopyMs = res.recPostCopyMs,
                        recPostDecodeMs = res.recPostDecodeMs,
                        lineCount = res.lines.size,
                        recClasses = res.recClasses,
                        recStepsMean = res.recStepsMean,
                        recStepsMax = res.recStepsMax,
                        cerPct = cerPct,
                        lineCerPct = lineCerPct,
                        joinedText = joined,
                    )
                )
                Log.i(
                    STEP_TAG,
                    String.format(
                        Locale.US,
                        "AB R%d %s [%s]: tot=%.1f cmp=%.1f pre=%.1f det=%.1f+%.1f rec=%.1f+(copy=%.1f+dec=%.1f) lines=%d cls=%d stepsMean=%.1f stepsMax=%d",
                        round, spec.label, page.file, res.totalMs, res.computeMs, res.preMs,
                        res.detInfMs, res.detPostMs, res.recInfMs, res.recPostCopyMs, res.recPostDecodeMs,
                        res.lines.size, res.recClasses, res.recStepsMean, res.recStepsMax,
                    )
                )
                onProgress("A/B R$round ${spec.label}: ${i + 1}/${pages.size} (tot ${"%.0f".format(Locale.US, res.totalMs)} ms)")
            }
        } finally {
            sampler.cancel()
            try {
                runOnWorker { engine.closeSessionsOnly() }
            } finally {
                if (useBigCoresPowersave) {
                    runCatching { runOnWorker { PpocrNative.nativeNcnnSetPowersave(0) } }
                }
                dedicatedExec?.shutdownNow()
            }
        }

        System.gc()
        delay(150)
        val pssAfterCloseOnly = MemoryMetrics.sampleSelf()

        ScreenAiNative.nativeMalloptPurge()
        System.gc()
        delay(150)
        val pssAfterPurge = MemoryMetrics.sampleSelf()

        val note = when (spec.id) {
            3 -> "2t default (v4.1)"
            4 -> "${numThreads}t powersave=2 (big cores)"
            5 -> "${numThreads}t powersave=2, openmp_blocktime=0"
            else -> "${numThreads}t"
        }
        return AbRoundRowResult(
            rowId = spec.id,
            round = round,
            label = spec.label,
            runtimeGroup = spec.runtimeGroup,
            configNote = note,
            samples = samples,
            pssStart = pssStart,
            pssPeak = peak,
            pssAfterCloseOnly = pssAfterCloseOnly,
            pssAfterPurge = pssAfterPurge,
        )
    }

    private fun checkTextParity(results: List<AbRoundRowResult>): List<String> {
        val notes = ArrayList<String>()
        for (group in listOf("ORT", "NCNN")) {
            val groupRows = results.filter { it.runtimeGroup == group && it.samples.isNotEmpty() }
            if (groupRows.size < 2) continue
            val baseline = groupRows.first()
            val baseByPage = baseline.samples.associateBy { it.pageFile }
            val diffs = ArrayList<String>()
            for (other in groupRows.drop(1)) {
                for (s in other.samples) {
                    val b = baseByPage[s.pageFile] ?: continue
                    if (s.joinedText != b.joinedText) {
                        diffs.add("R${other.round} ${other.label} vs R${baseline.round} ${baseline.label} on `${s.pageFile}` (len ${s.joinedText.length} vs ${b.joinedText.length})")
                    }
                }
            }
            if (diffs.isEmpty()) {
                notes.add("**$group text parity:** IDENTICAL across all ${groupRows.size} variant/round runs (${baseByPage.size}/${baseByPage.size} pages)")
            } else {
                notes.add("**$group text parity DIFFERENCE (${diffs.size}):** ${diffs.take(5).joinToString("; ")}")
            }
        }
        return notes
    }

    private fun median(vals: List<Double>): Double {
        if (vals.isEmpty()) return 0.0
        val s = vals.sorted()
        return if (s.size % 2 == 1) s[s.size / 2] else (s[s.size / 2 - 1] + s[s.size / 2]) / 2.0
    }

    private fun formatSingleRoundChunk(r: AbRoundRowResult): String {
        val totMed = median(r.samples.map { it.totalMs })
        val cmpMed = median(r.samples.map { it.computeMs })
        val copyMed = median(r.samples.map { it.recPostCopyMs })
        val decMed = median(r.samples.map { it.recPostDecodeMs })
        return String.format(
            Locale.US,
            "- **A/B R%d %s** (%s): **Total=%.1f ms**, Compute=%.1f ms | recPost copy=%.1f + dec=%.1f ms | PSS peak=%.1f close=%.1f purge=%.1f MB\n",
            r.round, r.label, r.configNote, totMed, cmpMed, copyMed, decMed,
            r.pssPeak.pssMb(), r.pssAfterCloseOnly.pssMb(), r.pssAfterPurge.pssMb(),
        )
    }

    fun formatSectionMarkdown(suite: AbSuiteResult): String = buildString {
        if (suite.roundResults.isEmpty()) return@buildString
        appendLine("### Runtime A/B (v4.2) — Fair, Tuned Paddle ORT vs Paddle NCNN (10 Euro Pages, Unbatched, 2 Reversed Rounds)")
        appendLine("- **Round order:** Round 1 (`1 -> 2 -> 3 -> 4 -> 5`), Round 2 (`5 -> 4 -> 3 -> 2 -> 1`)")
        appendLine("- **Unified stages:** `Pre` = crop+resize+norm+input tensor/Mat copy; `Det Inf` / `Rec Inf` = `session.run` / `ex.extract` ONLY; `Det Post` = output copy+DB; `Rec Post` = `RecCopy` + `RecDec`; **Compute = Inf + Post** (`Total - Pre`).")
        appendLine("- **ORT big-core affinity (`session.intra_op_thread_affinities`):** `${suite.ortAffinityNote}`")
        appendLine("- **NCNN `get_big_cpu_count()`:** `${suite.ncnnBigCpuCount}`")
        appendLine("- **NCNN thread-affinity safety:** ${suite.ncnnThreadIsolationNote}")
        for (p in suite.textParityNotes) {
            appendLine("- $p")
        }
        appendLine()

        fun appendRowsTable(title: String, rows: List<Triple<String, List<AbPageSample>, AbRoundRowResult>>) {
            appendLine("#### $title")
            appendLine("| Row | **Total ms** (min–max) | **Compute ms** | Pre | Det Inf | Det Post | Rec Inf | Rec Post (`Copy` + `Dec`) | Lines / Cls / Steps(mean,max) | Read CER | Line CER | Peak / Close / Purge MB |")
            appendLine("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |")
            for ((name, samples, memRef) in rows) {
                if (samples.isEmpty()) continue
                val totMed = median(samples.map { it.totalMs })
                val totMin = samples.minOf { it.totalMs }
                val totMax = samples.maxOf { it.totalMs }
                val cmpMed = median(samples.map { it.computeMs })
                val preMed = median(samples.map { it.preMs })
                val detInfMed = median(samples.map { it.detInfMs })
                val detPostMed = median(samples.map { it.detPostMs })
                val recInfMed = median(samples.map { it.recInfMs })
                val recPostMed = median(samples.map { it.recPostMs })
                val copyMed = median(samples.map { it.recPostCopyMs })
                val decMed = median(samples.map { it.recPostDecodeMs })
                val linesMed = median(samples.map { it.lineCount.toDouble() })
                val cls = samples.maxOfOrNull { it.recClasses } ?: 0
                val stMean = median(samples.map { it.recStepsMean })
                val stMax = samples.maxOfOrNull { it.recStepsMax } ?: 0
                val readCer = samples.map { it.cerPct }.filter { !it.isNaN() }.average()
                val lineCer = samples.map { it.lineCerPct }.filter { !it.isNaN() }.average()
                appendLine(
                    String.format(
                        Locale.US,
                        "| %s | **%.1f** (%.0f–%.0f) | **%.1f** | %.1f | %.1f | %.1f | %.1f | %.1f (%.1f+%.1f) | %.0f / %d / %.0f,%d | %.2f%% | %.2f%% | %.1f / %.1f / %.1f |",
                        name, totMed, totMin, totMax, cmpMed, preMed, detInfMed, detPostMed, recInfMed,
                        recPostMed, copyMed, decMed, linesMed, cls, stMean, stMax, readCer, lineCer,
                        memRef.pssPeak.pssMb(), memRef.pssAfterCloseOnly.pssMb(), memRef.pssAfterPurge.pssMb(),
                    )
                )
            }
            appendLine()
        }

        // Combined (all rounds merged per rowId)
        val combinedRows = ROW_SPECS.mapNotNull { spec ->
            val matching = suite.roundResults.filter { it.rowId == spec.id }
            if (matching.isEmpty()) null else {
                val merged = matching.flatMap { it.samples }
                val worstMem = matching.maxBy { it.pssPeak.totalPssKb }
                Triple(spec.label, merged, worstMem)
            }
        }
        appendRowsTable("Combined (Round 1 + Round 2, 20 page runs per row)", combinedRows)

        // Round 1
        val r1Rows = suite.roundResults.filter { it.round == 1 }.sortedBy { it.rowId }
            .map { Triple("R1 ${it.label}", it.samples, it) }
        if (r1Rows.isNotEmpty()) appendRowsTable("Round 1 (Order 1 -> 5)", r1Rows)

        // Round 2
        val r2Rows = suite.roundResults.filter { it.round == 2 }.sortedByDescending { it.rowId }
            .map { Triple("R2 ${it.label}", it.samples, it) }
        if (r2Rows.isNotEmpty()) appendRowsTable("Round 2 (Order 5 -> 1)", r2Rows)
    }
}
