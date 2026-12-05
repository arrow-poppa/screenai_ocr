// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

enum class BenchSection(val id: String, val label: String, val defaultEnabled: Boolean = true) {
    RUNTIME_AB("runtime_ab", "Runtime A/B (v4.2)"),
    SCREENAI("screenai", "ScreenAI"),
    PADDLE_ORT_UNBATCHED("paddle_ort_unbatched", "Paddle ORT unbatched"),
    PADDLE_ORT_BATCHED("paddle_ort_batched", "Paddle ORT batched"),
    XNNPACK("xnnpack", "XNNPACK (experimental, crashed on G96 in v4)", defaultEnabled = false),
    INDRA("indra", "Indra"),
    PADDLE_NCNN("paddle_ncnn", "Paddle NCNN"),
    NCNN_PARALLEL("ncnn_parallel", "NCNN 2-parallel"),
    MLKIT("mlkit", "ML Kit"),
    DSM("dsm", "DSM-style"),
    LODE("lode", "LODE"),
    ENGINE_SWITCH("engine_switch", "Engine-switch"),
    ISOLATION("isolation", ":ocr isolation"),
}

data class CheckpointState(
    val inProgress: Boolean,
    val currentStepId: String,
    val section: String,
    val engine: String,
    val threads: String,
    val pageIndex: Int,
    val completedStepIds: MutableSet<String>,
    val crashedSteps: MutableMap<String, String>,
) {
    fun markerSummary(): String = "$section / $engine ($threads, page $pageIndex)"
}

/**
 * Persistent checkpoint + partial Markdown results store in `filesDir`:
 * - `bench_progress.json`: written before every step and updated per page.
 * - `bench_partial.md`: appended after every completed step (or crashed/failed step).
 */
object BenchCheckpoint {
    private const val PROGRESS_FILE = "bench_progress.json"
    private const val PARTIAL_MD_FILE = "bench_partial.md"

    fun progressFile(context: Context): File = File(context.filesDir, PROGRESS_FILE)
    fun partialMdFile(context: Context): File = File(context.filesDir, PARTIAL_MD_FILE)

    fun hasPartialResults(context: Context): Boolean {
        val f = partialMdFile(context)
        return f.isFile && f.length() > 0L
    }

    fun readPartialResults(context: Context): String {
        val f = partialMdFile(context)
        return if (f.isFile) f.readText(Charsets.UTF_8) else ""
    }

    fun loadState(context: Context): CheckpointState? {
        val f = progressFile(context)
        if (!f.isFile) return null
        return try {
            val o = JSONObject(f.readText(Charsets.UTF_8))
            val completed = LinkedHashSet<String>()
            val cArr = o.optJSONArray("completedStepIds")
            if (cArr != null) {
                for (i in 0 until cArr.length()) completed.add(cArr.optString(i, ""))
            }
            val crashed = LinkedHashMap<String, String>()
            val crObj = o.optJSONObject("crashedSteps")
            if (crObj != null) {
                val keys = crObj.keys()
                while (keys.hasNext()) {
                    val k = keys.next()
                    crashed[k] = crObj.optString(k, "")
                }
            }
            CheckpointState(
                inProgress = o.optBoolean("inProgress", false),
                currentStepId = o.optString("currentStepId", ""),
                section = o.optString("section", ""),
                engine = o.optString("engine", ""),
                threads = o.optString("threads", ""),
                pageIndex = o.optInt("pageIndex", 0),
                completedStepIds = completed,
                crashedSteps = crashed,
            )
        } catch (_: Throwable) {
            null
        }
    }

    fun saveState(context: Context, state: CheckpointState) {
        val o = JSONObject().apply {
            put("inProgress", state.inProgress)
            put("currentStepId", state.currentStepId)
            put("section", state.section)
            put("engine", state.engine)
            put("threads", state.threads)
            put("pageIndex", state.pageIndex)
            put("completedStepIds", JSONArray(state.completedStepIds.toList()))
            val cr = JSONObject()
            for ((k, v) in state.crashedSteps) cr.put(k, v)
            put("crashedSteps", cr)
        }
        val f = progressFile(context)
        f.writeText(o.toString(2), Charsets.UTF_8)
    }

    fun startFreshRun(context: Context, headerMarkdown: String): CheckpointState {
        val state = CheckpointState(
            inProgress = true,
            currentStepId = "init",
            section = "Init",
            engine = "Setup",
            threads = "-",
            pageIndex = 0,
            completedStepIds = LinkedHashSet(),
            crashedSteps = LinkedHashMap(),
        )
        partialMdFile(context).writeText(headerMarkdown, Charsets.UTF_8)
        saveState(context, state)
        return state
    }

    fun prepareResume(context: Context): CheckpointState? {
        val prev = loadState(context) ?: return null
        if (prev.inProgress && prev.currentStepId.isNotEmpty() && prev.currentStepId != "init") {
            val exitInfo = CrashForensics.latestExitSummary(context)
            prev.crashedSteps[prev.currentStepId] = "${prev.markerSummary()} -> $exitInfo"
            appendPartial(
                context,
                "\n> **CRASHED (skipped on resume):** `${prev.currentStepId}` (${prev.markerSummary()}) — $exitInfo\n",
            )
        }
        val next = prev.copy(inProgress = true)
        saveState(context, next)
        return next
    }

    fun markStepProgress(
        context: Context,
        state: CheckpointState,
        stepId: String,
        section: String,
        engine: String,
        threads: String,
        pageIndex: Int,
    ): CheckpointState {
        val updated = state.copy(
            inProgress = true,
            currentStepId = stepId,
            section = section,
            engine = engine,
            threads = threads,
            pageIndex = pageIndex,
        )
        saveState(context, updated)
        return updated
    }

    fun markStepDone(
        context: Context,
        state: CheckpointState,
        stepId: String,
        stepMarkdown: String,
    ): CheckpointState {
        state.completedStepIds.add(stepId)
        appendPartial(context, stepMarkdown)
        saveState(context, state)
        return state
    }

    fun markFinished(context: Context, state: CheckpointState, finalMarkdown: String) {
        val done = state.copy(
            inProgress = false,
            currentStepId = "done",
            section = "Done",
            engine = "-",
            threads = "-",
            pageIndex = 0,
        )
        saveState(context, done)
        partialMdFile(context).writeText(finalMarkdown, Charsets.UTF_8)
    }

    fun appendPartial(context: Context, markdownChunk: String) {
        partialMdFile(context).appendText(markdownChunk, Charsets.UTF_8)
    }
}
