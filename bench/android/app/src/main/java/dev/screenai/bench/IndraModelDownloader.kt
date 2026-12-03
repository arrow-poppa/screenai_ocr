// SPDX-License-Identifier: MPL-2.0
// Ported from the owner's Lookitan models.rs; IndraOCR weights are downloaded at runtime only
// after the user accepts the modified AI Pubs Open RAIL-M licence, never bundled in the APK.
package dev.screenai.bench

import android.content.Context
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

data class IndraModelFile(
    val repo: String,
    val revision: String,
    val fileName: String,
    val expectedSha256: String,
    val expectedBytes: Long,
) {
    fun url(): String = "https://huggingface.co/$repo/resolve/$revision/$fileName"
}

data class IndraDownloadSummary(
    val fileCount: Int,
    val totalBytes: Long,
    val elapsedMs: Long,
)

object IndraModelDownloader {
    private const val TAG = "IndraDownload"
    private const val DIR_NAME = "indra_models"
    private const val MAX_ATTEMPTS = 5
    private const val REPO = "datalab-to/indra-ocr"
    private const val REV = "bd02167fdf2005a19962cc15188f8496a2c87d3b"

    val SPECS: List<IndraModelFile> = listOf(
        IndraModelFile(
            repo = REPO,
            revision = REV,
            fileName = "det.onnx",
            expectedSha256 = "f2bd4cba23e9c328cf7ec824634e423e191a2c6aacbbf35c62bd79dd70f62f59",
            expectedBytes = 389948L,
        ),
        IndraModelFile(
            repo = REPO,
            revision = REV,
            fileName = "rec.onnx",
            expectedSha256 = "475972a2710be4a3cbfeb2bc7f3624ffd563de07de42476fc7a290d4e1ece484",
            expectedBytes = 5042161L,
        ),
        IndraModelFile(
            repo = REPO,
            revision = REV,
            fileName = "meta.json",
            expectedSha256 = "4ce4c94b46f5d644033c02e718322014ff4081270f385038c571912b56696339",
            expectedBytes = 211869L,
        ),
        IndraModelFile(
            repo = REPO,
            revision = REV,
            fileName = "LICENSE",
            expectedSha256 = "50c88a018a7ee322e89f6b09401b237beb0cd331685879405b3db48993950a5f",
            expectedBytes = 14750L,
        ),
    )

    private val hex40 = Regex("^[0-9a-f]{40}$")
    private val hex64 = Regex("^[0-9a-f]{64}$")

    init {
        validateSpecs()
    }

    fun validateSpecs() {
        for (s in SPECS) {
            require(hex40.matches(s.revision)) {
                "Invalid Indra revision for ${s.fileName}: '${s.revision}' (expected 40 lowercase hex chars)"
            }
            require(hex64.matches(s.expectedSha256)) {
                "Invalid Indra sha256 for ${s.fileName}: '${s.expectedSha256}' (expected 64 lowercase hex chars)"
            }
        }
    }

    fun modelsDir(context: Context): File = File(context.filesDir, DIR_NAME)

    fun fileFor(context: Context, fileName: String): File = File(modelsDir(context), fileName)

    fun areModelsPresent(context: Context): Boolean {
        val root = modelsDir(context)
        return SPECS.all { spec ->
            val f = File(root, spec.fileName)
            f.isFile && f.length() == spec.expectedBytes
        }
    }

    fun deleteModels(context: Context): Boolean {
        val root = modelsDir(context)
        return !root.exists() || root.deleteRecursively()
    }

    private class HttpFailure(
        val code: Int,
        val host: String,
        val fileName: String,
        val bodySnippet: String,
        val retryAfterSec: Long?,
    ) : IOException("HTTP $code host=$host file=$fileName body=$bodySnippet")

    fun downloadAll(
        context: Context,
        onProgress: (String) -> Unit,
    ): IndraDownloadSummary {
        validateSpecs()
        val t0 = System.nanoTime()
        val root = modelsDir(context)
        root.mkdirs()

        var totalBytes = 0L
        SPECS.forEachIndexed { idx, spec ->
            val target = File(root, spec.fileName)
            if (target.isFile && target.length() == spec.expectedBytes && sha256File(target) == spec.expectedSha256) {
                onProgress("[${idx + 1}/${SPECS.size}] Indra cached OK: ${spec.fileName}")
                totalBytes += target.length()
                return@forEachIndexed
            }
            onProgress("[${idx + 1}/${SPECS.size}] Downloading Indra ${spec.fileName}...")
            val tmp = File(root, "${spec.fileName}.tmp")
            val written = downloadWithRetries(spec, tmp, onProgress)
            if (!tmp.renameTo(target)) {
                tmp.copyTo(target, overwrite = true)
                tmp.delete()
            }
            totalBytes += written
        }

        val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
        return IndraDownloadSummary(SPECS.size, totalBytes, elapsedMs)
    }

    private fun downloadWithRetries(
        spec: IndraModelFile,
        tmp: File,
        onProgress: (String) -> Unit,
    ): Long {
        var lastError: Throwable? = null
        for (attempt in 1..MAX_ATTEMPTS) {
            try {
                val digest = MessageDigest.getInstance("SHA-256")
                var written = 0L
                downloadFollowingRedirects(spec.url(), spec.fileName) { conn ->
                    conn.inputStream.use { ins ->
                        FileOutputStream(tmp).use { fos ->
                            val buf = ByteArray(32 * 1024)
                            while (true) {
                                val n = ins.read(buf)
                                if (n <= 0) break
                                fos.write(buf, 0, n)
                                digest.update(buf, 0, n)
                                written += n
                            }
                        }
                    }
                }
                if (written != spec.expectedBytes) {
                    tmp.delete()
                    throw IOException("Size mismatch file=${spec.fileName} expected=${spec.expectedBytes} got=$written")
                }
                val actualSha = digest.digest().joinToString("") { "%02x".format(it) }
                if (actualSha != spec.expectedSha256) {
                    tmp.delete()
                    throw IOException("SHA-256 mismatch file=${spec.fileName} expected=${spec.expectedSha256} got=$actualSha")
                }
                return written
            } catch (e: HttpFailure) {
                tmp.delete()
                lastError = e
                val retryable = e.code == 408 || e.code == 429 || e.code in 500..599
                if (!retryable || attempt == MAX_ATTEMPTS) throw e
                val backoffMs = (e.retryAfterSec?.times(1000L)) ?: (1000L shl (attempt - 1))
                onProgress("Retry $attempt/${MAX_ATTEMPTS - 1} for ${spec.fileName} after HTTP ${e.code} (${backoffMs} ms)...")
                Thread.sleep(backoffMs.coerceIn(500L, 30_000L))
            } catch (e: IOException) {
                tmp.delete()
                lastError = e
                if (attempt == MAX_ATTEMPTS) throw e
                val backoffMs = 1000L shl (attempt - 1)
                onProgress("Retry $attempt/${MAX_ATTEMPTS - 1} for ${spec.fileName} after IO error (${backoffMs} ms)...")
                Thread.sleep(backoffMs.coerceIn(500L, 30_000L))
            }
        }
        throw lastError ?: IOException("Download failed for ${spec.fileName}")
    }

    private fun downloadFollowingRedirects(
        initialUrl: String,
        fileName: String,
        block: (HttpURLConnection) -> Unit,
    ) {
        var current = initialUrl
        for (hop in 0..8) {
            val parsed = URL(current)
            val host = parsed.host ?: "unknown"
            val conn = (parsed.openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = 30_000
                readTimeout = 60_000
                setRequestProperty("User-Agent", "screenai-bench-apk/1.0")
            }
            try {
                val code = conn.responseCode
                Log.d(TAG, "hop=$hop code=$code host=$host file=$fileName")
                if (code in 301..308) {
                    val loc = conn.getHeaderField("Location")
                        ?: throw HttpFailure(code, host, fileName, "(redirect without Location)", null)
                    current = URL(parsed, loc).toString()
                    continue
                }
                if (code !in 200..299) {
                    val errText = try {
                        conn.errorStream?.bufferedReader()?.use { it.readText() } ?: ""
                    } catch (_: Throwable) {
                        ""
                    }
                    val snippet = errText.replace('\n', ' ').replace('\r', ' ').trim().take(200)
                    val retryAfter = conn.getHeaderField("Retry-After")?.trim()?.toLongOrNull()
                    throw HttpFailure(code, host, fileName, snippet.ifEmpty { "(empty body)" }, retryAfter)
                }
                block(conn)
                return
            } finally {
                conn.disconnect()
            }
        }
        throw IOException("Too many redirects host=${URL(current).host} file=$fileName")
    }

    private fun sha256File(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { ins ->
            val buf = ByteArray(16 * 1024)
            while (true) {
                val n = ins.read(buf)
                if (n <= 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }
}
