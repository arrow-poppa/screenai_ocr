// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

data class PaddleModelFile(
    val key: String,
    val repo: String,
    val revision: String,
    val fileName: String,
    val expectedSha256: String,
    val expectedBytes: Long?,
) {
    fun url(): String = "https://huggingface.co/$repo/resolve/$revision/$fileName"
    fun relPath(): String = "$key/$fileName"
}

data class PaddleDownloadSummary(
    val fileCount: Int,
    val totalBytes: Long,
    val elapsedMs: Long,
)

/**
 * Runtime downloader for official Apache-2.0 PaddlePaddle PP-OCR ONNX models on Hugging Face.
 * Every revision and SHA-256 is pinned; models are stored only in app-private storage.
 */
object PaddleModelDownloader {
    private const val DIR_NAME = "paddle_models"

    val SPECS: List<PaddleModelFile> = listOf(
        PaddleModelFile(
            key = "det",
            repo = "PaddlePaddle/PP-OCRv6_tiny_det_onnx",
            revision = "2ba1506c0380b8f0b03dd142459aac66d4421f6c",
            fileName = "inference.onnx",
            expectedSha256 = "193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8",
            expectedBytes = 1780590L,
        ),
        PaddleModelFile(
            key = "det",
            repo = "PaddlePaddle/PP-OCRv6_tiny_det_onnx",
            revision = "2ba1506c0380b8f0b03dd142459aac66d4421f6c",
            fileName = "inference.yml",
            expectedSha256 = "3ac018be6f97499a08faa3bbdeb33640968d9307f6736d152902747a9f259593",
            expectedBytes = null,
        ),
        PaddleModelFile(
            key = "latn",
            repo = "PaddlePaddle/PP-OCRv6_tiny_rec_onnx",
            revision = "2612ab37152ae0a677521bae4e1e3d4fb4cf7c30",
            fileName = "inference.onnx",
            expectedSha256 = "9ef676d6ed3c88256a2d92c640c44f25b0c40947e111b14b8be8f594091563e6",
            expectedBytes = 4462639L,
        ),
        PaddleModelFile(
            key = "latn",
            repo = "PaddlePaddle/PP-OCRv6_tiny_rec_onnx",
            revision = "2612ab37152ae0a677521bae4e1e3d4fb4cf7c30",
            fileName = "inference.yml",
            expectedSha256 = "66170210bad538e83fff3c4a3867e547d6bf20b50d64b20347c4b913f3034ea1",
            expectedBytes = null,
        ),
        PaddleModelFile(
            key = "cyrl",
            repo = "PaddlePaddle/cyrillic_PP-OCRv5_mobile_rec_onnx",
            revision = "2cef88145434beb8afa9dd82d7799eb1ad7b29",
            fileName = "inference.onnx",
            expectedSha256 = "5371ee1ddaa7983cc62d0818d99e982b6804638c85e4f960d59a574094e172e5",
            expectedBytes = 8048799L,
        ),
        PaddleModelFile(
            key = "cyrl",
            repo = "PaddlePaddle/cyrillic_PP-OCRv5_mobile_rec_onnx",
            revision = "2cef88145434beb8afa9dd82d7799eb1ad7b29",
            fileName = "inference.yml",
            expectedSha256 = "5c76cc91fa98410178a09f498db10050d0ec1634a660053d3005ab7be581f501",
            expectedBytes = null,
        ),
        PaddleModelFile(
            key = "grek",
            repo = "PaddlePaddle/el_PP-OCRv5_mobile_rec_onnx",
            revision = "8152b89d2ee0e1d4c92decab75fe75e5e3d836b6",
            fileName = "inference.onnx",
            expectedSha256 = "2acf17fcaea2bc81b878e311e6263b8885f48bb03796f75f9f30ed3242bbaa6d",
            expectedBytes = 7808735L,
        ),
        PaddleModelFile(
            key = "grek",
            repo = "PaddlePaddle/el_PP-OCRv5_mobile_rec_onnx",
            revision = "8152b89d2ee0e1d4c92decab75fe75e5e3d836b6",
            fileName = "inference.yml",
            expectedSha256 = "17d85b2fe2d2f24cd4ab07bcbc33e0c126859b956ced36e281dc65e2d0c1f0bf",
            expectedBytes = null,
        ),
    )

    fun modelsDir(context: Context): File = File(context.filesDir, DIR_NAME)

    fun fileFor(context: Context, key: String, fileName: String): File =
        File(modelsDir(context), "$key/$fileName")

    fun areModelsPresent(context: Context): Boolean {
        val root = modelsDir(context)
        return SPECS.all { spec ->
            val f = File(root, spec.relPath())
            f.isFile && f.length() > 0L && (spec.expectedBytes == null || f.length() == spec.expectedBytes)
        }
    }

    fun deleteModels(context: Context): Boolean {
        val root = modelsDir(context)
        return !root.exists() || root.deleteRecursively()
    }

    fun downloadAll(
        context: Context,
        onProgress: (String) -> Unit,
    ): PaddleDownloadSummary {
        val t0 = System.nanoTime()
        val root = modelsDir(context)
        root.mkdirs()

        var totalBytes = 0L
        SPECS.forEachIndexed { idx, spec ->
            val target = File(root, spec.relPath())
            if (target.isFile && sha256File(target) == spec.expectedSha256) {
                onProgress("[${idx + 1}/${SPECS.size}] Paddle cached OK: ${spec.relPath()}")
                totalBytes += target.length()
                return@forEachIndexed
            }

            onProgress("[${idx + 1}/${SPECS.size}] Downloading Paddle ${spec.relPath()}...")
            target.parentFile?.mkdirs()
            val tmp = File(target.parentFile, "${target.name}.tmp")
            val digest = MessageDigest.getInstance("SHA-256")
            var written = 0L

            downloadWithRedirects(spec.url()) { conn ->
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

            if (spec.expectedBytes != null && written != spec.expectedBytes) {
                tmp.delete()
                throw IOException("Size mismatch for ${spec.relPath()}: expected ${spec.expectedBytes}, got $written")
            }
            val actualSha = digest.digest().joinToString("") { "%02x".format(it) }
            if (actualSha != spec.expectedSha256) {
                tmp.delete()
                throw IOException("SHA-256 mismatch for ${spec.relPath()}: expected ${spec.expectedSha256}, got $actualSha")
            }
            if (!tmp.renameTo(target)) {
                tmp.copyTo(target, overwrite = true)
                tmp.delete()
            }
            totalBytes += written
        }

        val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
        return PaddleDownloadSummary(SPECS.size, totalBytes, elapsedMs)
    }

    private fun downloadWithRedirects(initialUrl: String, block: (HttpURLConnection) -> Unit) {
        var current = initialUrl
        for (hop in 0..8) {
            val conn = (URL(current).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = 30_000
                readTimeout = 60_000
                setRequestProperty("User-Agent", "screenai-bench-apk/1.0")
            }
            try {
                val code = conn.responseCode
                if (code in 301..308) {
                    val loc = conn.getHeaderField("Location")
                        ?: throw IOException("HTTP $code without Location for $current")
                    current = URL(URL(current), loc).toString()
                    continue
                }
                if (code !in 200..299) {
                    throw IOException("HTTP $code downloading $current")
                }
                block(conn)
                return
            } finally {
                conn.disconnect()
            }
        }
        throw IOException("Too many redirects for $initialUrl")
    }

    private fun sha256File(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { ins ->
            val buf = ByteArray(32 * 1024)
            while (true) {
                val n = ins.read(buf)
                if (n <= 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }
}
