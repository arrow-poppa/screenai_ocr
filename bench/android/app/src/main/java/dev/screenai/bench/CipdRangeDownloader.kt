// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

import android.content.Context
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.zip.CRC32
import java.util.zip.Inflater

data class ModelFileSpec(
    val zipPath: String,
    val relPath: String,
    val size: Long,
    val sha256: String,
)

data class ScriptPackSpec(
    val key: String,
    val totalBytes: Long,
    val files: List<ModelFileSpec>,
)

data class ModelManifest(
    val cipdPackage: String,
    val cipdVersion: String,
    val cipdInstance: String,
    val base: ScriptPackSpec,
    val scripts: Map<String, ScriptPackSpec>,
    val allUniqueFileCount: Int,
    val allUniqueTotalBytes: Long,
)

data class DownloadSummary(
    val fileCount: Int,
    val compressedBytesFetched: Long,
    val uncompressedBytesVerified: Long,
    val elapsedMs: Long,
    val cipdInstance: String,
)

/**
 * Downloads selected ScreenAI script packs (Base + any chosen scripts, or ALL scripts)
 * directly on-device from Google's CIPD using pRPC ResolveVersion + GetInstanceURL
 * and HTTP 206 Range requests on the ZIP Central Directory and individual entries,
 * verifying each file against CI-baked SHA-256 hashes.
 */
object CipdRangeDownloader {
    private const val PRPC_BASE = "https://chrome-infra-packages.appspot.com/prpc/cipd.Repository"
    private const val MODELS_DIR_NAME = "screenai_models"

    fun modelsDir(context: Context): File = File(context.filesDir, MODELS_DIR_NAME)

    private fun parseFilesArray(arr: org.json.JSONArray): List<ModelFileSpec> {
        val out = ArrayList<ModelFileSpec>(arr.length())
        for (i in 0 until arr.length()) {
            val o = arr.getJSONObject(i)
            out.add(
                ModelFileSpec(
                    zipPath = o.getString("zip_path"),
                    relPath = o.getString("rel_path"),
                    size = o.getLong("size"),
                    sha256 = o.getString("sha256"),
                )
            )
        }
        return out
    }

    fun loadManifest(context: Context): ModelManifest {
        val text = context.assets.open("model_hashes.json").bufferedReader().use { it.readText() }
        val root = JSONObject(text)
        val baseObj = root.getJSONObject("base")
        val baseSpec = ScriptPackSpec(
            key = "base",
            totalBytes = baseObj.getLong("total_bytes"),
            files = parseFilesArray(baseObj.getJSONArray("files")),
        )
        val scriptsObj = root.getJSONObject("scripts")
        val scripts = LinkedHashMap<String, ScriptPackSpec>()
        val keys = ArrayList<String>()
        val it = scriptsObj.keys()
        while (it.hasNext()) keys.add(it.next())
        keys.sort()
        for (k in keys) {
            val so = scriptsObj.getJSONObject(k)
            scripts[k] = ScriptPackSpec(
                key = k,
                totalBytes = so.getLong("total_bytes"),
                files = parseFilesArray(so.getJSONArray("files")),
            )
        }
        return ModelManifest(
            cipdPackage = root.getString("cipd_package"),
            cipdVersion = root.getString("cipd_version"),
            cipdInstance = root.getString("cipd_instance"),
            base = baseSpec,
            scripts = scripts,
            allUniqueFileCount = root.getInt("all_unique_file_count"),
            allUniqueTotalBytes = root.getLong("all_unique_total_bytes"),
        )
    }

    fun isBasePresent(context: Context): Boolean {
        val m = try { loadManifest(context) } catch (_: Exception) { return false }
        val root = modelsDir(context)
        return m.base.files.all { spec ->
            val f = File(root, spec.relPath)
            f.isFile && f.length() == spec.size
        }
    }

    fun isScriptPresent(context: Context, scriptKey: String): Boolean {
        val m = try { loadManifest(context) } catch (_: Exception) { return false }
        val pack = m.scripts[scriptKey] ?: return false
        val root = modelsDir(context)
        return pack.files.all { spec ->
            val f = File(root, spec.relPath)
            f.isFile && f.length() == spec.size
        }
    }

    fun installedScripts(context: Context): Set<String> {
        val m = try { loadManifest(context) } catch (_: Exception) { return emptySet() }
        val root = modelsDir(context)
        return m.scripts.filterValues { pack ->
            pack.files.all { spec ->
                val f = File(root, spec.relPath)
                f.isFile && f.length() == spec.size
            }
        }.keys
    }

    /** Deletes files for [scriptKeys] that are NOT required by base or by any remaining installed script. */
    fun deleteScripts(context: Context, scriptKeys: Set<String>): Int {
        val m = try { loadManifest(context) } catch (_: Exception) { return 0 }
        val root = modelsDir(context)
        val keepRels = HashSet<String>()
        m.base.files.forEach { keepRels.add(it.relPath) }
        val remaining = installedScripts(context) - scriptKeys
        for (k in remaining) {
            m.scripts[k]?.files?.forEach { keepRels.add(it.relPath) }
        }
        var deleted = 0
        for (k in scriptKeys) {
            val pack = m.scripts[k] ?: continue
            for (spec in pack.files) {
                if (spec.relPath !in keepRels) {
                    val f = File(root, spec.relPath)
                    if (f.isFile && f.delete()) deleted++
                }
            }
        }
        return deleted
    }

    fun deleteAllModels(context: Context): Boolean {
        val root = modelsDir(context)
        return !root.exists() || root.deleteRecursively()
    }

    /** Downloads Base (always required) + the requested [scriptKeys], deduplicating shared files. */
    fun downloadPacks(
        context: Context,
        scriptKeys: Collection<String>,
        onProgress: (String) -> Unit,
    ): DownloadSummary {
        val t0 = System.nanoTime()
        val manifest = loadManifest(context)
        val root = modelsDir(context)
        root.mkdirs()

        val uniqueFiles = LinkedHashMap<String, ModelFileSpec>()
        manifest.base.files.forEach { uniqueFiles[it.relPath] = it }
        for (k in scriptKeys) {
            manifest.scripts[k]?.files?.forEach { uniqueFiles[it.relPath] = it }
        }
        val toEnsure = uniqueFiles.values.toList()

        // Skip network if everything requested is already present and SHA-256 verified.
        val missing = toEnsure.filter { spec ->
            val target = File(root, spec.relPath)
            !(target.isFile && target.length() == spec.size && sha256File(target) == spec.sha256)
        }
        if (missing.isEmpty()) {
            val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
            return DownloadSummary(
                fileCount = toEnsure.size,
                compressedBytesFetched = 0L,
                uncompressedBytesVerified = toEnsure.sumOf { it.size },
                elapsedMs = elapsedMs,
                cipdInstance = manifest.cipdInstance,
            )
        }

        onProgress("Resolving CIPD ${manifest.cipdPackage} @ ${manifest.cipdVersion}...")
        val resolveReq = JSONObject()
            .put("package", manifest.cipdPackage)
            .put("version", manifest.cipdInstance)
        val resolved = prpcCall("ResolveVersion", resolveReq)
        val instanceObj = resolved.getJSONObject("instance")

        onProgress("Requesting signed GCS URL via GetInstanceURL...")
        val urlReq = JSONObject()
            .put("package", manifest.cipdPackage)
            .put("instance", instanceObj)
        val urlResp = prpcCall("GetInstanceURL", urlReq)
        val signedUrl = urlResp.optString("signedUrl").ifEmpty { urlResp.getString("signed_url") }

        onProgress("Probing HTTP 206 Range & reading ZIP Central Directory...")
        val probe = rangeGet(signedUrl, 0L, 0L)
        if (probe.status != 206) {
            throw IOException("Expected HTTP 206 from CIPD GCS, got ${probe.status}")
        }
        val totalSize = parseContentRangeTotal(probe.contentRange)

        val tailLen = minOf(totalSize, 65557L)
        val tailStart = totalSize - tailLen
        val tailResp = rangeGet(signedUrl, tailStart, totalSize - 1L)
        if (tailResp.status != 206) {
            throw IOException("Failed to fetch ZIP EOCD tail: HTTP ${tailResp.status}")
        }
        val cdLoc = parseEocd(tailResp.bytes, tailStart, totalSize, signedUrl)
        val cdResp = rangeGet(signedUrl, cdLoc.cdOffset, cdLoc.cdOffset + cdLoc.cdSize - 1L)
        if (cdResp.status != 206 || cdResp.bytes.size.toLong() != cdLoc.cdSize) {
            throw IOException("Failed to fetch ZIP Central Directory: HTTP ${cdResp.status}")
        }
        val entriesByName = parseCentralDirectory(cdResp.bytes).associateBy { it.name }

        var totalCompressed = 0L
        var totalUncompressed = toEnsure.filter { it !in missing }.sumOf { it.size }

        missing.forEachIndexed { idx, spec ->
            val entry = entriesByName[spec.zipPath]
                ?: throw IOException("ZIP entry not found in CIPD archive: ${spec.zipPath}")

            onProgress("[${idx + 1}/${missing.size}] Fetching ${spec.relPath.substringAfterLast('/')} (${entry.compressedSize / 1024} KB)...")

            val lfhResp = rangeGet(signedUrl, entry.localHeaderOffset, entry.localHeaderOffset + 29L)
            if (lfhResp.status != 206 || lfhResp.bytes.size < 30) {
                throw IOException("Failed to fetch local header for ${spec.zipPath}")
            }
            val lfhBuf = ByteBuffer.wrap(lfhResp.bytes).order(ByteOrder.LITTLE_ENDIAN)
            if (lfhBuf.getInt(0) != 0x04034B50) {
                throw IOException("Invalid local header signature for ${spec.zipPath}")
            }
            val lfhNameLen = lfhBuf.getShort(26).toInt() and 0xFFFF
            val lfhExtraLen = lfhBuf.getShort(28).toInt() and 0xFFFF
            val dataStart = entry.localHeaderOffset + 30L + lfhNameLen + lfhExtraLen
            val dataEnd = dataStart + entry.compressedSize - 1L

            val dataResp = rangeGet(signedUrl, dataStart, dataEnd)
            if (dataResp.status != 206 || dataResp.bytes.size.toLong() != entry.compressedSize) {
                throw IOException("Range fetch size mismatch for ${spec.zipPath}")
            }
            totalCompressed += entry.compressedSize

            val raw = when (entry.method) {
                0 -> dataResp.bytes
                8 -> inflateRaw(dataResp.bytes, entry.uncompressedSize.toInt())
                else -> throw IOException("Unsupported ZIP compression method ${entry.method}")
            }

            val crc = CRC32().apply { update(raw) }.value
            if (crc != entry.crc32) {
                throw IOException("CRC32 mismatch for ${spec.relPath}: expected ${entry.crc32}, got $crc")
            }
            if (raw.size.toLong() != spec.size) {
                throw IOException("Size mismatch for ${spec.relPath}: expected ${spec.size}, got ${raw.size}")
            }
            val actualSha = ScreenAiNative.sha256Hex(raw)
            if (actualSha != spec.sha256) {
                throw IOException("SHA-256 mismatch for ${spec.relPath}: expected ${spec.sha256}, got $actualSha")
            }

            val target = File(root, spec.relPath)
            target.parentFile?.mkdirs()
            val tmp = File(target.parentFile, "${target.name}.tmp")
            tmp.writeBytes(raw)
            if (!tmp.renameTo(target)) {
                tmp.copyTo(target, overwrite = true)
                tmp.delete()
            }
            totalUncompressed += raw.size.toLong()
        }

        val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
        return DownloadSummary(
            fileCount = toEnsure.size,
            compressedBytesFetched = totalCompressed,
            uncompressedBytesVerified = totalUncompressed,
            elapsedMs = elapsedMs,
            cipdInstance = manifest.cipdInstance,
        )
    }

    private fun prpcCall(method: String, payload: JSONObject): JSONObject {
        val conn = (URL("$PRPC_BASE/$method").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 30_000
            readTimeout = 30_000
            doOutput = true
            setRequestProperty("Content-Type", "application/json")
            setRequestProperty("Accept", "application/json")
            setRequestProperty("User-Agent", "screenai-bench-apk/1.0")
        }
        try {
            conn.outputStream.use { it.write(payload.toString().toByteArray(Charsets.UTF_8)) }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.bufferedReader()?.use { it.readText() } ?: ""
            if (code !in 200..299) {
                throw IOException("CIPD pRPC $method HTTP $code: ${body.take(300)}")
            }
            val clean = if (body.startsWith(")]}'")) {
                val nl = body.indexOf('\n')
                if (nl >= 0) body.substring(nl + 1) else body.substring(4)
            } else {
                body
            }
            return JSONObject(clean)
        } finally {
            conn.disconnect()
        }
    }

    private data class RangeResult(val status: Int, val bytes: ByteArray, val contentRange: String)

    private fun rangeGet(url: String, start: Long, end: Long): RangeResult {
        val conn = (URL(url).openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            connectTimeout = 30_000
            readTimeout = 60_000
            setRequestProperty("Range", "bytes=$start-$end")
            setRequestProperty("User-Agent", "screenai-bench-apk/1.0")
        }
        try {
            val status = conn.responseCode
            val stream = if (status in 200..299) conn.inputStream else conn.errorStream
            val bytes = stream?.use { it.readBytes() } ?: ByteArray(0)
            val cr = conn.getHeaderField("Content-Range") ?: ""
            return RangeResult(status, bytes, cr)
        } finally {
            conn.disconnect()
        }
    }

    private fun parseContentRangeTotal(header: String): Long {
        val slash = header.lastIndexOf('/')
        if (slash < 0) throw IOException("Missing Content-Range total: '$header'")
        return header.substring(slash + 1).trim().toLong()
    }

    private data class CdLocation(val cdOffset: Long, val cdSize: Long)

    private fun parseEocd(tail: ByteArray, tailStart: Long, totalSize: Long, signedUrl: String): CdLocation {
        val buf = ByteBuffer.wrap(tail).order(ByteOrder.LITTLE_ENDIAN)
        var eocdPos = -1
        for (i in tail.size - 22 downTo 0) {
            if (buf.getInt(i) == 0x06054B50) {
                val commentLen = buf.getShort(i + 20).toInt() and 0xFFFF
                if (i + 22 + commentLen == tail.size) {
                    eocdPos = i
                    break
                }
            }
        }
        if (eocdPos < 0) throw IOException("ZIP EOCD signature not found")

        var cdSize = buf.getInt(eocdPos + 12).toLong() and 0xFFFFFFFFL
        var cdOffset = buf.getInt(eocdPos + 16).toLong() and 0xFFFFFFFFL

        if (eocdPos >= 20 && buf.getInt(eocdPos - 20) == 0x07064B50) {
            val z64Offset = buf.getLong(eocdPos - 12)
            val z64Bytes = if (z64Offset >= tailStart && z64Offset + 56L <= totalSize) {
                tail.copyOfRange((z64Offset - tailStart).toInt(), (z64Offset - tailStart + 56L).toInt())
            } else {
                rangeGet(signedUrl, z64Offset, z64Offset + 55L).bytes
            }
            val z64 = ByteBuffer.wrap(z64Bytes).order(ByteOrder.LITTLE_ENDIAN)
            if (z64.getInt(0) != 0x06064B50) throw IOException("Invalid ZIP64 EOCD signature")
            cdSize = z64.getLong(40)
            cdOffset = z64.getLong(48)
        }
        return CdLocation(cdOffset, cdSize)
    }

    private data class ZipCdEntry(
        val name: String,
        val method: Int,
        val crc32: Long,
        val compressedSize: Long,
        val uncompressedSize: Long,
        val localHeaderOffset: Long,
    )

    private fun parseCentralDirectory(cd: ByteArray): List<ZipCdEntry> {
        val entries = ArrayList<ZipCdEntry>()
        val buf = ByteBuffer.wrap(cd).order(ByteOrder.LITTLE_ENDIAN)
        var pos = 0
        while (pos < cd.size) {
            if (buf.getInt(pos) != 0x02014B50) {
                throw IOException("Invalid Central Directory signature at $pos")
            }
            val method = buf.getShort(pos + 10).toInt() and 0xFFFF
            val crc32 = buf.getInt(pos + 16).toLong() and 0xFFFFFFFFL
            var compSize = buf.getInt(pos + 20).toLong() and 0xFFFFFFFFL
            var uncompSize = buf.getInt(pos + 24).toLong() and 0xFFFFFFFFL
            val nameLen = buf.getShort(pos + 28).toInt() and 0xFFFF
            val extraLen = buf.getShort(pos + 30).toInt() and 0xFFFF
            val commentLen = buf.getShort(pos + 32).toInt() and 0xFFFF
            var lho = buf.getInt(pos + 42).toLong() and 0xFFFFFFFFL

            val nameStart = pos + 46
            val name = String(cd, nameStart, nameLen, Charsets.UTF_8)
            val extraStart = nameStart + nameLen
            val extraEnd = extraStart + extraLen

            var ep = extraStart
            while (ep + 4 <= extraEnd) {
                val hid = buf.getShort(ep).toInt() and 0xFFFF
                val hlen = buf.getShort(ep + 2).toInt() and 0xFFFF
                if (hid == 0x0001) {
                    var zp = ep + 4
                    if (uncompSize == 0xFFFFFFFFL && zp + 8 <= ep + 4 + hlen) {
                        uncompSize = buf.getLong(zp); zp += 8
                    }
                    if (compSize == 0xFFFFFFFFL && zp + 8 <= ep + 4 + hlen) {
                        compSize = buf.getLong(zp); zp += 8
                    }
                    if (lho == 0xFFFFFFFFL && zp + 8 <= ep + 4 + hlen) {
                        lho = buf.getLong(zp)
                    }
                }
                ep += 4 + hlen
            }

            entries.add(ZipCdEntry(name, method, crc32, compSize, uncompSize, lho))
            pos = extraEnd + commentLen
        }
        return entries
    }

    private fun inflateRaw(compressed: ByteArray, expectedSize: Int): ByteArray {
        val inflater = Inflater(true)
        try {
            inflater.setInput(compressed)
            val out = ByteArrayOutputStream(expectedSize.coerceAtLeast(1024))
            val tmp = ByteArray(16 * 1024)
            while (!inflater.finished()) {
                val n = inflater.inflate(tmp)
                if (n == 0) {
                    if (inflater.needsInput() || inflater.needsDictionary()) break
                } else {
                    out.write(tmp, 0, n)
                }
            }
            return out.toByteArray()
        } finally {
            inflater.end()
        }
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
