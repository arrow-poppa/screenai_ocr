// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Chimahon chimahon-local-ocr/src/main/java/chimahon/local/ocr/LensEngine.kt (GPL-3.0).
// Contains NO download URLs: user selects models.zip manually via Android Storage Access Framework (SAF).
package dev.screenai.bench.lode

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.util.Log
import com.google.android.libraries.lens.ondevice.nativeapi.LodeSplitRegistry
import com.google.android.libraries.lens.ondevice.nativeapi.OnDeviceEngineNativeApi
import java.io.BufferedInputStream
import java.io.File
import java.io.FileOutputStream
import java.util.zip.ZipInputStream

class LodeBenchEngine(private val context: Context) {
    private val nativeApi = OnDeviceEngineNativeApi()
    private val registry = LodeSplitRegistry()
    private var initialized = false

    private val modelRoot: File
        get() = File(context.filesDir, "lode_models")

    private fun requiredFiles(root: File): List<File> = listOf(
        File(root, "lots_multiscript_v8_runner.binarypb"),
        File(root, "lots_multiscript_v8_engine_patched.binarypb"),
        File(root, "lib/arm64-v8a/liblens_ondevice_engine_base.so"),
        File(root, "lib/arm64-v8a/liblens_ondevice_engine_play_ml.so"),
    )

    fun isInstalled(): Boolean = requiredFiles(modelRoot).all { it.isFile && it.length() > 0L }

    fun deleteModels(): Boolean {
        if (initialized) destroyAndPurge()
        return !modelRoot.exists() || modelRoot.deleteRecursively()
    }

    /**
     * Extracts ONLY needed arm64-v8a LODE libraries and model/config files from a user-selected
     * SAF models.zip into app-private storage.
     */
    fun importFromZipUri(uri: Uri, onProgress: (String) -> Unit): Result<Int> = runCatching {
        val root = modelRoot
        if (root.exists()) root.deleteRecursively()
        root.mkdirs()

        val canonicalRoot = root.canonicalPath
        var extracted = 0

        context.contentResolver.openInputStream(uri)?.use { rawIn ->
            ZipInputStream(BufferedInputStream(rawIn)).use { zis ->
                val buf = ByteArray(32 * 1024)
                while (true) {
                    val entry = zis.nextEntry ?: break
                    if (entry.isDirectory) {
                        zis.closeEntry()
                        continue
                    }
                    val cleanName = entry.name.trimStart('/')
                    // Skip other ABIs and hidden metadata; keep arm64-v8a libs and model/config files.
                    val keep = when {
                        cleanName.startsWith("lib/") -> cleanName.startsWith("lib/arm64-v8a/")
                        cleanName.startsWith("third_party/lens/") -> true
                        cleanName.endsWith(".binarypb") -> true
                        else -> false
                    }
                    if (!keep) {
                        zis.closeEntry()
                        continue
                    }

                    val outFile = File(root, cleanName)
                    if (!outFile.canonicalPath.startsWith(canonicalRoot + File.separator)) {
                        throw SecurityException("Zip path traversal blocked: $cleanName")
                    }
                    outFile.parentFile?.mkdirs()
                    FileOutputStream(outFile).use { fos ->
                        while (true) {
                            val n = zis.read(buf)
                            if (n <= 0) break
                            fos.write(buf, 0, n)
                        }
                    }
                    if (cleanName.endsWith(".so")) {
                        outFile.setReadable(true, false)
                        outFile.setExecutable(true, false)
                        outFile.setWritable(false, false)
                    }
                    extracted++
                    if (extracted % 10 == 0) {
                        onProgress("Extracted $extracted LODE files...")
                    }
                    zis.closeEntry()
                }
            }
        } ?: error("Could not open selected zip URI")

        if (!isInstalled()) {
            error("Selected zip is missing required arm64-v8a LODE files")
        }
        patchRunnerDataDir(root)
        extracted
    }

    fun init(): Boolean {
        if (initialized) return true
        if (!isInstalled()) return false

        val patchedRunner = File(modelRoot, "lots_multiscript_v8_runner_patched.binarypb")
        if (!patchedRunner.isFile) {
            patchRunnerDataDir(modelRoot)
        }

        try {
            System.loadLibrary("lens_asset_init")
            val libDir = File(modelRoot, "lib/arm64-v8a")
            System.load(File(libDir, "liblens_ondevice_engine_base.so").absolutePath)
            System.load(File(libDir, "liblens_ondevice_engine_play_ml.so").absolutePath)
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to load LODE native libs", t)
            return false
        }

        registry.create()
        if (registry.nativeHandle == 0L) return false

        nativeInitAssetManager(context, context.cacheDir.absolutePath)
        registry.registerModules(listOf("lens_ondevice_engine_play_ml_module"))
        nativeApi.init(context, registry, modelRoot.absolutePath)
        initialized = nativeApi.nativeHandle != 0L
        return initialized
    }

    fun recognize(bitmap: Bitmap): List<String> {
        if (!initialized) return emptyList()
        val req = byteArrayOf(0x60, 0x0E, 0x72, 0x00)
        val response = nativeApi.sendRequest(req, bitmap) ?: return emptyList()
        if (response.isEmpty()) return emptyList()
        return LodeResponseParser.parseLines(response)
    }

    fun destroyAndPurge(): Int {
        nativeApi.destroy()
        registry.destroy()
        initialized = false
        return try {
            System.loadLibrary("lens_asset_init")
            nativeMalloptPurge()
        } catch (_: Throwable) {
            0
        }
    }

    private fun patchRunnerDataDir(assetRoot: File) {
        val source = File(assetRoot, "lots_multiscript_v8_runner.binarypb")
        val patched = File(assetRoot, "lots_multiscript_v8_runner_patched.binarypb")
        val dataDirBytes = "..".toByteArray(Charsets.UTF_8)
        val enginePathBytes = "../lots_multiscript_v8_engine_patched.binarypb".toByteArray(Charsets.UTF_8)
        val original = source.readBytes()

        val engineNeedle = byteArrayOf(
            0x0A, 0x3E, 0x0A, 0x15,
            *'o'.code.toByte().let {
                "ocr_subgraph_template".toByteArray(Charsets.UTF_8)
            },
            0x12, 0x25, 0x0A, 0x23,
            *"lots_multiscript_v8_engine.binarypb".toByteArray(Charsets.UTF_8),
        )
        val dataNeedle = byteArrayOf(
            0x0A, 0x0F, 0x0A, 0x08,
            *"data_dir".toByteArray(Charsets.UTF_8),
            0x12, 0x03, 0x0A, 0x01, '.'.code.toByte(),
        )

        val enginePos = original.indexOfSubarray(engineNeedle)
        val dataPos = original.indexOfSubarray(dataNeedle)
        if (enginePos < 0 || dataPos < 0) {
            Log.w(TAG, "Runner markers not found; copying unchanged")
            source.copyTo(patched, overwrite = true)
            return
        }

        fun varint(value: Int): ByteArray {
            var v = value
            val out = ArrayList<Byte>(5)
            while (v > 0x7F) {
                out.add(((v and 0x7F) or 0x80).toByte())
                v = v ushr 7
            }
            out.add(v.toByte())
            return out.toByteArray()
        }

        fun bytesField(field: Int, value: ByteArray): ByteArray =
            byteArrayOf(((field shl 3) or 2).toByte()) + varint(value.size) + value

        val engineReplacement = bytesField(
            1,
            bytesField(1, "ocr_subgraph_template".toByteArray(Charsets.UTF_8)) +
                bytesField(2, bytesField(1, enginePathBytes)),
        )
        val dataReplacement = bytesField(
            1,
            bytesField(1, "data_dir".toByteArray(Charsets.UTF_8)) +
                bytesField(2, bytesField(1, dataDirBytes)),
        )
        val delta = (engineReplacement.size - engineNeedle.size) + (dataReplacement.size - dataNeedle.size)

        val out = original.toMutableList()
        fun replacePrefix(oldPrefix: ByteArray, tagSize: Int, newLength: Int) {
            val prefixPos = out.toByteArray().indexOfSubarray(oldPrefix)
            if (prefixPos < 0) error("Runner length prefix not found")
            val newPrefix = oldPrefix.copyOfRange(0, tagSize) + varint(newLength)
            if (newPrefix.size != oldPrefix.size) error("Runner length prefix changed width")
            for (i in newPrefix.indices) out[prefixPos + i] = newPrefix[i]
        }

        replacePrefix(byteArrayOf(0x0A, 0xEB.toByte(), 0x01), 1, 0xEB + delta)
        replacePrefix(byteArrayOf(0x3A, 0x9A.toByte(), 0x01), 1, 0x9A + delta)
        replacePrefix(byteArrayOf(0xAA.toByte(), 0xE7.toByte(), 0xF7.toByte(), 0x93.toByte(), 0x05, 0x93.toByte(), 0x01), 5, 0x93 + delta)
        replacePrefix(byteArrayOf(0x0A, 0x90.toByte(), 0x01), 1, 0x90 + delta)

        listOf(
            Triple(dataPos, dataNeedle.size, dataReplacement),
            Triple(enginePos, engineNeedle.size, engineReplacement),
        ).sortedByDescending { it.first }.forEach { (pos, size, replacement) ->
            repeat(size) { out.removeAt(pos) }
            out.addAll(pos, replacement.toList())
        }
        patched.writeBytes(out.toByteArray())
    }

    private fun ByteArray.indexOfSubarray(needle: ByteArray): Int {
        if (needle.isEmpty() || needle.size > size) return -1
        for (i in 0..(size - needle.size)) {
            var matched = true
            for (j in needle.indices) {
                if (this[i + j] != needle[j]) {
                    matched = false
                    break
                }
            }
            if (matched) return i
        }
        return -1
    }

    private external fun nativeInitAssetManager(context: Context, cacheDir: String)
    private external fun nativeMalloptPurge(): Int

    companion object {
        private const val TAG = "LodeBenchEngine"
    }
}
