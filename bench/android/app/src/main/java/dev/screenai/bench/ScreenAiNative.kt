// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

import android.content.Context
import android.graphics.Bitmap
import java.io.File
import java.nio.ByteBuffer
import java.security.MessageDigest

object ScreenAiNative {
    init {
        System.loadLibrary("screenai_bench_jni")
    }

    @JvmStatic
    external fun nativeLoadLibrary(path: String): Boolean

    @JvmStatic
    external fun nativeSetEnv(name: String, value: String?)

    @JvmStatic
    external fun nativeInit(modelDir: String): Boolean

    @JvmStatic
    external fun nativeSetLightMode(light: Boolean)

    @JvmStatic
    external fun nativePerformOcr(rgba: ByteArray, width: Int, height: Int): ByteArray?

    @JvmStatic
    external fun nativeUninit()

    @JvmStatic
    external fun nativeMalloptPurge(): Int

    @JvmStatic
    external fun nativeGetVersion(): String

    @JvmStatic
    external fun nativeGetProcStatusKb(): LongArray

    fun ensureLoaded(context: Context): Boolean {
        val libPath = File(context.applicationInfo.nativeLibraryDir, "libchromescreenai.so").absolutePath
        return nativeLoadLibrary(libPath)
    }

    fun configureEnv(
        numThreads: Int,
        poolSize: Int,
        sharedModel: Boolean,
        sharedWeightsCache: Boolean,
        recBatch: Int = 8,
        enabledScripts: String? = null,
    ) {
        nativeSetEnv("SCREENAI_NUM_THREADS", numThreads.toString())
        nativeSetEnv("SCREENAI_POOL_SIZE", poolSize.toString())
        nativeSetEnv("SCREENAI_SHARED_MODEL", if (sharedModel) "1" else "0")
        nativeSetEnv("SCREENAI_SHARED_WEIGHTS_CACHE", if (sharedWeightsCache) "1" else "0")
        nativeSetEnv("SCREENAI_REC_BATCH", recBatch.toString())
        nativeSetEnv("SCREENAI_ENABLED_SCRIPTS", enabledScripts)
    }

    fun bitmapToRgbaBytes(bitmap: Bitmap): ByteArray {
        val argb = if (bitmap.config == Bitmap.Config.ARGB_8888) {
            bitmap
        } else {
            bitmap.copy(Bitmap.Config.ARGB_8888, false)
        }
        val bytes = ByteArray(argb.width * argb.height * 4)
        argb.copyPixelsToBuffer(ByteBuffer.wrap(bytes))
        if (argb !== bitmap) argb.recycle()
        return bytes
    }

    fun sha256Hex(data: ByteArray): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(data)
        return digest.joinToString("") { "%02x".format(it) }
    }

    /** Decode VisualAnnotation.lines[*].utf8_string (field 2 -> field 3). */
    fun decodeVisualAnnotationLines(pb: ByteArray): List<String> {
        val lines = ArrayList<String>()
        var pos = 0
        val n = pb.size
        while (pos < n) {
            val tagRes = readVarint(pb, pos, n) ?: break
            val tag = tagRes.first
            pos = tagRes.second
            val field = (tag ushr 3).toInt()
            val wire = (tag and 7L).toInt()
            when (wire) {
                0 -> {
                    val v = readVarint(pb, pos, n) ?: break
                    pos = v.second
                }
                1 -> pos += 8
                2 -> {
                    val lenRes = readVarint(pb, pos, n) ?: break
                    val len = lenRes.first.toInt()
                    pos = lenRes.second
                    if (len < 0 || pos + len > n) break
                    if (field == 2) {
                        extractLineText(pb, pos, pos + len)?.let { lines.add(it) }
                    }
                    pos += len
                }
                5 -> pos += 4
                else -> break
            }
        }
        return lines
    }

    private fun extractLineText(buf: ByteArray, start: Int, end: Int): String? {
        var pos = start
        while (pos < end) {
            val tagRes = readVarint(buf, pos, end) ?: break
            val tag = tagRes.first
            pos = tagRes.second
            val field = (tag ushr 3).toInt()
            val wire = (tag and 7L).toInt()
            when (wire) {
                0 -> {
                    val v = readVarint(buf, pos, end) ?: break
                    pos = v.second
                }
                1 -> pos += 8
                2 -> {
                    val lenRes = readVarint(buf, pos, end) ?: break
                    val len = lenRes.first.toInt()
                    pos = lenRes.second
                    if (len < 0 || pos + len > end) break
                    if (field == 3) {
                        return String(buf, pos, len, Charsets.UTF_8)
                    }
                    pos += len
                }
                5 -> pos += 4
                else -> break
            }
        }
        return null
    }

    private fun readVarint(buf: ByteArray, start: Int, end: Int): Pair<Long, Int>? {
        var pos = start
        var shift = 0
        var value = 0L
        while (pos < end && shift < 64) {
            val b = buf[pos++].toInt() and 0xFF
            value = value or ((b and 0x7F).toLong() shl shift)
            if ((b and 0x80) == 0) return value to pos
            shift += 7
        }
        return null
    }
}
