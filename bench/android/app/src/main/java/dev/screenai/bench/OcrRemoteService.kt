// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

import android.app.Service
import android.content.Intent
import android.graphics.BitmapFactory
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Message
import android.os.Messenger
import android.os.Process

/**
 * Isolated OCR process (`android:process=":ocr"`) used to measure main-process PSS
 * before, during, and after running ScreenAI in a separate process and killing it.
 */
class OcrRemoteService : Service() {
    companion object {
        const val MSG_RUN_SAMPLE = 1
        const val MSG_KILL_SELF = 2
        const val MSG_RESULT = 100

        const val KEY_MODEL_DIR = "model_dir"
        const val KEY_ASSET_PAGE = "asset_page"
        const val KEY_OK = "ok"
        const val KEY_ERROR = "error"
        const val KEY_INIT_MS = "init_ms"
        const val KEY_OCR_MS = "ocr_ms"
        const val KEY_CHILD_PSS_KB = "child_pss_kb"
        const val KEY_CHILD_NATIVE_HEAP_KB = "child_native_heap_kb"
        const val KEY_SHA256 = "sha256"
        const val KEY_PID = "pid"
    }

    private lateinit var workerThread: HandlerThread
    private lateinit var messenger: Messenger

    override fun onCreate() {
        super.onCreate()
        workerThread = HandlerThread("OcrRemoteWorker").apply { start() }
        val handler = object : Handler(workerThread.looper) {
            override fun handleMessage(msg: Message) {
                when (msg.what) {
                    MSG_RUN_SAMPLE -> handleRunSample(msg)
                    MSG_KILL_SELF -> {
                        ScreenAiNative.nativeUninit()
                        stopSelf()
                        Process.killProcess(Process.myPid())
                    }
                }
            }
        }
        messenger = Messenger(handler)
    }

    private fun handleRunSample(msg: Message) {
        val replyTo = msg.replyTo ?: return
        val data = msg.data
        val modelDir = data.getString(KEY_MODEL_DIR).orEmpty()
        val assetPage = data.getString(KEY_ASSET_PAGE).orEmpty()

        val out = Bundle()
        out.putInt(KEY_PID, Process.myPid())
        try {
            if (!ScreenAiNative.ensureLoaded(applicationContext)) {
                throw IllegalStateException("Failed to load libchromescreenai.so in :ocr process")
            }
            ScreenAiNative.configureEnv(
                numThreads = 2,
                poolSize = 2,
                sharedModel = true,
                sharedWeightsCache = true,
            )
            val tInit0 = System.nanoTime()
            if (!ScreenAiNative.nativeInit(modelDir)) {
                throw IllegalStateException("InitOCRUsingCallback failed in :ocr process")
            }
            val initMs = (System.nanoTime() - tInit0) / 1e6
            ScreenAiNative.nativeSetLightMode(false)

            val opts = BitmapFactory.Options().apply {
                inScaled = false
                inPreferredConfig = android.graphics.Bitmap.Config.ARGB_8888
                inPremultiplied = false
            }
            val bitmap = assets.open(assetPage).use { BitmapFactory.decodeStream(it, null, opts) }
                ?: throw IllegalStateException("Failed to decode $assetPage")
            val rgba = ScreenAiNative.bitmapToRgbaBytes(bitmap)
            val w = bitmap.width
            val h = bitmap.height
            bitmap.recycle()

            val tOcr0 = System.nanoTime()
            val pb = ScreenAiNative.nativePerformOcr(rgba, w, h)
                ?: throw IllegalStateException("PerformOCR returned null in :ocr process")
            val ocrMs = (System.nanoTime() - tOcr0) / 1e6

            val mem = MemoryMetrics.sampleSelf()
            out.putBoolean(KEY_OK, true)
            out.putDouble(KEY_INIT_MS, initMs)
            out.putDouble(KEY_OCR_MS, ocrMs)
            out.putInt(KEY_CHILD_PSS_KB, mem.totalPssKb)
            out.putLong(KEY_CHILD_NATIVE_HEAP_KB, mem.nativeHeapAllocKb)
            out.putString(KEY_SHA256, ScreenAiNative.sha256Hex(pb))
        } catch (t: Throwable) {
            out.putBoolean(KEY_OK, false)
            out.putString(KEY_ERROR, t.message ?: t.toString())
        }

        val reply = Message.obtain(null, MSG_RESULT).apply { this.data = out }
        try {
            replyTo.send(reply)
        } catch (_: Throwable) {
            // Caller disconnected.
        }
    }

    override fun onBind(intent: Intent?): IBinder = messenger.binder

    override fun onDestroy() {
        workerThread.quitSafely()
        super.onDestroy()
    }
}
