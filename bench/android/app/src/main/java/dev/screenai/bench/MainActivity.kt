// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import dev.screenai.bench.lode.LodeBenchEngine
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale

class MainActivity : AppCompatActivity() {
    private val uiScope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

    private lateinit var tvDevice: TextView
    private lateinit var tvStatus: TextView
    private lateinit var etResults: EditText
    private lateinit var btnDownload: Button
    private lateinit var btnDelete: Button
    private lateinit var btnRunAll: Button
    private lateinit var btnCopy: Button
    private lateinit var btnImportLode: Button
    private lateinit var btnCompareLode: Button
    private lateinit var btnGalleryCompare: Button

    private var busy = false

    private val pickLodeZip = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri != null) importLodeZip(uri)
    }

    private val pickGalleryImage = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri != null) runGallerySideBySide(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        tvDevice = findViewById(R.id.tvDevice)
        tvStatus = findViewById(R.id.tvStatus)
        etResults = findViewById(R.id.etResults)
        btnDownload = findViewById(R.id.btnDownload)
        btnDelete = findViewById(R.id.btnDelete)
        btnRunAll = findViewById(R.id.btnRunAll)
        btnCopy = findViewById(R.id.btnCopy)
        btnImportLode = findViewById(R.id.btnImportLode)
        btnCompareLode = findViewById(R.id.btnCompareLode)
        btnGalleryCompare = findViewById(R.id.btnGalleryCompare)

        tvDevice.text = MemoryMetrics.deviceSummary(this).formatLine()
        refreshStatus()

        btnDownload.setOnClickListener { downloadModels() }
        btnDelete.setOnClickListener { deleteModels() }
        btnRunAll.setOnClickListener { runAllBenchmarks() }
        btnCopy.setOnClickListener { copyResults() }
        btnImportLode.setOnClickListener {
            pickLodeZip.launch(arrayOf("application/zip", "application/octet-stream", "*/*"))
        }
        btnCompareLode.setOnClickListener { runLodeBench() }
        btnGalleryCompare.setOnClickListener {
            pickGalleryImage.launch(arrayOf("image/*"))
        }
    }

    override fun onDestroy() {
        uiScope.cancel()
        super.onDestroy()
    }

    private fun setBusy(isBusy: Boolean, status: String? = null) {
        busy = isBusy
        btnDownload.isEnabled = !isBusy
        btnDelete.isEnabled = !isBusy
        btnRunAll.isEnabled = !isBusy
        btnImportLode.isEnabled = !isBusy
        btnCompareLode.isEnabled = !isBusy
        btnGalleryCompare.isEnabled = !isBusy
        if (status != null) tvStatus.text = status
    }

    private fun refreshStatus() {
        val saReady = CipdRangeDownloader.areModelsPresent(this)
        val lodeReady = LodeBenchEngine(this).isInstalled()
        tvStatus.text = "ScreenAI models: ${if (saReady) "READY" else "not downloaded"} | LODE models: ${if (lodeReady) "READY" else "not imported"}"
    }

    private fun downloadModels() {
        if (busy) return
        setBusy(true, "Downloading ScreenAI Base+Jpan models via CIPD Range...")
        uiScope.launch {
            try {
                val summary = withContext(Dispatchers.IO) {
                    CipdRangeDownloader.downloadBaseAndJpan(this@MainActivity) { msg ->
                        runOnUiThread { tvStatus.text = msg }
                    }
                }
                val msg = String.format(
                    Locale.US,
                    "Downloaded & SHA-256 verified %d files (%.2f MiB fetched / %.2f MiB unpacked) in %d ms.",
                    summary.fileCount,
                    summary.compressedBytesFetched / 1048576.0,
                    summary.uncompressedBytesVerified / 1048576.0,
                    summary.elapsedMs,
                )
                setBusy(false, msg)
            } catch (t: Throwable) {
                setBusy(false, "Download failed: ${t.message}")
            }
        }
    }

    private fun deleteModels() {
        if (busy) return
        ScreenAiNative.nativeUninit()
        ScreenAiNative.nativeMalloptPurge()
        CipdRangeDownloader.deleteModels(this)
        LodeBenchEngine(this).deleteModels()
        refreshStatus()
        Toast.makeText(this, "Deleted local models", Toast.LENGTH_SHORT).show()
    }

    private fun runAllBenchmarks() {
        if (busy) return
        if (!CipdRangeDownloader.areModelsPresent(this)) {
            Toast.makeText(this, "Download ScreenAI models first", Toast.LENGTH_SHORT).show()
            return
        }
        setBusy(true, "Starting ScreenAI benchmark suite...")
        uiScope.launch {
            try {
                val report = withContext(Dispatchers.IO) {
                    BenchRunner.runAllScreenAi(this@MainActivity) { msg ->
                        runOnUiThread { tvStatus.text = msg }
                    }
                }
                etResults.setText(report)
                setBusy(false, "Benchmark complete. Tap 'Copy results' to copy Markdown.")
            } catch (t: Throwable) {
                etResults.setText("Benchmark failed:\n${t.stackTraceToString()}")
                setBusy(false, "Benchmark error: ${t.message}")
            }
        }
    }

    private fun importLodeZip(uri: Uri) {
        if (busy) return
        setBusy(true, "Extracting LODE models.zip...")
        uiScope.launch {
            val res = withContext(Dispatchers.IO) {
                LodeBenchEngine(this@MainActivity).importFromZipUri(uri) { msg ->
                    runOnUiThread { tvStatus.text = msg }
                }
            }
            if (res.isSuccess) {
                setBusy(false, "LODE models imported (${res.getOrNull()} files).")
            } else {
                setBusy(false, "LODE import failed: ${res.exceptionOrNull()?.message}")
            }
        }
    }

    private fun runLodeBench() {
        if (busy) return
        if (!LodeBenchEngine(this).isInstalled()) {
            Toast.makeText(this, "Select LODE models.zip first", Toast.LENGTH_SHORT).show()
            return
        }
        setBusy(true, "Running LODE comparison benchmark...")
        uiScope.launch {
            try {
                val report = withContext(Dispatchers.IO) {
                    BenchRunner.runLodeComparison(this@MainActivity) { msg ->
                        runOnUiThread { tvStatus.text = msg }
                    }
                }
                val existing = etResults.text.toString()
                etResults.setText(if (existing.isBlank()) report else "$existing\n\n$report")
                setBusy(false, "LODE comparison complete.")
            } catch (t: Throwable) {
                etResults.setText("LODE comparison failed:\n${t.stackTraceToString()}")
                setBusy(false, "LODE error: ${t.message}")
            }
        }
    }

    private fun runGallerySideBySide(uri: Uri) {
        if (busy) return
        setBusy(true, "Running side-by-side OCR on gallery image...")
        uiScope.launch {
            try {
                val report = withContext(Dispatchers.IO) {
                    val opts = BitmapFactory.Options().apply {
                        inScaled = false
                        inPreferredConfig = Bitmap.Config.ARGB_8888
                        inPremultiplied = false
                    }
                    val bmp = contentResolver.openInputStream(uri)?.use {
                        BitmapFactory.decodeStream(it, null, opts)
                    } ?: throw IllegalStateException("Could not decode selected image")

                    try {
                        val saLines = if (CipdRangeDownloader.areModelsPresent(this@MainActivity) &&
                            ScreenAiNative.ensureLoaded(this@MainActivity)
                        ) {
                            ScreenAiNative.configureEnv(2, 2, sharedModel = true, sharedWeightsCache = true)
                            ScreenAiNative.nativeInit(CipdRangeDownloader.modelsDir(this@MainActivity).absolutePath)
                            ScreenAiNative.nativeSetLightMode(false)
                            val rgba = ScreenAiNative.bitmapToRgbaBytes(bmp)
                            val t0 = System.nanoTime()
                            val pb = ScreenAiNative.nativePerformOcr(rgba, bmp.width, bmp.height)
                            val ms = (System.nanoTime() - t0) / 1e6
                            ScreenAiNative.nativeUninit()
                            ScreenAiNative.nativeMalloptPurge()
                            val lines = if (pb != null) ScreenAiNative.decodeVisualAnnotationLines(pb) else emptyList()
                            "ScreenAI (${"%.0f".format(Locale.US, ms)} ms, ${lines.size} lines):\n" + lines.joinToString("\n")
                        } else {
                            "ScreenAI: models not downloaded"
                        }

                        val lode = LodeBenchEngine(this@MainActivity)
                        val lodeLines = if (lode.isInstalled()) {
                            val ok = lode.init()
                            if (ok) {
                                val t0 = System.nanoTime()
                                val lines = lode.recognize(bmp)
                                val ms = (System.nanoTime() - t0) / 1e6
                                lode.destroyAndPurge()
                                "LODE (${"%.0f".format(Locale.US, ms)} ms, ${lines.size} lines):\n" + lines.joinToString("\n")
                            } else {
                                "LODE: init failed"
                            }
                        } else {
                            "LODE: models not imported"
                        }

                        "## Gallery Side-by-Side (${bmp.width}x${bmp.height})\n\n$saLines\n\n---\n\n$lodeLines"
                    } finally {
                        bmp.recycle()
                    }
                }
                etResults.setText(report)
                setBusy(false, "Gallery comparison complete.")
            } catch (t: Throwable) {
                etResults.setText("Gallery comparison failed:\n${t.stackTraceToString()}")
                setBusy(false, "Gallery error: ${t.message}")
            }
        }
    }

    private fun copyResults() {
        val text = etResults.text.toString()
        if (text.isBlank()) {
            Toast.makeText(this, "No results to copy yet", Toast.LENGTH_SHORT).show()
            return
        }
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newPlainText("ScreenAI Bench Results", text))
        Toast.makeText(this, "Copied to clipboard", Toast.LENGTH_SHORT).show()
    }
}
