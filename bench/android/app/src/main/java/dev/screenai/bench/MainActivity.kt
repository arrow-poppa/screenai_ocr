// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.view.Gravity
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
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
    private lateinit var llScripts: LinearLayout
    private lateinit var etResults: EditText
    private lateinit var btnDownloadSelected: Button
    private lateinit var btnDownloadAll: Button
    private lateinit var btnDeleteAll: Button
    private lateinit var btnDownloadPaddle: Button
    private lateinit var btnDownloadPaddleNcnn: Button
    private lateinit var btnDownloadIndra: Button
    private lateinit var btnRunAll: Button
    private lateinit var btnCopy: Button
    private lateinit var btnImportLode: Button
    private lateinit var btnGalleryCompare: Button

    private val scriptCheckboxes = LinkedHashMap<String, CheckBox>()
    private var manifest: ModelManifest? = null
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
        llScripts = findViewById(R.id.llScripts)
        etResults = findViewById(R.id.etResults)
        btnDownloadSelected = findViewById(R.id.btnDownloadSelected)
        btnDownloadAll = findViewById(R.id.btnDownloadAll)
        btnDeleteAll = findViewById(R.id.btnDeleteAll)
        btnDownloadPaddle = findViewById(R.id.btnDownloadPaddle)
        btnDownloadPaddleNcnn = findViewById(R.id.btnDownloadPaddleNcnn)
        btnDownloadIndra = findViewById(R.id.btnDownloadIndra)
        btnRunAll = findViewById(R.id.btnRunAll)
        btnCopy = findViewById(R.id.btnCopy)
        btnImportLode = findViewById(R.id.btnImportLode)
        btnGalleryCompare = findViewById(R.id.btnGalleryCompare)

        tvDevice.text = MemoryMetrics.deviceSummary(this).formatLine()
        manifest = try { CipdRangeDownloader.loadManifest(this) } catch (_: Exception) { null }
        buildScriptCheckboxes()
        refreshStatus()

        btnDownloadSelected.setOnClickListener {
            val selected = scriptCheckboxes.filterValues { it.isChecked }.keys
            downloadPacks(selected)
        }
        btnDownloadAll.setOnClickListener {
            val all = manifest?.scripts?.keys ?: emptySet()
            scriptCheckboxes.values.forEach { it.isChecked = true }
            downloadPacks(all)
        }
        btnDeleteAll.setOnClickListener { deleteAllModels() }
        btnDownloadPaddle.setOnClickListener { downloadPaddleModels() }
        btnDownloadPaddleNcnn.setOnClickListener { downloadPaddleNcnnModels() }
        btnDownloadIndra.setOnClickListener { confirmAndDownloadIndraModels() }
        btnRunAll.setOnClickListener { runAllBenchmarks() }
        btnCopy.setOnClickListener { copyResults() }
        btnImportLode.setOnClickListener {
            pickLodeZip.launch(arrayOf("application/zip", "application/octet-stream", "*/*"))
        }
        btnGalleryCompare.setOnClickListener {
            pickGalleryImage.launch(arrayOf("image/*"))
        }
    }

    override fun onDestroy() {
        uiScope.cancel()
        super.onDestroy()
    }

    private fun buildScriptCheckboxes() {
        llScripts.removeAllViews()
        scriptCheckboxes.clear()
        val m = manifest ?: return

        val baseRow = TextView(this).apply {
            val mb = m.base.totalBytes / 1048576.0
            val state = if (CipdRangeDownloader.isBasePresent(this@MainActivity)) "OK" else "missing"
            text = String.format(Locale.US, "[x] Base / Latin (required) — %.2f MiB [%s]", mb, state)
            textSize = 11f
            setPadding(4, 2, 4, 2)
        }
        llScripts.addView(baseRow)

        val defaultChecked = setOf("Cyrl", "Grek")
        val installed = CipdRangeDownloader.installedScripts(this)

        for ((key, pack) in m.scripts) {
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            val mb = pack.totalBytes / 1048576.0
            val isInst = key in installed
            val cb = CheckBox(this).apply {
                text = String.format(Locale.US, "%s (%.2f MiB)%s", key, mb, if (isInst) " [OK]" else "")
                textSize = 11f
                isChecked = key in defaultChecked || isInst
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            }
            val delBtn = Button(this).apply {
                text = "Del"
                textSize = 10f
                isEnabled = isInst
                setPadding(8, 0, 8, 0)
                setOnClickListener { deleteSingleScript(key) }
            }
            row.addView(cb)
            row.addView(delBtn)
            llScripts.addView(row)
            scriptCheckboxes[key] = cb
        }

        val allMb = m.allUniqueTotalBytes / 1048576.0
        btnDownloadAll.text = String.format(Locale.US, "All (%.1f MiB)", allMb)
    }

    private fun setBusy(isBusy: Boolean, status: String? = null) {
        busy = isBusy
        btnDownloadSelected.isEnabled = !isBusy
        btnDownloadAll.isEnabled = !isBusy
        btnDeleteAll.isEnabled = !isBusy
        btnDownloadPaddle.isEnabled = !isBusy
        btnDownloadPaddleNcnn.isEnabled = !isBusy
        btnDownloadIndra.isEnabled = !isBusy
        btnRunAll.isEnabled = !isBusy
        btnImportLode.isEnabled = !isBusy
        btnGalleryCompare.isEnabled = !isBusy
        if (status != null) tvStatus.text = status
    }

    private fun refreshStatus() {
        val baseOk = CipdRangeDownloader.isBasePresent(this)
        val installed = CipdRangeDownloader.installedScripts(this)
        val paddleReady = PaddleModelDownloader.areModelsPresent(this)
        val paddleNcnnReady = PaddleNcnnDownloader.areModelsPresent(this)
        val indraReady = IndraModelDownloader.areModelsPresent(this)
        val lodeReady = LodeBenchEngine(this).isInstalled()
        tvStatus.text = "ScreenAI: base=${if (baseOk) "OK" else "missing"}, packs=${installed.size} | ORT: ${if (paddleReady) "OK" else "missing"} | NCNN: ${if (paddleNcnnReady) "OK" else "missing"} | Indra: ${if (indraReady) "OK" else "missing"} | LODE: ${if (lodeReady) "OK" else "not imported"}"
    }

    private fun confirmAndDownloadIndraModels() {
        if (busy) return
        AlertDialog.Builder(this)
            .setTitle("IndraOCR Weights Licence")
            .setMessage(
                "IndraOCR weights (datalab-to/indra-ocr) are licensed under the modified AI Pubs Open RAIL-M licence:\n\n" +
                    "• Allowed for personal/research use and companies under US\$20M revenue.\n" +
                    "• Competitors of Datalab are excluded.\n" +
                    "• Outputs generated by the weights fall under the same licence.\n\n" +
                    "The full LICENSE file will be saved alongside the weights (~5.4 MiB total). Continue?"
            )
            .setNegativeButton("Cancel", null)
            .setPositiveButton("Accept & download") { _, _ -> downloadIndraModels() }
            .show()
    }

    private fun downloadIndraModels() {
        if (busy) return
        setBusy(true, "Downloading IndraOCR models from Hugging Face (SHA-256 verified)...")
        uiScope.launch {
            try {
                val summary = withContext(Dispatchers.IO) {
                    IndraModelDownloader.downloadAll(this@MainActivity) { msg ->
                        runOnUiThread { tvStatus.text = msg }
                    }
                }
                val msg = String.format(
                    Locale.US,
                    "IndraOCR ready: %d files (%.2f MiB, LICENSE stored) verified in %d ms.",
                    summary.fileCount,
                    summary.totalBytes / 1048576.0,
                    summary.elapsedMs,
                )
                setBusy(false, msg)
            } catch (t: Throwable) {
                setBusy(false, "Indra download failed: ${t.message}")
            }
        }
    }

    private fun downloadPaddleNcnnModels() {
        if (busy) return
        setBusy(true, "Downloading Paddle NCNN models from ocr-models-v1 (SHA-256 verified)...")
        uiScope.launch {
            try {
                val summary = withContext(Dispatchers.IO) {
                    PaddleNcnnDownloader.downloadAll(this@MainActivity) { msg ->
                        runOnUiThread { tvStatus.text = msg }
                    }
                }
                val msg = String.format(
                    Locale.US,
                    "Paddle NCNN ready: %d packs / %d files (%.2f MiB) verified in %d ms.",
                    summary.componentCount,
                    summary.fileCount,
                    summary.totalBytes / 1048576.0,
                    summary.elapsedMs,
                )
                setBusy(false, msg)
            } catch (t: Throwable) {
                setBusy(false, "Paddle NCNN download failed: ${t.message}")
            }
        }
    }

    private fun downloadPaddleModels() {
        if (busy) return
        setBusy(true, "Downloading Paddle ONNX models from Hugging Face (SHA-256 verified)...")
        uiScope.launch {
            try {
                val summary = withContext(Dispatchers.IO) {
                    PaddleModelDownloader.downloadAll(this@MainActivity) { msg ->
                        runOnUiThread { tvStatus.text = msg }
                    }
                }
                val msg = String.format(
                    Locale.US,
                    "Paddle ONNX ready: %d files (%.2f MiB) verified in %d ms.",
                    summary.fileCount,
                    summary.totalBytes / 1048576.0,
                    summary.elapsedMs,
                )
                setBusy(false, msg)
            } catch (t: Throwable) {
                setBusy(false, "Paddle download failed: ${t.message}")
            }
        }
    }

    private fun downloadPacks(scriptKeys: Collection<String>) {
        if (busy) return
        setBusy(true, "Downloading Base + ${scriptKeys.size} script packs via CIPD Range...")
        uiScope.launch {
            try {
                val summary = withContext(Dispatchers.IO) {
                    CipdRangeDownloader.downloadPacks(this@MainActivity, scriptKeys) { msg ->
                        runOnUiThread { tvStatus.text = msg }
                    }
                }
                buildScriptCheckboxes()
                val msg = String.format(
                    Locale.US,
                    "Verified %d files (%.2f MiB fetched / %.2f MiB total) in %d ms.",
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

    private fun deleteSingleScript(scriptKey: String) {
        if (busy) return
        ScreenAiNative.nativeUninit()
        ScreenAiNative.nativeMalloptPurge()
        val deleted = CipdRangeDownloader.deleteScripts(this, setOf(scriptKey))
        buildScriptCheckboxes()
        refreshStatus()
        Toast.makeText(this, "Deleted $scriptKey ($deleted files)", Toast.LENGTH_SHORT).show()
    }

    private fun deleteAllModels() {
        if (busy) return
        ScreenAiNative.nativeUninit()
        ScreenAiNative.nativeMalloptPurge()
        CipdRangeDownloader.deleteAllModels(this)
        PaddleModelDownloader.deleteModels(this)
        PaddleNcnnDownloader.deleteModels(this)
        IndraModelDownloader.deleteModels(this)
        LodeBenchEngine(this).deleteModels()
        buildScriptCheckboxes()
        refreshStatus()
        Toast.makeText(this, "Deleted all local models", Toast.LENGTH_SHORT).show()
    }

    private fun runAllBenchmarks() {
        if (busy) return
        if (!CipdRangeDownloader.isBasePresent(this)) {
            Toast.makeText(this, "Download ScreenAI models first", Toast.LENGTH_SHORT).show()
            return
        }
        setBusy(true, "Running ScreenAI × ML Kit × LODE benchmark suite...")
        uiScope.launch {
            try {
                val report = withContext(Dispatchers.IO) {
                    BenchRunner.runAll(this@MainActivity) { msg ->
                        runOnUiThread { tvStatus.text = msg }
                    }
                }
                etResults.setText(report)
                setBusy(false, "Done! Tap 'Copy results' to copy the Markdown report.")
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
            refreshStatus()
            if (res.isSuccess) {
                setBusy(false, "LODE models imported (${res.getOrNull()} files).")
            } else {
                setBusy(false, "LODE import failed: ${res.exceptionOrNull()?.message}")
            }
        }
    }

    private fun runGallerySideBySide(uri: Uri) {
        if (busy) return
        setBusy(true, "Running side-by-side OCR (ScreenAI × ML Kit × LODE)...")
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
                        val saText = if (CipdRangeDownloader.isBasePresent(this@MainActivity) &&
                            ScreenAiNative.ensureLoaded(this@MainActivity)
                        ) {
                            ScreenAiNative.configureEnv(2, 2, sharedModel = true, sharedWeightsCache = true, recBatch = 4, enabledScripts = null)
                            ScreenAiNative.nativeInit(CipdRangeDownloader.modelsDir(this@MainActivity).absolutePath)
                            ScreenAiNative.nativeSetLightMode(false)
                            val rgba = ScreenAiNative.bitmapToRgbaBytes(bmp)
                            val t0 = System.nanoTime()
                            val pb = ScreenAiNative.nativePerformOcr(rgba, bmp.width, bmp.height)
                            val ms = (System.nanoTime() - t0) / 1e6
                            ScreenAiNative.nativeUninit()
                            ScreenAiNative.nativeMalloptPurge()
                            val lines = if (pb != null) ScreenAiNative.decodeVisualAnnotationLines(pb) else emptyList()
                            "### ScreenAI (${"%.0f".format(Locale.US, ms)} ms, ${lines.size} lines)\n" + lines.joinToString("\n")
                        } else {
                            "### ScreenAI\n(models not downloaded)"
                        }

                        val mlText = try {
                            val ml = MlKitBenchEngine()
                            ml.init()
                            val t0 = System.nanoTime()
                            val lines = ml.recognize(bmp)
                            val ms = (System.nanoTime() - t0) / 1e6
                            ml.closeAndPurge()
                            "### ML Kit Latin (${"%.0f".format(Locale.US, ms)} ms, ${lines.size} lines)\n" + lines.joinToString("\n")
                        } catch (t: Throwable) {
                            "### ML Kit Latin\nError: ${t.message}"
                        }

                        val lode = LodeBenchEngine(this@MainActivity)
                        val lodeText = if (lode.isInstalled()) {
                            if (lode.init()) {
                                val t0 = System.nanoTime()
                                val lines = lode.recognize(bmp)
                                val ms = (System.nanoTime() - t0) / 1e6
                                lode.destroyAndPurge()
                                "### LODE (${"%.0f".format(Locale.US, ms)} ms, ${lines.size} lines)\n" + lines.joinToString("\n")
                            } else {
                                "### LODE\n(init failed)"
                            }
                        } else {
                            "### LODE\n(not imported)"
                        }

                        "## Gallery Side-by-Side (${bmp.width}x${bmp.height})\n\n$saText\n\n---\n\n$mlText\n\n---\n\n$lodeText"
                    } finally {
                        bmp.recycle()
                    }
                }
                etResults.setText(report)
                setBusy(false, "Gallery side-by-side complete.")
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
