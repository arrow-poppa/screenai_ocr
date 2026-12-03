// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

import android.graphics.Bitmap
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.TextRecognizer
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

/**
 * Official bundled ML Kit Latin text recognizer (`com.google.mlkit:text-recognition:16.0.1`).
 */
class MlKitBenchEngine {
    private var recognizer: TextRecognizer? = null

    fun init() {
        if (recognizer == null) {
            recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
        }
    }

    suspend fun recognize(bitmap: Bitmap): List<String> {
        val client = recognizer ?: error("MlKitBenchEngine not initialized")
        val image = InputImage.fromBitmap(bitmap, 0)
        return suspendCancellableCoroutine { cont ->
            client.process(image)
                .addOnSuccessListener { result ->
                    val lines = ArrayList<String>()
                    for (block in result.textBlocks) {
                        for (line in block.lines) {
                            lines.add(line.text)
                        }
                    }
                    if (cont.isActive) cont.resume(lines)
                }
                .addOnFailureListener { e ->
                    if (cont.isActive) cont.resumeWithException(e)
                }
        }
    }

    fun closeOnly() {
        recognizer?.close()
        recognizer = null
    }

    fun closeAndPurge(): Int {
        closeOnly()
        return ScreenAiNative.nativeMalloptPurge()
    }
}
