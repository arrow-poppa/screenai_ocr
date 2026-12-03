// SPDX-License-Identifier: MPL-2.0
package dev.screenai.bench

import kotlin.math.min

object CerUtils {
    private val wsRegex = Regex("\\s+")

    fun normalize(s: String): String = wsRegex.replace(s, "")

    /** Character Error Rate (Levenshtein edit distance / ref.length) after whitespace stripping. */
    fun cer(reference: String, hypothesis: String): Double {
        val ref = normalize(reference)
        val hyp = normalize(hypothesis)
        if (ref.isEmpty()) return if (hyp.isEmpty()) 0.0 else 1.0
        val dist = levenshtein(ref, hyp)
        return dist.toDouble() / ref.length.toDouble()
    }

    fun levenshtein(a: String, b: String): Int {
        if (a == b) return 0
        if (a.isEmpty()) return b.length
        if (b.isEmpty()) return a.length
        val m = a.length
        val n = b.length
        var prev = IntArray(n + 1) { it }
        var curr = IntArray(n + 1)
        for (i in 1..m) {
            curr[0] = i
            val ca = a[i - 1]
            for (j in 1..n) {
                val cost = if (ca == b[j - 1]) 0 else 1
                curr[j] = min(min(prev[j] + 1, curr[j - 1] + 1), prev[j - 1] + cost)
            }
            val tmp = prev
            prev = curr
            curr = tmp
        }
        return prev[n]
    }
}
