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

    /**
     * Order-independent line-matched CER:
     * Splits [reference] into non-empty normalized GT lines and [hypLines] into non-empty
     * normalized hypothesis lines, greedily matches pairs by lowest edit distance (1-to-1),
     * counts unmatched GT lines as deletions and unmatched hypothesis lines as insertions,
     * and divides total edit cost by total GT characters.
     */
    fun lineMatchedCer(reference: String, hypLines: List<String>): Double {
        val gtLines = reference.split('\n').map { normalize(it) }.filter { it.isNotEmpty() }
        val hLines = hypLines.flatMap { it.split('\n') }.map { normalize(it) }.filter { it.isNotEmpty() }
        if (gtLines.isEmpty()) return if (hLines.isEmpty()) 0.0 else 1.0
        val totalGtChars = gtLines.sumOf { it.length }
        if (totalGtChars == 0) return if (hLines.isEmpty()) 0.0 else 1.0

        data class PairCost(val gi: Int, val hi: Int, val dist: Int, val ratio: Double)

        val pairs = ArrayList<PairCost>(gtLines.size * hLines.size)
        for (gi in gtLines.indices) {
            val g = gtLines[gi]
            for (hi in hLines.indices) {
                val h = hLines[hi]
                val d = levenshtein(g, h)
                if (d < g.length + h.length) {
                    val denom = maxOf(g.length, h.length).toDouble()
                    pairs.add(PairCost(gi, hi, d, d.toDouble() / denom))
                }
            }
        }
        pairs.sortWith(compareBy<PairCost> { it.ratio }.thenBy { it.dist })

        val usedGt = BooleanArray(gtLines.size)
        val usedHyp = BooleanArray(hLines.size)
        var totalCost = 0

        for (p in pairs) {
            if (!usedGt[p.gi] && !usedHyp[p.hi]) {
                usedGt[p.gi] = true
                usedHyp[p.hi] = true
                totalCost += p.dist
            }
        }
        for (gi in gtLines.indices) {
            if (!usedGt[gi]) totalCost += gtLines[gi].length
        }
        for (hi in hLines.indices) {
            if (!usedHyp[hi]) totalCost += hLines[hi].length
        }
        return totalCost.toDouble() / totalGtChars.toDouble()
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
