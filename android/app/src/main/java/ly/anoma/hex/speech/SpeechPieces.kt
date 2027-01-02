package ly.anoma.hex.speech

import kotlin.math.sqrt

/** A block counts as voiced above this RMS (−48 dBFS). */
internal const val VOICED_RMS = .004

internal fun rms(pcm: ShortArray, from: Int, to: Int): Double {
    var energy = 0.0
    for (i in from until to) energy += pcm[i].toDouble() * pcm[i]
    return sqrt(energy / maxOf(1, to - from)) / 32768.0
}

/** How long one piece of a recording may get. From [minMs] on it ends at a clear pause ([LONG_PAUSE_MS]), from
 * [softMs] on at any short one ([SHORT_PAUSE_MS]), and at [maxMs] at the quietest moment since [softMs]. */
internal class PieceLimits(val minMs: Int, val softMs: Int, val maxMs: Int) {
    companion object {
        const val LONG_PAUSE_MS = 700
        const val SHORT_PAUSE_MS = 240
        /** The phone's models: always inside Whisper's 30 s window. On 20 minutes of read speech in two long recordings
         * Small got 85 of 3,499 words wrong this way, and 106 in pieces of 40 to 60 s. */
        val Phone = PieceLimits(16_000, 22_000, 29_000)
        /** A speech server: fewer joins, and always under the five minutes the owner's server takes in one file. */
        val Server = PieceLimits(120_000, 240_000, 285_000)
    }
}

/** Cuts a recording of any length into pieces at its pauses, fed its blocks in order, so no word is split and every
 * sample belongs to exactly one piece. */
internal class SpeechPieces(private val limits: PieceLimits, private val rate: Int = 16_000) {
    /** Where the piece being recorded starts. */
    var start = 0
        private set
    private var quietFrom = -1
    private var quietest = -1
    private var quietestLevel = Double.MAX_VALUE
    // About 200 ms, so a forced cut finds a gap between words rather than the closure inside a "t".
    private val recent = ArrayDeque<Triple<Int, Int, Double>>()

    private fun samples(ms: Int) = (rate.toLong() * ms / 1000).toInt()

    /** Returns where the piece from [start] ends once this block settles it, else null. */
    fun block(at: Int, n: Int, level: Double): Int? {
        val end = at + n
        val length = end - start
        if (level > VOICED_RMS) quietFrom = -1 else if (quietFrom < 0) quietFrom = at
        val quiet = if (quietFrom < 0) 0 else end - quietFrom
        recent.addLast(Triple(at, end, level))
        if (recent.size > 5) recent.removeFirst()
        if (length >= samples(limits.softMs) && recent.size == 5) {
            val mean = recent.sumOf { it.third } / recent.size
            if (mean < quietestLevel) { quietestLevel = mean; quietest = (recent.first().first + end) / 2 }
        }
        return when {
            length >= samples(limits.minMs) && quiet >= samples(PieceLimits.LONG_PAUSE_MS) -> cut(quietFrom + quiet / 2, end)
            length >= samples(limits.softMs) && quiet >= samples(PieceLimits.SHORT_PAUSE_MS) -> cut(quietFrom + quiet / 2, end)
            length >= samples(limits.maxMs) -> cut(if (quietest > start) quietest else end, end)
            else -> null
        }
    }

    private fun cut(at: Int, end: Int): Int {
        start = at
        quietFrom = if (quietFrom in 0 until end) maxOf(quietFrom, at) else -1
        quietest = -1; quietestLevel = Double.MAX_VALUE
        recent.clear()
        return at
    }

    companion object {
        /** All the pieces of a finished recording [count] samples long, read a block at a time. */
        fun all(count: Int, limits: PieceLimits, rate: Int = 16_000, read: (Int, Int) -> ShortArray): List<IntRange> {
            val pieces = SpeechPieces(limits, rate)
            val found = ArrayList<IntRange>()
            val block = rate / 25
            var at = 0
            while (at < count) {
                val page = read(at, minOf(count, at + block * 250))
                if (page.isEmpty()) break
                var i = 0
                while (i < page.size) {
                    val n = minOf(block, page.size - i)
                    val from = pieces.start
                    pieces.block(at + i, n, rms(page, i, i + n))?.let { found += from until it }
                    i += n
                }
                at += page.size
            }
            if (pieces.start < count) found += pieces.start until count
            return found
        }

        /** What a model hears of one piece: the speech and its margins ([speechSpan]), at least 1.1 s with zeros after
         * it. Null without speech. */
        fun speech(pcm: ShortArray, rate: Int = 16_000): ShortArray? {
            val edges = SpeechEdges(rate)
            val block = rate / 25
            var voiced = 0
            for (at in pcm.indices step block) {
                val n = minOf(block, pcm.size - at)
                val loud = rms(pcm, at, at + n) > VOICED_RMS
                if (loud) voiced += n
                edges.block(at, n, loud)
            }
            if (voiced < rate / 10 || pcm.size < rate / 4) return null
            val span = speechSpan(edges.first, edges.last, pcm.size, rate)
            val kept = span.last + 1 - span.first
            return pcm.copyInto(ShortArray(maxOf(kept, rate + rate / 10)), 0, span.first, span.last + 1)
        }

        /** Keeps the whole uncut recording piece, padding only with trailing zeros when shorter than 1.1 s. */
        fun prepare(pcm: ShortArray, rate: Int = 16_000): ShortArray {
            val minSamples = rate + rate / 10
            return if (pcm.size >= minSamples) pcm else pcm.copyInto(ShortArray(minSamples))
        }

        /** The pieces' words as one text; Chinese is written without spaces between sentences. */
        fun join(texts: List<String>, language: DictationLanguage) =
            texts.map(String::trim).filter(String::isNotEmpty).joinToString(if (language.code.startsWith("zh")) "" else " ")
    }
}
