package ly.anoma.hex.keyboard

import java.text.Normalizer
import java.util.Locale
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

internal enum class SwipeMissCause { InStrip, OutOfVocab, EndpointOffset, ShapeOrFreq, DeletedUnsure }

internal data class SwipeReportMode(
    val mode: String,
    val total: Int,
    val misread: Int,
    val picked: Int,
    val replaced: Int,
    val deleted: Int,
) {
    val misreadRate: Double get() = if (total > 0) misread.toDouble() / total else 0.0
}

internal data class SwipeReportEntry(
    val sign: SwipeSign,
    val word: String,
    val became: String,
    val place: Int,
    val startOff: Double?,
    val endOff: Double?,
    val widthDp: Int,
    val mode: String,
    val day: String,
)

internal data class SwipeLmReportTiming(
    val tried: Int,
    val inTime: Int,
    val timedOut: Int,
)

internal data class ParsedSwipeReport(
    val version: String,
    val since: String,
    val modes: List<SwipeReportMode>,
    val entries: List<SwipeReportEntry>,
    val swipeLm: SwipeLmReportTiming? = null,
)

internal data class SwipeReportSummary(
    val totalSwipes: Int,
    val totalMisread: Int,
    val confirmedEntries: Int,
    val inStrip: Int,
    val endpointOffset: Int,
    val outOfVocab: Int,
    val shapeOrFreq: Int,
    val lmCeilingPp: Double,
    val offsetCeilingPp: Double,
    val oovCeilingPp: Double,
    val medianStartOff: Double?,
    val medianEndOff: Double?,
    val verdict: String,
)

internal object SwipeReportReader {
    private val headerRe = Regex("""^Hex swipe report,\s+Hex\s+(.+?),\s+since\s+(\S+)\s*$""")
    private val modeRe = Regex(
        """^(.+?):\s+(\d+)\s+swipes,\s+(\d+)\s+misread\s+\(([0-9.]+)%\):\s+""" +
            """(\d+)\s+picked another word \(sure\),\s+""" +
            """(\d+)\s+deleted and replaced \(likely\)\.\s+""" +
            """(\d+)\s+only deleted \(unsure, not counted\)\.\s*$"""
    )
    private val lmRe = Regex(
        """^Larger swipe language model:\s+(\d+)\s+swipes tried,\s+(\d+)\s+in time,\s+(\d+)\s+over 50 ms \(old way answered\)\.\s*$"""
    )
    private val entryRe = Regex(
        """^(.+?)\s+(?:→|->)\s+(.+?)\s+·\s+""" +
            """(picked another word \(sure\)|deleted it and wrote another \(likely\)|only deleted it \(unsure\))\s+·\s+""" +
            """(?:(choice (\d+) in the strip|not in the strip)\s+·\s+)?""" +
            """start\s+([0-9.]+|\?),\s+end\s+([0-9.]+|\?)\s+·\s+""" +
            """(\d+)\s+dp,\s+(.+?)\s+·\s+(\S+)\s*$"""
    )
    private val signByLabel = SwipeSign.entries.associateBy { it.label }

    fun parse(text: String): ParsedSwipeReport? {
        val lines = text.lineSequence().map(String::trim).filter(String::isNotEmpty).toList()
        if (lines.isEmpty()) return null
        var version = "unknown"
        var since = "unknown"
        val modes = ArrayList<SwipeReportMode>()
        val entries = ArrayList<SwipeReportEntry>()
        var swipeLm: SwipeLmReportTiming? = null
        for (line in lines) {
            val hm = headerRe.matchEntire(line)
            if (hm != null) {
                version = hm.groupValues[1]
                since = hm.groupValues[2]
                continue
            }
            val lm = lmRe.matchEntire(line)
            if (lm != null) {
                swipeLm = SwipeLmReportTiming(
                    tried = lm.groupValues[1].toInt(),
                    inTime = lm.groupValues[2].toInt(),
                    timedOut = lm.groupValues[3].toInt(),
                )
                continue
            }
            val mm = modeRe.matchEntire(line)
            if (mm != null) {
                modes += SwipeReportMode(
                    mode = mm.groupValues[1],
                    total = mm.groupValues[2].toInt(),
                    misread = mm.groupValues[3].toInt(),
                    picked = mm.groupValues[5].toInt(),
                    replaced = mm.groupValues[6].toInt(),
                    deleted = mm.groupValues[7].toInt(),
                )
                continue
            }
            val em = entryRe.matchEntire(line)
            if (em != null) {
                val sign = signByLabel[em.groupValues[3]] ?: continue
                val becameRaw = em.groupValues[2].trim()
                val became = if (becameRaw == "(nothing)") "" else becameRaw
                val place = em.groupValues[5].toIntOrNull() ?: 0
                entries += SwipeReportEntry(
                    sign = sign,
                    word = em.groupValues[1].trim(),
                    became = became,
                    place = place,
                    startOff = em.groupValues[6].toDoubleOrNull(),
                    endOff = em.groupValues[7].toDoubleOrNull(),
                    widthDp = em.groupValues[8].toInt(),
                    mode = em.groupValues[9].trim(),
                    day = em.groupValues[10].trim(),
                )
            }
        }
        if (modes.isEmpty() && entries.isEmpty()) return null
        return ParsedSwipeReport(version, since, modes, entries, swipeLm)
    }

    fun classify(entry: SwipeReportEntry, inVocab: (String) -> Boolean, offsetThreshold: Double = 0.6): SwipeMissCause {
        if (entry.sign == SwipeSign.Deleted || entry.became.isEmpty()) return SwipeMissCause.DeletedUnsure
        if (entry.place > 0) return SwipeMissCause.InStrip
        val norm = Normalizer.normalize(entry.became.lowercase(Locale.ROOT).replace('\u2019', '\''), Normalizer.Form.NFC)
        if (!inVocab(norm)) return SwipeMissCause.OutOfVocab
        val farStart = entry.startOff != null && entry.startOff >= offsetThreshold
        val farEnd = entry.endOff != null && entry.endOff >= offsetThreshold
        return if (farStart || farEnd) SwipeMissCause.EndpointOffset else SwipeMissCause.ShapeOrFreq
    }

    fun summarize(report: ParsedSwipeReport, inVocab: (String) -> Boolean, offsetThreshold: Double = 0.6): SwipeReportSummary {
        val totalSwipes = report.modes.sumOf { it.total }
        val totalMisread = report.modes.sumOf { it.misread }
        val confirmed = report.entries.filter { (it.sign == SwipeSign.Picked || it.sign == SwipeSign.Replaced) && it.became.isNotEmpty() }
        var inStrip = 0
        var offset = 0
        var oov = 0
        var shape = 0
        val starts = ArrayList<Double>()
        val ends = ArrayList<Double>()
        for (e in confirmed) {
            when (classify(e, inVocab, offsetThreshold)) {
                SwipeMissCause.InStrip -> inStrip++
                SwipeMissCause.EndpointOffset -> offset++
                SwipeMissCause.OutOfVocab -> oov++
                SwipeMissCause.ShapeOrFreq -> shape++
                SwipeMissCause.DeletedUnsure -> Unit
            }
            e.startOff?.let(starts::add)
            e.endOff?.let(ends::add)
        }
        val n = confirmed.size
        val overallMissPp = if (totalSwipes > 0) 100.0 * totalMisread / totalSwipes else 0.0
        val lmCeiling = if (n > 0) overallMissPp * inStrip / n else 0.0
        val offCeiling = if (n > 0) overallMissPp * offset / n else 0.0
        val oovCeiling = if (n > 0) overallMissPp * oov / n else 0.0
        val verdict = when {
            totalSwipes < 50 || n < 10 -> "collect_more"
            lmCeiling >= max(3.0, offCeiling + 1.0) -> "larger_lm_first"
            offCeiling >= max(2.5, lmCeiling + 1.0) -> "thumb_learning_first"
            else -> "close_call"
        }
        return SwipeReportSummary(
            totalSwipes = totalSwipes,
            totalMisread = totalMisread,
            confirmedEntries = n,
            inStrip = inStrip,
            endpointOffset = offset,
            outOfVocab = oov,
            shapeOrFreq = shape,
            lmCeilingPp = lmCeiling,
            offsetCeilingPp = offCeiling,
            oovCeilingPp = oovCeiling,
            medianStartOff = median(starts),
            medianEndOff = median(ends),
            verdict = verdict,
        )
    }

    fun wilsonInterval(k: Int, n: Int, z: Double = 1.96): Pair<Double, Double> {
        if (n <= 0) return 0.0 to 0.0
        val p = k.toDouble() / n
        val denom = 1.0 + z * z / n
        val center = (p + z * z / (2.0 * n)) / denom
        val half = z * sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
        return max(0.0, center - half) to min(1.0, center + half)
    }

    fun swipesNeededForMargin(rate: Double, margin: Double = 0.03, z: Double = 1.96): Int {
        val p = rate.coerceIn(0.05, 0.95)
        return ceil((z * z * p * (1.0 - p)) / (margin * margin)).toInt()
    }

    fun redactedSummary(report: ParsedSwipeReport, summary: SwipeReportSummary): String = buildString {
        append("Swipe report summary (redacted, Hex ").append(report.version).append(", since ").append(report.since).append(")\n")
        for (m in report.modes) {
            val (lo, hi) = wilsonInterval(m.misread, m.total)
            append(String.format(Locale.ROOT, "%s: %d swipes, %d misread (%.1f%%, 95%% CI %.1f-%.1f%%)\n",
                m.mode, m.total, m.misread, 100.0 * m.misreadRate, 100.0 * lo, 100.0 * hi))
        }
        append(String.format(Locale.ROOT,
            "Confirmed misses=%d: in_strip=%d (<= +%.1f pp), endpoint_offset=%d (<= +%.1f pp), oov=%d (<= +%.1f pp), shape_or_freq=%d | verdict=%s",
            summary.confirmedEntries, summary.inStrip, summary.lmCeilingPp, summary.endpointOffset, summary.offsetCeilingPp,
            summary.outOfVocab, summary.oovCeilingPp, summary.shapeOrFreq, summary.verdict))
    }

    private fun median(values: List<Double>): Double? {
        if (values.isEmpty()) return null
        val sorted = values.sorted()
        return sorted[sorted.size / 2]
    }
}
