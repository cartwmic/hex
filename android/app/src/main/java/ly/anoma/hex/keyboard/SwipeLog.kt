package ly.anoma.hex.keyboard

import android.content.Context
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.time.LocalDate
import java.util.Locale
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import kotlin.math.hypot
import kotlin.math.roundToInt
import kotlin.random.Random
import ly.anoma.hex.typing.KeyGrid
import ly.anoma.hex.typing.KeyPoint
import ly.anoma.hex.typing.SwipeLmOutcome
import ly.anoma.hex.typing.SwipeLmStats

/** What a person did right after a swipe, and how sure it is that the swipe was misread. */
internal enum class SwipeSign(val label: String) {
    Right("kept"),
    Picked("picked another word (sure)"),
    Replaced("deleted it and wrote another (likely)"),
    Deleted("only deleted it (unsure)"),
}

/** A finger's way over the keys ([xs], [ys] in pixels, [ms] since it went down) and the keys it was read on. */
internal class SwipePath(val xs: IntArray, val ys: IntArray, val ms: IntArray, val keys: Map<Char, KeyPoint>,
                         val pitchX: Double, val pitchY: Double, val widthDp: Int, val mode: String) {
    /** How far the path's start (or its [end]) lies from [word]'s first (or last) key, in key widths and heights. */
    fun off(word: String, end: Boolean): Double? {
        if (xs.isEmpty()) return null
        val letter = (if (end) word.lastOrNull(Char::isLetter) else word.firstOrNull(Char::isLetter)) ?: return null
        val plain = java.text.Normalizer.normalize(letter.lowercaseChar().toString(), java.text.Normalizer.Form.NFD).first()
        val key = keys[letter.lowercaseChar()] ?: keys[plain] ?: return null
        val i = if (end) xs.lastIndex else 0
        return hypot((xs[i] - key.x) / pitchX, (ys[i] - key.y) / pitchY)
    }

    companion object {
        fun of(xs: DoubleArray, ys: DoubleArray, seconds: DoubleArray, count: Int, grid: KeyGrid, widthDp: Int, mode: String) =
            SwipePath(IntArray(count) { xs[it].roundToInt() }, IntArray(count) { ys[it].roundToInt() },
                IntArray(count) { ((seconds[it] - seconds[0]) * 1000).roundToInt() }, grid.centres, grid.pitchX, grid.pitchY, widthDp, mode)
    }
}

/** One kept swipe: the word it put in, the word that became ("" when it was only deleted, [word] when it stayed), the
 * place that word had in the strip (0: not there) and the day. No words around it and no time of day. */
internal class SwipeSample(val sign: SwipeSign, val word: String, val became: String, val place: Int, val day: String, val path: SwipePath) {
    fun line(): String = listOf(sign.name, word, became, place, day, path.mode, path.widthDp, path.pitchX, path.pitchY,
        path.keys.entries.joinToString(";") { (c, p) -> "${c.code},${p.x.roundToInt()},${p.y.roundToInt()}" },
        path.xs.indices.joinToString(";") { "${path.xs[it]},${path.ys[it]},${path.ms[it]}" }).joinToString("\t")

    companion object {
        /** Null for a line cut short or damaged. */
        fun read(line: String): SwipeSample? = runCatching {
            val f = line.split('\t'); require(f.size == 11)
            fun triples(text: String) = text.split(';').map { t -> t.split(',').map(String::toInt).also { require(it.size == 3) } }
            val points = triples(f[10])
            SwipeSample(SwipeSign.valueOf(f[0]), f[1], f[2], f[3].toInt(), f[4], SwipePath(
                IntArray(points.size) { points[it][0] }, IntArray(points.size) { points[it][1] }, IntArray(points.size) { points[it][2] },
                triples(f[9]).associate { it[0].toChar() to KeyPoint(it[1].toDouble(), it[2].toDouble()) },
                f[7].toDouble(), f[8].toDouble(), f[6].toInt(), f[5]))
        }.getOrNull()
    }
}

/** Follows the last swipe until it is clear what became of it, and hands it to [keep] once. The text before the swipe is
 * held in memory only, to tell whether another word went into the same place. */
internal class SwipeWatch(private val keep: (SwipeSign, String, String, Int, SwipePath) -> Unit) {
    private class Last(val path: SwipePath, val word: String, var alternatives: List<String>, val place: String) {
        var became: String? = null
        var at = 0
        var deleted = false
    }
    private var last: Last? = null

    private fun place(before: String) = before.trimEnd(' ')
    private fun same(a: String, b: String) = a.replace('’', '\'').equals(b.replace('’', '\''), ignoreCase = true)

    /** A swipe put [word] in after [before]. */
    fun swiped(path: SwipePath, word: String, alternatives: List<String>, before: String) {
        replaced(word, place(before))
        settle()
        last = Last(path, word, alternatives, place(before))
    }
    /** The strip's order changed after the swipe went in. */
    fun offered(alternatives: List<String>) { last?.takeIf { it.became == null }?.alternatives = alternatives }
    fun picked(word: String) {
        val l = last ?: return
        if (same(word, l.word)) { l.became = null; l.at = 0; return }
        if (l.became == null) l.at = l.alternatives.indexOf(word) + 1
        l.became = word
    }
    fun deleted() { last?.deleted = true }
    fun putBack() { last?.deleted = false }
    /** A tapped word ended; [before] is the text with it. */
    fun wordEnded(before: String) {
        if (last?.deleted != true) return
        val end = before.indexOfLast { it.isLetterOrDigit() } + 1
        val start = before.substring(0, end).indexOfLast { !it.isLetterOrDigit() && it != '\'' && it != '’' } + 1
        replaced(before.substring(start, end), place(before.substring(0, start)))
    }
    private fun replaced(word: String, place: String) {
        val l = last ?: return
        if (!l.deleted || word.isEmpty() || place != l.place) return
        last = null
        val at = l.alternatives.indexOfFirst { same(it, word) } + 1
        // The same word again was a change of mind, not a misreading.
        if (same(word, l.word)) keep(SwipeSign.Right, l.word, l.word, 0, l.path) else keep(SwipeSign.Replaced, l.word, word, at, l.path)
    }
    /** Nothing more can happen to the last swipe: another follows, or its field is gone. */
    fun settle() {
        val l = last ?: return
        last = null
        val became = l.became
        when {
            l.deleted -> keep(SwipeSign.Deleted, l.word, "", 0, l.path)
            became != null -> keep(SwipeSign.Picked, l.word, became, l.at, l.path)
            else -> keep(SwipeSign.Right, l.word, l.word, 0, l.path)
        }
    }
    fun forget() { last = null }
}

/** Keyboard › Swipe report: what became of swiped words, in Hex's private storage and left out of backups, as Dictation
 * history is, while the person has it on. Every swipe is counted by mode. A misread one is kept whole; of the others
 * only one in [SHARE], picked at random, so the file can't be read back as what was written. The newest [LIMIT] of each
 * kind stay. Nothing leaves the phone unless the person copies [report], which has no paths. */
internal class SwipeLog(private val dir: File, private val disk: Executor = Executors.newSingleThreadExecutor { Thread(it, "Hex swipe report").apply { isDaemon = true } },
                        private val random: Random = Random.Default, private val today: () -> String = { LocalDate.now().toString() }) {
    val watch = SwipeWatch(::add)
    private val samples = ArrayList<SwipeSample>()
    private val counts = sortedMapOf<String, IntArray>()
    private var since = ""
    private var lmTried = 0
    private var lmInTime = 0
    private var lmTimedOut = 0
    private var loaded = false
    private var lines = 0
    /** Counts [clear]s, so a swipe still on its way to the disk is not kept after one. */
    @Volatile private var cleared = 0
    private val swipes get() = File(dir, "swipes.tsv")
    private val totals get() = File(dir, "counts.tsv")
    private val lmTotals get() = File(dir, "lm.tsv")

    @Synchronized private fun load() {
        if (loaded) return
        loaded = true
        runCatching { swipes.forEachLine { line -> lines++; SwipeSample.read(line)?.let(samples::add) } }
        runCatching { totals.forEachLine { line ->
            val f = line.split('\t')
            if (f[0] == "since") since = f[1] else counts[f[0]] = IntArray(SwipeSign.entries.size) { f[it + 1].toInt() }
        } }
        runCatching {
            if (lmTotals.isFile) {
                val f = lmTotals.readText().trim().split('\t')
                if (f.size >= 3) {
                    lmTried = f[0].toInt()
                    lmInTime = f[1].toInt()
                    lmTimedOut = f[2].toInt()
                }
            }
        }
    }

    /** Records one attempt of the optional larger swipe language model alongside the swipe report totals. */
    fun recordLm(outcome: SwipeLmOutcome) {
        val at = cleared
        disk.execute { synchronized(this) {
            if (at != cleared) return@execute
            load()
            lmTried++
            when (outcome) {
                SwipeLmOutcome.InTime -> lmInTime++
                SwipeLmOutcome.TimedOut -> lmTimedOut++
                SwipeLmOutcome.Fallback -> Unit
            }
            if (counts.isNotEmpty()) runCatching { writeLmTotals() }
        } }
    }

    private fun writeTotals() {
        replace(totals, listOf("since\t$since") + counts.map { (mode, n) -> mode + "\t" + n.joinToString("\t") })
        if (lmTried > 0) writeLmTotals()
    }

    private fun writeLmTotals() {
        replace(lmTotals, listOf("$lmTried\t$lmInTime\t$lmTimedOut"))
    }

    private fun add(sign: SwipeSign, word: String, became: String, place: Int, path: SwipePath) {
        val day = today()
        val kept = sign != SwipeSign.Right || random.nextInt(SHARE) == 0
        val at = cleared
        disk.execute { synchronized(this) {
            if (at != cleared) return@execute
            load()
            if (since.isEmpty()) since = day
            counts.getOrPut(path.mode) { IntArray(SwipeSign.entries.size) }[sign.ordinal]++
            runCatching {
                check(dir.isDirectory || dir.mkdirs())
                if (kept) {
                    val sample = SwipeSample(sign, word, became, place, day, path)
                    samples.add(sample)
                    val right = sign == SwipeSign.Right
                    if (samples.count { (it.sign == SwipeSign.Right) == right } > LIMIT)
                        samples.removeAt(samples.indexOfFirst { (it.sign == SwipeSign.Right) == right })
                    if (++lines > 2 * LIMIT + 100) { replace(swipes, samples.map(SwipeSample::line)); lines = samples.size }
                    else swipes.appendText(sample.line() + "\n")
                }
                writeTotals()
            }
        } }
    }
    private fun replace(file: File, text: List<String>) {
        val part = File(dir, file.name + ".part")
        part.writeText(text.joinToString("\n", postfix = "\n"))
        Files.move(part.toPath(), file.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
    }

    /** Everything kept goes, at once. */
    @Synchronized fun clear() {
        watch.forget(); cleared++
        samples.clear(); counts.clear(); since = ""; lmTried = 0; lmInTime = 0; lmTimedOut = 0; lines = 0; loaded = true
        dir.listFiles()?.forEach { it.delete() }
    }

    @Synchronized fun kept(): List<SwipeSample> { load(); return samples.toList() }

    /** What the person reads and may copy: the counts and the newest misread words, without paths. Null with nothing kept. */
    @Synchronized fun report(version: String): String? {
        load()
        if (counts.isEmpty()) return null
        val out = ArrayList<String>()
        out += "Hex swipe report, Hex $version, since $since"
        for ((mode, n) in counts) {
            val all = n.sum()
            val missed = n[SwipeSign.Picked.ordinal] + n[SwipeSign.Replaced.ordinal]
            out += String.format(Locale.ROOT, "%s: %d swipes, %d misread (%.1f%%): %d picked another word (sure), %d deleted and replaced (likely). %d only deleted (unsure, not counted).",
                mode, all, missed, 100.0 * missed / all, n[SwipeSign.Picked.ordinal], n[SwipeSign.Replaced.ordinal], n[SwipeSign.Deleted.ordinal])
        }
        SwipeLmStats.formatReportLine(lmTried, lmInTime, lmTimedOut)?.let { out += it }
        val missed = samples.filter { it.sign != SwipeSign.Right }.takeLast(SHOWN).asReversed()
        if (missed.isNotEmpty()) out += "Misread words, newest first. Distances are in keys, from where the swipe started and ended to the right word's first and last key:"
        for (s in missed) {
            fun far(end: Boolean) = s.path.off(s.became.ifEmpty { s.word }, end)?.let { String.format(Locale.ROOT, "%.1f", it) } ?: "?"
            out += "${s.word} → ${s.became.ifEmpty { "(nothing)" }} · ${s.sign.label} · " +
                (if (s.became.isEmpty()) "" else if (s.place > 0) "choice ${s.place} in the strip · " else "not in the strip · ") +
                "start ${far(false)}, end ${far(true)} · ${s.path.widthDp} dp, ${s.path.mode} · ${s.day}"
        }
        return out.joinToString("\n")
    }

    companion object {
        const val SHARE = 5
        const val LIMIT = 500
        private const val SHOWN = 100
        @Volatile private var shared: SwipeLog? = null
        fun of(context: Context): SwipeLog = shared ?: synchronized(this) {
            shared ?: SwipeLog(folder(context.applicationContext.noBackupFilesDir)).also { shared = it }
        }
        fun folder(noBackup: File) = File(noBackup, "swipes")
    }
}
