package ly.anoma.hex.speech

import android.content.Context
import android.os.BatteryManager
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import ly.anoma.hex.ServerSettingsStore
import java.util.Locale

/** Fixed built-in comparison for Parakeet TDT 0.6B v3 against the configured speech server.
 * Uses only the bundled public-domain sample clip (speed-test.wav) cut at clean pauses into 2.5 s, 5 s, 8 s and 11 s
 * clips, never user audio or text. Shows text, wait seconds and word errors for phone beside server. */
internal object SpeechCompare {
    internal data class ClipSpec(val title: String, val samples: Int, val reference: String)

    /** Full 11.0 s bundled public-domain JFK sample (speed-test.wav). */
    internal const val REFERENCE =
        "And so my fellow Americans ask not what your country can do for you ask what you can do for your country"

    internal val CLIPS = listOf(
        ClipSpec("2.5 s clip", 40_000, "And so my fellow Americans"),
        ClipSpec("5 s clip", 80_000, "And so my fellow Americans ask not"),
        ClipSpec("8 s clip", 128_000, "And so my fellow Americans ask not what your country can do for you"),
        ClipSpec("11 s clip", 176_000, REFERENCE),
    )

    internal data class Side(val label: String, val coldMs: Long?, val warmMs: Long, val errors: Int, val words: Int,
                             val text: String = "", val note: String? = null)

    internal data class ClipComparison(val title: String, val local: Side, val server: Side?)

    internal data class BatteryDelta(val microAmpHours: Int?, val percentDrop: Int?)

    internal data class ComparisonResult(val clips: List<ClipComparison>, val battery: BatteryDelta?)

    private val runningState = MutableStateFlow(false)
    val running: StateFlow<Boolean> = runningState

    private val summaryState = MutableStateFlow<String?>(null)
    val summary: StateFlow<String?> = summaryState

    internal fun normalizeWords(text: String): List<String> =
        text.lowercase(Locale.ROOT)
            .replace(Regex("[^a-z0-9' ]+"), " ")
            .trim()
            .split(Regex("\\s+"))
            .filter { it.isNotEmpty() }

    /** Word-level Levenshtein edit distance between normalized reference and hypothesis. */
    internal fun wordErrors(reference: String, hypothesis: String): Int {
        val a = normalizeWords(reference)
        val b = normalizeWords(hypothesis)
        if (a.isEmpty()) return b.size
        if (b.isEmpty()) return a.size
        var prev = IntArray(b.size + 1) { it }
        var cur = IntArray(b.size + 1)
        for (i in 1..a.size) {
            cur[0] = i
            for (j in 1..b.size) {
                val cost = if (a[i - 1] == b[j - 1]) 0 else 1
                cur[j] = minOf(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            }
            val tmp = prev; prev = cur; cur = tmp
        }
        return prev[b.size]
    }

    private fun formatClip(clip: ClipComparison, lines: MutableList<String>) {
        lines += "${clip.title}:"
        val cold = clip.local.coldMs?.let { String.format(Locale.ROOT, "cold %.2fs, ", it / 1000.0) } ?: ""
        lines += String.format(Locale.ROOT, "  Phone: %swarm %.2fs (%d/%d err) \"%s\"",
            cold, clip.local.warmMs / 1000.0, clip.local.errors, clip.local.words, clip.local.text)
        clip.server?.let { srv ->
            lines += if (srv.note != null) "  Server: ${srv.note}"
            else String.format(Locale.ROOT, "  Server: %.2fs (%d/%d err) \"%s\"",
                srv.warmMs / 1000.0, srv.errors, srv.words, srv.text)
        }
    }

    internal fun formatComparison(result: ComparisonResult): String {
        val lines = ArrayList<String>()
        result.clips.forEach { formatClip(it, lines) }
        result.battery?.let { b ->
            val parts = ArrayList<String>()
            if (b.microAmpHours != null && b.microAmpHours > 0) {
                parts += String.format(Locale.ROOT, "%.1f mAh", b.microAmpHours / 1000.0)
            }
            if (b.percentDrop != null && b.percentDrop > 0) {
                parts += "${b.percentDrop}%"
            }
            if (parts.isNotEmpty()) lines += "Battery used: ${parts.joinToString(" / ")}"
        }
        return lines.joinToString("\n")
    }

    private fun readBattery(app: Context): Pair<Int?, Int?> {
        val bm = app.getSystemService(BatteryManager::class.java) ?: return null to null
        val charge = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER)
            .takeIf { it > 0 && it != Int.MIN_VALUE }
        val pct = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
            .takeIf { it in 0..100 }
        return charge to pct
    }

    private fun runServerClip(app: Context, dest: ly.anoma.hex.ServerDestination, pcm: ShortArray, ref: String): Side {
        val refWords = normalizeWords(ref).size
        val start = System.nanoTime()
        val heard = ServerSpeech(app).decode(dest, pcm, pcm.size, 0L) { false }
        val elapsedMs = (System.nanoTime() - start) / 1_000_000L
        val text = heard.text?.trim().orEmpty()
        return if (text.isEmpty()) {
            Side("Server", null, elapsedMs, refWords, refWords, "", heard.note ?: "No text returned.")
        } else {
            Side("Server", null, elapsedMs, wordErrors(ref, text), refWords, text)
        }
    }

    fun run(app: Context): String {
        synchronized(this) {
            if (runningState.value) return summaryState.value ?: ""
            runningState.value = true
        }
        try {
            LocalSample.cancel()
            val clip = app.assets.open("speed-test.wav").use { it.readBytes() }
            val fullPcm = ly.anoma.hex.diagnostics.wavSamples(clip)
                ?: return finish("Couldn’t open the built-in sample.")
            val slices = CLIPS.map { fullPcm.copyOf(minOf(it.samples, fullPcm.size)) }
            val (chargeBefore, pctBefore) = readBattery(app)

            val localResults = SpeechModel.measureParakeetV3Clips(app, slices)
                ?: return finish("Couldn’t run Parakeet v3 on this phone. Check available memory.")

            val serverDest = ServerSettingsStore.active(app)
                ?: ServerSettingsStore.read(app).destination.takeIf { ly.anoma.hex.validServerUrl(it.url) && it.model.isNotBlank() }

            val comparisons = CLIPS.indices.map { i ->
                val spec = CLIPS[i]
                val refWords = normalizeWords(spec.reference).size
                val loc = localResults[i]
                val localSide = Side(
                    label = "Phone",
                    coldMs = loc.coldMs,
                    warmMs = loc.warmMs,
                    errors = wordErrors(spec.reference, loc.text),
                    words = refWords,
                    text = loc.text,
                )
                val serverSide = serverDest?.let { runServerClip(app, it, slices[i], spec.reference) }
                ClipComparison(spec.title, localSide, serverSide)
            }

            val (chargeAfter, pctAfter) = readBattery(app)
            val battery = BatteryDelta(
                microAmpHours = if (chargeBefore != null && chargeAfter != null) (chargeBefore - chargeAfter).coerceAtLeast(0) else null,
                percentDrop = if (pctBefore != null && pctAfter != null) (pctBefore - pctAfter).coerceAtLeast(0) else null,
            )

            return finish(formatComparison(ComparisonResult(comparisons, battery)))
        } catch (_: Throwable) {
            return finish("Comparison failed. Check memory and network.")
        }
    }

    private fun finish(text: String): String {
        summaryState.value = text
        runningState.value = false
        return text
    }
}
