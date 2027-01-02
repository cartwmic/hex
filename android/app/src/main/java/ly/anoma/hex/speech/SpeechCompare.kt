package ly.anoma.hex.speech

import android.content.Context
import android.os.BatteryManager
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import ly.anoma.hex.ServerSettingsStore
import java.util.Locale

/** Fixed built-in 3-column comparison:
 *  - Column 1: Phone (Parakeet v3 CPU)
 *  - Column 2: Phone (AI chip / Whisper Turbo QNN)
 *  - Column 3: My server
 * Uses only the bundled public-domain sample clip (speed-test.wav) cut at clean pauses into 2.5 s, 5 s, 8 s and 11 s
 * clips, never user audio or text. Shows text, wait seconds and word errors for each column. */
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

    internal data class Side(
        val label: String,
        val coldMs: Long?,
        val warmMs: Long,
        val errors: Int,
        val words: Int,
        val text: String = "",
        val note: String? = null,
    )

    internal data class ClipComparison(
        val title: String,
        val local: Side,
        val npu: Side? = null,
        val server: Side? = null,
    )

    internal data class BatteryDelta(val microAmpHours: Int?, val percentDrop: Int?)

    internal data class ComparisonResult(val clips: List<ClipComparison>, val battery: BatteryDelta?)

    private val runningState = MutableStateFlow(false)
    val running: StateFlow<Boolean> = runningState

    private val resultState = MutableStateFlow<ComparisonResult?>(null)
    val result: StateFlow<ComparisonResult?> = resultState

    private val summaryState = MutableStateFlow<String?>(null)
    val summary: StateFlow<String?> = summaryState

    private val npuReportState = MutableStateFlow<String?>(null)
    /** Short privacy-safe AI-chip diagnostic report (chip, load time, clip times, error; no audio or spoken text). */
    val npuReport: StateFlow<String?> = npuReportState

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

    private fun formatSide(prefix: String, side: Side, showCold: Boolean): String {
        if (side.note != null) return "  $prefix: ${side.note}"
        val cold = if (showCold) side.coldMs?.let { String.format(Locale.ROOT, "cold %.2fs, ", it / 1000.0) } ?: "" else ""
        val warmLabel = if (showCold) "warm " else ""
        return String.format(
            Locale.ROOT,
            "  %s: %s%s%.2fs (%d/%d err) \"%s\"",
            prefix, cold, warmLabel, side.warmMs / 1000.0, side.errors, side.words, side.text,
        )
    }

    private fun formatClip(clip: ClipComparison, lines: MutableList<String>) {
        lines += "${clip.title}:"
        lines += formatSide("Phone", clip.local, showCold = true)
        clip.npu?.let { lines += formatSide("AI chip", it, showCold = true) }
        clip.server?.let { lines += formatSide("Server", it, showCold = false) }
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

    internal fun formatBattery(battery: BatteryDelta?): String? {
        val b = battery ?: return null
        val parts = ArrayList<String>()
        if (b.microAmpHours != null && b.microAmpHours > 0) {
            parts += String.format(Locale.ROOT, "%.1f mAh", b.microAmpHours / 1000.0)
        }
        if (b.percentDrop != null && b.percentDrop > 0) {
            parts += "${b.percentDrop}%"
        }
        return parts.takeIf { it.isNotEmpty() }?.let { "Battery used: ${it.joinToString(" / ")}" }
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
            Side("My server", null, elapsedMs, refWords, refWords, "", heard.note ?: "No text returned.")
        } else {
            Side("My server", null, elapsedMs, wordErrors(ref, text), refWords, text)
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
                ?: return finish(null, "Couldn’t open the built-in sample.")
            val slices = CLIPS.map { fullPcm.copyOf(minOf(it.samples, fullPcm.size)) }
            val (chargeBefore, pctBefore) = readBattery(app)

            val hasParakeet = ParakeetV3Store.installed(app) != null
            val localResults = if (hasParakeet) SpeechModel.measureParakeetV3Clips(app, slices) else null

            val hasNpu = NpuWhisperStore.installed(app) != null
            val npuResults = if (hasNpu) {
                SpeechModel.measureNpuWhisperClips(app, CLIPS.indices.map { CLIPS[it].title to slices[it] })
            } else null

            if (hasNpu) {
                npuReportState.value = NpuWhisperRecognizer.lastDiagnostics.format()
            } else {
                npuReportState.value = NpuWhisperRecognizer.Diagnostics(
                    chip = NpuWhisperRecognizer.chipSummary(),
                    qnnFound = NpuWhisperRecognizer.lastDiagnostics.qnnFound,
                    error = "AI chip model not downloaded.",
                ).format()
            }

            val serverDest = ServerSettingsStore.active(app)
                ?: ServerSettingsStore.read(app).destination.takeIf { ly.anoma.hex.validServerUrl(it.url) && it.model.isNotBlank() }

            val npuFallbackNote = NpuWhisperRecognizer.fallbackNotice.value ?: "Couldn’t run on this phone’s AI chip."
            val comparisons = CLIPS.indices.map { i ->
                val spec = CLIPS[i]
                val refWords = normalizeWords(spec.reference).size
                val localSide = when {
                    !hasParakeet -> Side("Phone (CPU)", null, 0L, 0, refWords, note = "Not downloaded.")
                    localResults == null -> Side("Phone (CPU)", null, 0L, 0, refWords, note = "Couldn’t run (low memory).")
                    else -> {
                        val loc = localResults[i]
                        Side(
                            label = "Phone (CPU)",
                            coldMs = loc.coldMs,
                            warmMs = loc.warmMs,
                            errors = wordErrors(spec.reference, loc.text),
                            words = refWords,
                            text = loc.text,
                        )
                    }
                }
                val npuSide = when {
                    !hasNpu -> Side("Phone (AI chip)", null, 0L, 0, refWords, note = "Not downloaded.")
                    npuResults == null -> Side("Phone (AI chip)", null, 0L, 0, refWords, note = npuFallbackNote)
                    else -> {
                        val npu = npuResults[i]
                        Side(
                            label = "Phone (AI chip)",
                            coldMs = npu.coldMs,
                            warmMs = npu.warmMs,
                            errors = wordErrors(spec.reference, npu.text),
                            words = refWords,
                            text = npu.text,
                        )
                    }
                }
                val serverSide = serverDest?.let { runServerClip(app, it, slices[i], spec.reference) }
                    ?: Side("My server", null, 0L, 0, refWords, note = "Not set up.")
                ClipComparison(spec.title, localSide, npuSide, serverSide)
            }

            val (chargeAfter, pctAfter) = readBattery(app)
            val battery = BatteryDelta(
                microAmpHours = if (chargeBefore != null && chargeAfter != null) (chargeBefore - chargeAfter).coerceAtLeast(0) else null,
                percentDrop = if (pctBefore != null && pctAfter != null) (pctBefore - pctAfter).coerceAtLeast(0) else null,
            )

            val res = ComparisonResult(comparisons, battery)
            return finish(res, formatComparison(res))
        } catch (_: Throwable) {
            return finish(null, "Comparison failed. Check memory and network.")
        }
    }

    private fun finish(res: ComparisonResult?, text: String): String {
        resultState.value = res
        summaryState.value = text
        runningState.value = false
        return text
    }
}
