package ly.anoma.hex.typing

import android.content.Context
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException
import java.util.concurrent.atomic.AtomicInteger
import ly.anoma.hex.speech.ModelStore

/** Pure candidate reranking for the optional on-demand larger swipe language model (SmolLM2-135M Q8_0). */
internal object SwipeLmRerank {
    const val DEFAULT_W_LM = 0.4
    const val DEFAULT_ALPHA = 0.8
    const val DEFAULT_MARGIN = 0.5
    const val DEFAULT_MIN_LM_GAIN = 0.5

    /** Reorders [candidates] using causal LM [logProbs] (ln P(candidate | prefix)).
     * Candidate 0 is replaced as top-1 only when the best runner-up beats it by at least [margin] nats
     * overall AND the language model itself prefers the runner-up by at least [minLmGain] nats. */
    fun rerank(
        candidates: List<SwipeDecoder.Candidate>,
        logProbs: FloatArray,
        wLm: Double = DEFAULT_W_LM,
        alpha: Double = DEFAULT_ALPHA,
        margin: Double = DEFAULT_MARGIN,
        minLmGain: Double = DEFAULT_MIN_LM_GAIN,
    ): List<SwipeDecoder.Candidate> {
        if (candidates.size < 2 || logProbs.size != candidates.size) return candidates
        if (logProbs.any { !it.isFinite() }) return candidates

        val combined = DoubleArray(candidates.size) { i ->
            val c = candidates[i]
            val spatial = c.cost - c.lmCost
            spatial + wLm * c.lmCost - alpha * logProbs[i].toDouble()
        }
        var bestIdx = 0
        for (i in 1 until combined.size) {
            if (combined[i] < combined[bestIdx]) bestIdx = i
        }
        val lmGain = (logProbs[bestIdx] - logProbs[0]).toDouble()
        val winner = if (bestIdx != 0 && (combined[0] - combined[bestIdx]) >= margin && lmGain >= minLmGain) bestIdx else 0
        val rest = (candidates.indices).filter { it != winner }.sortedBy { combined[it] }
        return buildList(candidates.size) {
            add(candidates[winner].copy(cost = combined[winner]))
            for (i in rest) add(candidates[i].copy(cost = combined[i]))
        }
    }
}

internal data class SwipeLmSample(
    val medianMs: Double,
    val p95Ms: Double,
    val weightMiB: Double,
    val kvMiB: Double,
    val scratchMiB: Double,
)

internal enum class SwipeLmOutcome {
    InTime,
    TimedOut,
    Fallback,
}

/** Counts how often the larger swipe model answered in time vs fell back to the old way (> 50 ms). */
internal class SwipeLmStats {
    private val tried = AtomicInteger(0)
    private val answered = AtomicInteger(0)
    private val slow = AtomicInteger(0)

    val attempted: Int get() = tried.get()
    val inTime: Int get() = answered.get()
    val timedOut: Int get() = slow.get()

    fun recordInTime() { tried.incrementAndGet(); answered.incrementAndGet() }
    fun recordTimeout() { tried.incrementAndGet(); slow.incrementAndGet() }
    fun recordOtherFallback() { tried.incrementAndGet() }
    fun reset() { tried.set(0); answered.set(0); slow.set(0) }

    fun reportLine(): String? = formatReportLine(tried.get(), answered.get(), slow.get())

    companion object {
        fun formatReportLine(tried: Int, inTime: Int, timedOut: Int): String? {
            if (tried <= 0) return null
            return "Larger swipe language model: $tried swipes tried, $inTime in time, $timedOut over 50 ms (old way answered)."
        }
    }
}

/** Optional on-demand SmolLM2-135M (Q8_0 GGUF) swipe reranker running in libhexspeech.so via ggml.
 * Loaded lazily when the user enables it and downloads the model; unloaded after [KEEP_MS] idle or memory trim. */
internal object SwipeLm {
    private const val KEEP_MS = 120_000L
    private const val LIFT_TIMEOUT_MS = 50L
    private const val THREADS = 4

    internal val stats = SwipeLmStats()
    fun reportLine(): String? = stats.reportLine()

    private val worker = Executors.newSingleThreadExecutor { Thread(it, "Hex swipe LM").apply { isDaemon = true } }
    private val timer = Executors.newSingleThreadScheduledExecutor { Thread(it, "Hex swipe LM idle").apply { isDaemon = true } }

    @Volatile private var handle = 0L
    @Volatile private var loadedPath: String? = null
    @Volatile private var libraryLoaded = false
    private var idleUnload: ScheduledFuture<*>? = null
    private val lock = Any()

    private external fun nativeLoad(path: String, threads: Int): Long
    private external fun nativeFree(handle: Long)
    private external fun nativePrepare(handle: Long, prefix: String): Boolean
    private external fun nativeScore(handle: Long, prefix: String, candidates: Array<String>): FloatArray?
    private external fun nativeTimings(handle: Long): DoubleArray?

    private fun ensureLibrary(): Boolean {
        if (libraryLoaded) return true
        return try {
            System.loadLibrary("hexspeech")
            libraryLoaded = true
            true
        } catch (_: LinkageError) {
            false
        }
    }

    private fun openLocked(file: File): Long {
        if (handle != 0L && loadedPath == file.absolutePath) return handle
        freeLocked()
        if (!ensureLibrary()) return 0L
        val h = nativeLoad(file.absolutePath, THREADS)
        if (h != 0L) {
            handle = h
            loadedPath = file.absolutePath
        }
        return h
    }

    private fun freeLocked() {
        val h = handle
        handle = 0L
        loadedPath = null
        if (h != 0L) nativeFree(h)
    }

    private fun scheduleIdleUnload() {
        synchronized(lock) {
            idleUnload?.cancel(false)
            idleUnload = timer.schedule({ unload() }, KEEP_MS, TimeUnit.MILLISECONDS)
        }
    }

    /** Warms the prefix KV cache off the main thread while the user's finger moves across the keys. */
    fun prepare(context: Context, prefix: String) {
        if (prefix.isBlank()) return
        val file = ModelStore.swipeLm.installed(context) ?: return
        worker.execute {
            val verified = ModelStore.swipeLm.verified(context) ?: return@execute
            if (verified.absolutePath != file.absolutePath) return@execute
            synchronized(lock) {
                val h = openLocked(verified)
                if (h != 0L) nativePrepare(h, prefix)
            }
            scheduleIdleUnload()
        }
    }

    /** Scores [candidates] against [prefix] if the model is installed and answers within [timeoutMs]. */
    fun rerankIfReady(
        context: Context,
        prefix: String,
        candidates: List<SwipeDecoder.Candidate>,
        timeoutMs: Long = LIFT_TIMEOUT_MS,
        onOutcome: ((SwipeLmOutcome) -> Unit)? = null,
    ): List<SwipeDecoder.Candidate>? {
        if (prefix.isBlank() || candidates.size < 2) return null
        val file = ModelStore.swipeLm.installed(context) ?: return null
        val future = worker.submit<FloatArray?> {
            val verified = ModelStore.swipeLm.verified(context) ?: return@submit null
            if (verified.absolutePath != file.absolutePath) return@submit null
            synchronized(lock) {
                val h = openLocked(verified)
                if (h == 0L) return@submit null
                nativeScore(h, prefix, candidates.map { it.text }.toTypedArray())
            }
        }
        return try {
            val logProbs = future.get(timeoutMs, TimeUnit.MILLISECONDS)
            if (logProbs == null) {
                stats.recordOtherFallback()
                onOutcome?.invoke(SwipeLmOutcome.Fallback)
                return null
            }
            stats.recordInTime()
            onOutcome?.invoke(SwipeLmOutcome.InTime)
            scheduleIdleUnload()
            SwipeLmRerank.rerank(candidates, logProbs)
        } catch (_: TimeoutException) {
            stats.recordTimeout()
            onOutcome?.invoke(SwipeLmOutcome.TimedOut)
            null
        } catch (_: Exception) {
            stats.recordOtherFallback()
            onOutcome?.invoke(SwipeLmOutcome.Fallback)
            null
        }
    }

    fun unload() {
        synchronized(lock) {
            idleUnload?.cancel(false)
            idleUnload = null
        }
        worker.execute {
            synchronized(lock) { freeLocked() }
        }
    }

    /** Times 16 realistic cached-prefix swipe candidate sets on this phone (Settings timing button). */
    fun sample(context: Context): SwipeLmSample? {
        val verified = ModelStore.swipeLm.verified(context) ?: return null
        val examples = listOf(
            "she bought" to arrayOf("herself", "held", "hard", "here", "heard", "her", "help", "head"),
            "defending their land has now" to arrayOf("become", "because", "became", "before", "behind", "begin", "below", "beyond"),
            "we waited for the morning" to arrayOf("train", "rain", "trail", "grain", "brain", "plain", "drain", "chain"),
            "the situation gave them renewed" to arrayOf("hope", "rope", "home", "hole", "host", "cope", "dope", "mope"),
            "he shut the garden" to arrayOf("gate", "game", "gave", "gaze", "late", "mate", "rate", "date"),
            "the cook poured in the" to arrayOf("milk", "silk", "mill", "mild", "mint", "mist", "mile", "mine"),
            "please let me know if you" to arrayOf("can", "car", "cat", "call", "came", "care", "case", "cast"),
            "i will be there in about" to arrayOf("five", "fine", "fire", "file", "fill", "find", "firm", "fit"),
        )
        return try {
            worker.submit<SwipeLmSample?> {
                synchronized(lock) {
                    val h = openLocked(verified)
                    if (h == 0L) return@submit null
                    val times = ArrayList<Double>(examples.size * 2)
                    var lastMeta: DoubleArray? = null
                    for ((pref, cands) in examples) {
                        if (!nativePrepare(h, pref)) return@submit null
                        if (nativeScore(h, pref, cands) == null) return@submit null
                    }
                    repeat(2) {
                        for ((pref, cands) in examples) {
                            if (!nativePrepare(h, pref)) return@submit null
                            if (nativeScore(h, pref, cands) == null) return@submit null
                            val t = nativeTimings(h) ?: return@submit null
                            times += t[2]
                            lastMeta = t
                        }
                    }
                    times.sort()
                    val meta = lastMeta ?: return@submit null
                    val med = times[times.size / 2]
                    val p95 = times[((times.size - 1) * 0.95).toInt()]
                    SwipeLmSample(med, p95, meta[6], meta[7], meta[8])
                }
            }.get(60, TimeUnit.SECONDS).also { scheduleIdleUnload() }
        } catch (_: Exception) {
            null
        }
    }
}
