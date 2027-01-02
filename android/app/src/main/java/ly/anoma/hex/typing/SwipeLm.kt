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
        // Keep returned costs monotone with the chosen order so downstream cost-based ranking (SwipeReader.ranked)
        // never undoes a blocked promotion.
        val winnerCost = if (winner == 0 && combined[0] >= combined[bestIdx]) combined[bestIdx] - 1e-6 else combined[winner]
        return buildList(candidates.size) {
            add(candidates[winner].copy(cost = winnerCost))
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
    private const val MAX_CANDIDATES = 8

    private val worker = Executors.newSingleThreadExecutor { Thread(it, "Hex swipe LM").apply { isDaemon = true } }
    private val timer = Executors.newSingleThreadScheduledExecutor { Thread(it, "Hex swipe LM idle").apply { isDaemon = true } }

    @Volatile private var handle = 0L
    @Volatile private var loadedPath: String? = null
    @Volatile private var libraryLoaded = false
    private val generation = AtomicInteger(0)
    private var idleUnload: ScheduledFuture<*>? = null
    private val idleLock = Any()
    private val lock = Any()

    private external fun nativeLoad(path: String, threads: Int): Long
    private external fun nativeFree(handle: Long)
    private external fun nativePrepare(handle: Long, prefixUtf8: ByteArray): Boolean
    private external fun nativeScore(handle: Long, prefixUtf8: ByteArray, candidatesUtf8: Array<ByteArray>): FloatArray?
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
            scheduleIdleUnload()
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
        synchronized(idleLock) {
            idleUnload?.cancel(false)
            idleUnload = timer.schedule({ unload() }, KEEP_MS, TimeUnit.MILLISECONDS)
        }
    }

    /** Warms the model and prefix KV cache off the main thread while the user's finger moves across the keys. */
    fun prepare(context: Context, prefix: String) {
        if (prefix.isBlank()) return
        val file = ModelStore.swipeLm.installed(context) ?: return
        val gen = generation.get()
        val prefixBytes = prefix.toByteArray(Charsets.UTF_8)
        worker.execute {
            try {
                if (generation.get() != gen) return@execute
                val verified = ModelStore.swipeLm.verified(context) ?: return@execute
                if (verified.absolutePath != file.absolutePath || generation.get() != gen) return@execute
                synchronized(lock) {
                    val h = openLocked(verified)
                    if (h != 0L && generation.get() == gen) {
                        nativePrepare(h, prefixBytes)
                        scheduleIdleUnload()
                    }
                }
            } catch (_: Throwable) {
                // Never crash the IME process from background LM warming.
            }
        }
    }

    /** Scores [candidates] against [prefix] if the model is already warm and answers within [timeoutMs].
     * On cold start, starts warming asynchronously and returns null immediately without stalling lift or counting a timeout. */
    fun rerankIfReady(
        context: Context,
        prefix: String,
        candidates: List<SwipeDecoder.Candidate>,
        timeoutMs: Long = LIFT_TIMEOUT_MS,
        onOutcome: ((SwipeLmOutcome) -> Unit)? = null,
    ): List<SwipeDecoder.Candidate>? {
        if (prefix.isBlank() || candidates.size < 2) return null
        val file = ModelStore.swipeLm.installed(context) ?: return null
        if (handle == 0L || loadedPath != file.absolutePath) {
            prepare(context, prefix)
            return null
        }
        val scored = if (candidates.size > MAX_CANDIDATES) candidates.take(MAX_CANDIDATES) else candidates
        val gen = generation.incrementAndGet()
        val prefixBytes = prefix.toByteArray(Charsets.UTF_8)
        val candBytes = Array(scored.size) { scored[it].text.toByteArray(Charsets.UTF_8) }
        val future = worker.submit<FloatArray?> {
            try {
                if (generation.get() != gen) return@submit null
                synchronized(lock) {
                    val h = handle
                    if (h == 0L || loadedPath != file.absolutePath || generation.get() != gen) return@submit null
                    val scores = nativeScore(h, prefixBytes, candBytes)
                    scheduleIdleUnload()
                    scores
                }
            } catch (_: Throwable) {
                null
            }
        }
        return try {
            val logProbs = future.get(timeoutMs, TimeUnit.MILLISECONDS)
            if (logProbs == null) {
                onOutcome?.invoke(SwipeLmOutcome.Fallback)
                return null
            }
            onOutcome?.invoke(SwipeLmOutcome.InTime)
            val reranked = SwipeLmRerank.rerank(scored, logProbs)
            if (candidates.size > MAX_CANDIDATES) reranked + candidates.drop(MAX_CANDIDATES) else reranked
        } catch (_: TimeoutException) {
            future.cancel(false)
            generation.incrementAndGet()
            onOutcome?.invoke(SwipeLmOutcome.TimedOut)
            null
        } catch (_: Exception) {
            future.cancel(false)
            onOutcome?.invoke(SwipeLmOutcome.Fallback)
            null
        }
    }

    fun unload() {
        synchronized(idleLock) {
            idleUnload?.cancel(false)
            idleUnload = null
        }
        generation.incrementAndGet()
        worker.execute {
            try {
                synchronized(lock) { freeLocked() }
            } catch (_: Throwable) {
            }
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
        ).map { (p, cs) -> p.toByteArray(Charsets.UTF_8) to Array(cs.size) { cs[it].toByteArray(Charsets.UTF_8) } }
        return try {
            worker.submit<SwipeLmSample?> {
                try {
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
                        scheduleIdleUnload()
                        times.sort()
                        val meta = lastMeta ?: return@submit null
                        val med = times[times.size / 2]
                        val p95 = times[((times.size - 1) * 0.95).toInt()]
                        SwipeLmSample(med, p95, meta[6], meta[7], meta[8])
                    }
                } catch (_: Throwable) {
                    null
                }
            }.get(60, TimeUnit.SECONDS)
        } catch (_: Exception) {
            null
        }
    }
}
