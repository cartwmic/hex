package ly.anoma.hex.speech

import android.content.Context
import android.util.Log
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import java.io.File
import kotlin.math.abs

private const val VAD_ASSET = "silero_vad.onnx"
private const val VAD_RATE = 16_000
private const val VAD_WINDOW = 512
private const val VAD_THRESHOLD = 0.5f
private const val VAD_MIN_SILENCE_S = 0.25f
private const val VAD_MIN_SPEECH_S = 0.10f
private const val VAD_SILENCE_PEAK = 0.001f
private const val VAD_TARGET_PEAK = 0.5f
private const val VAD_MAX_GAIN = 16f

/** Peak-normalizes a copy of [pcm] for Silero VAD so quiet speech (-12 to -18 dB) is judged on spectral speech
 * structure rather than absolute microphone gain. Returns null for pure digital silence (< -80 dBFS). */
internal fun normalizeForVad(pcm: ShortArray, count: Int = pcm.size): FloatArray? {
    val n = minOf(count, pcm.size)
    if (n <= 0) return null
    var maxAbs = 0
    for (i in 0 until n) {
        val v = abs(pcm[i].toInt())
        if (v > maxAbs) maxAbs = v
    }
    val peak = maxAbs / 32768f
    if (peak < VAD_SILENCE_PEAK) return null
    val gain = if (peak < VAD_TARGET_PEAK) minOf(VAD_TARGET_PEAK / peak, VAD_MAX_GAIN) else 1f
    val scale = gain / 32768f
    return FloatArray(n) { pcm[it] * scale }
}

/** On-device Silero VAD (MIT, 629 KB bundled ONNX) run via sherpa-onnx. Decides whether a recording contains speech
 * without trimming any of the audio that goes to the speech model. */
internal object SpeechDetector {
    private var vad: Vad? = null
    private var failed = false

    /** Wall time in ms of the last [hasSpeech] check (-1 before any run). */
    @Volatile var lastMs: Long = -1L
        private set

    @Synchronized fun hasSpeech(app: Context, pcm: ShortArray, count: Int = pcm.size): Boolean {
        val n = minOf(count, pcm.size)
        if (n < VAD_RATE / 4) return false
        val samples = normalizeForVad(pcm, n) ?: return false
        val detector = open(app) ?: return true
        val started = System.nanoTime()
        val found = try {
            detector.reset()
            var detected = false
            val frame = FloatArray(VAD_WINDOW)
            var i = 0
            while (i < samples.size) {
                val len = minOf(VAD_WINDOW, samples.size - i)
                samples.copyInto(frame, 0, i, i + len)
                if (len < VAD_WINDOW) frame.fill(0f, len, VAD_WINDOW)
                detector.acceptWaveform(frame)
                if (!detector.empty()) {
                    detected = true
                    break
                }
                i += VAD_WINDOW
            }
            if (!detected) {
                detector.flush()
                detected = !detector.empty()
            }
            detector.clear()
            detected
        } catch (_: Throwable) {
            true
        }
        lastMs = (System.nanoTime() - started) / 1_000_000L
        if (Log.isLoggable("HexSpeech", Log.DEBUG)) {
            Log.d("HexSpeech", "vad ${lastMs}ms for ${n * 1000L / VAD_RATE}ms: $found")
        }
        return found
    }

    @Synchronized fun release() {
        runCatching { vad?.release() }
        vad = null
    }

    private fun open(app: Context): Vad? {
        vad?.let { return it }
        if (failed) return null
        return runCatching {
            val file = ensureModelFile(app)
            val config = VadModelConfig(
                sileroVadModelConfig = SileroVadModelConfig(
                    model = file.absolutePath,
                    threshold = VAD_THRESHOLD,
                    minSilenceDuration = VAD_MIN_SILENCE_S,
                    minSpeechDuration = VAD_MIN_SPEECH_S,
                    windowSize = VAD_WINDOW,
                ),
                sampleRate = VAD_RATE,
                numThreads = 1,
                provider = "cpu",
                debug = false,
            )
            Vad(null, config).also { vad = it }
        }.onFailure {
            failed = true
            System.err.println("HexVad open failed: ${it.javaClass.simpleName}: ${it.message}")
        }.getOrNull()
    }

    private fun ensureModelFile(app: Context): File {
        val dir = app.applicationContext.noBackupFilesDir
        val dest = File(dir, VAD_ASSET)
        if (dest.isFile && dest.length() == 643_854L) return dest
        dir.mkdirs()
        val part = File(dir, "$VAD_ASSET.part")
        app.assets.open(VAD_ASSET).use { input ->
            part.outputStream().use { output -> input.copyTo(output) }
        }
        if (!part.renameTo(dest)) {
            part.copyTo(dest, overwrite = true)
            part.delete()
        }
        return dest
    }
}
