package ly.anoma.hex.speech

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sin

/** 128-bin log-mel spectrogram matching HuggingFace WhisperFeatureExtractor for openai/whisper-large-v3-turbo:
 * 16 kHz, 30 s window (480,000 samples), n_fft=400, hop_length=160, periodic Hann window, reflect center padding,
 * Slaney mel scale & area normalization, log10 clamped to [max-8, max], scaled as (x + 4) / 4. */
internal object WhisperMel128 {
    const val SAMPLE_RATE = 16_000
    const val N_FFT = 400
    const val HOP_LENGTH = 160
    const val N_SAMPLES = 480_000
    const val N_FRAMES = 3_000
    const val N_MELS = 128
    private const val N_FREQ = N_FFT / 2 + 1 // 201
    private const val PAD = N_FFT / 2 // 200

    /** Quantization parameters for Qualcomm AI Hub Whisper-Large-V3-Turbo-Quantized (w8a16) encoder input_features. */
    const val INPUT_SCALE = 4.746108970721252e-05
    const val INPUT_ZERO_POINT = 31605

    private class MelBand(val start: Int, val weights: FloatArray)

    private val hannWindow: FloatArray by lazy {
        FloatArray(N_FFT) { n -> (0.5 * (1.0 - cos(2.0 * PI * n / N_FFT))).toFloat() }
    }

    private val melBands: Array<MelBand> by lazy { buildSlaneyMelFilterbank() }

    // Precomputed twiddle factors for 400 = 16 * 25 Cooley-Tukey FFT.
    private val twiddleCos: DoubleArray by lazy {
        DoubleArray(400) { k -> cos(-2.0 * PI * k / 400.0) }
    }
    private val twiddleSin: DoubleArray by lazy {
        DoubleArray(400) { k -> sin(-2.0 * PI * k / 400.0) }
    }
    private val w5Cos = DoubleArray(5) { k -> cos(-2.0 * PI * k / 5.0) }
    private val w5Sin = DoubleArray(5) { k -> sin(-2.0 * PI * k / 5.0) }
    private val w25Cos = DoubleArray(25) { k -> cos(-2.0 * PI * k / 25.0) }
    private val w25Sin = DoubleArray(25) { k -> sin(-2.0 * PI * k / 25.0) }
    private val w16Cos = DoubleArray(16) { k -> cos(-2.0 * PI * k / 16.0) }
    private val w16Sin = DoubleArray(16) { k -> sin(-2.0 * PI * k / 16.0) }

    /** Computes float32 log-mel spectrogram in [N_MELS, N_FRAMES] row-major order. */
    fun logMel(pcm: ShortArray, count: Int = pcm.size): FloatArray {
        val active = count.coerceIn(0, N_SAMPLES)
        val audio = FloatArray(active) { pcm[it] / 32768f }
        return logMelFloat(audio)
    }

    /** Computes float32 log-mel spectrogram from normalized [-1, 1] float samples (up to 480,000). */
    fun logMelFloat(samples: FloatArray): FloatArray {
        val active = samples.size.coerceAtMost(N_SAMPLES)
        val out = FloatArray(N_MELS * N_FRAMES)
        val win = hannWindow
        val bands = melBands
        val frame = DoubleArray(N_FFT)
        val re = DoubleArray(N_FFT)
        val im = DoubleArray(N_FFT)
        val power = FloatArray(N_FREQ)
        val skipSilent = active < N_SAMPLES - PAD

        var maxLog = -10.0f
        for (t in 0 until N_FRAMES) {
            val center = t * HOP_LENGTH
            if (skipSilent && center - PAD >= active) {
                for (m in 0 until N_MELS) out[m * N_FRAMES + t] = -10.0f
                continue
            }
            for (j in 0 until N_FFT) {
                var idx = center + j - PAD
                if (idx < 0) idx = -idx
                else if (idx >= N_SAMPLES) idx = 2 * (N_SAMPLES - 1) - idx
                val s = if (idx < active) samples[idx] else 0f
                frame[j] = (s * win[j]).toDouble()
            }
            fft400Real(frame, re, im)
            for (k in 0 until N_FREQ) {
                val r = re[k]
                val i = im[k]
                power[k] = (r * r + i * i).toFloat()
            }
            for (m in 0 until N_MELS) {
                val band = bands[m]
                val w = band.weights
                val start = band.start
                var sum = 0.0
                for (i in w.indices) sum += w[i] * power[start + i]
                val logVal = log10(max(sum, 1e-10)).toFloat()
                out[m * N_FRAMES + t] = logVal
                if (logVal > maxLog) maxLog = logVal
            }
        }
        val floor = maxLog - 8.0f
        for (i in out.indices) {
            val clamped = if (out[i] < floor) floor else out[i]
            out[i] = (clamped + 4.0f) * 0.25f
        }
        return out
    }

    /** Quantizes float32 log-mel spectrogram to UINT16 (stored in ShortArray) for Qualcomm QNN Whisper encoder. */
    fun quantizeUint16(logMel: FloatArray, scale: Double = INPUT_SCALE, zeroPoint: Int = INPUT_ZERO_POINT): ShortArray {
        val invScale = 1.0 / scale
        return ShortArray(logMel.size) { i ->
            val q = (logMel[i] * invScale).roundToInt() + zeroPoint
            q.coerceIn(0, 65535).toShort()
        }
    }

    /** Exact 400-point DFT of real input via Cooley-Tukey 400 = 16 * 25 (with 25 = 5 * 5). */
    internal fun fft400Real(input: DoubleArray, outRe: DoubleArray, outIm: DoubleArray) {
        // Step 1: 25 independent 16-point FFTs along n1 (stride 25).
        // Index: n = 25 * n1 + n2, k = 16 * k2 + k1 (n1,k1 in 0..15; n2,k2 in 0..24).
        val tmpRe = DoubleArray(400)
        val tmpIm = DoubleArray(400)
        val bufRe = DoubleArray(16)
        val bufIm = DoubleArray(16)
        val twCos = twiddleCos
        val twSin = twiddleSin
        for (n2 in 0 until 25) {
            for (n1 in 0 until 16) {
                bufRe[n1] = input[25 * n1 + n2]
                bufIm[n1] = 0.0
            }
            fft16(bufRe, bufIm)
            for (k1 in 0 until 16) {
                val tw = (k1 * n2) % 400
                val c = twCos[tw]
                val s = twSin[tw]
                val xr = bufRe[k1]
                val xi = bufIm[k1]
                val dst = k1 * 25 + n2
                tmpRe[dst] = xr * c - xi * s
                tmpIm[dst] = xr * s + xi * c
            }
        }
        // Step 2: 16 independent 25-point FFTs along n2.
        val b25Re = DoubleArray(25)
        val b25Im = DoubleArray(25)
        for (k1 in 0 until 16) {
            val base = k1 * 25
            for (n2 in 0 until 25) {
                b25Re[n2] = tmpRe[base + n2]
                b25Im[n2] = tmpIm[base + n2]
            }
            fft25(b25Re, b25Im)
            for (k2 in 0 until 25) {
                val k = 16 * k2 + k1
                outRe[k] = b25Re[k2]
                outIm[k] = b25Im[k2]
            }
        }
    }

    private fun fft16(re: DoubleArray, im: DoubleArray) {
        // Bit-reversal for N=16
        val rev = intArrayOf(0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15)
        for (i in 0 until 16) {
            val j = rev[i]
            if (i < j) {
                val tr = re[i]; re[i] = re[j]; re[j] = tr
                val ti = im[i]; im[i] = im[j]; im[j] = ti
            }
        }
        val wc = w16Cos
        val ws = w16Sin
        var len = 2
        while (len <= 16) {
            val half = len shr 1
            val step = 16 / len
            var i = 0
            while (i < 16) {
                for (j in 0 until half) {
                    val tw = j * step
                    val c = wc[tw]
                    val s = ws[tw]
                    val u = i + j
                    val v = u + half
                    val vr = re[v] * c - im[v] * s
                    val vi = re[v] * s + im[v] * c
                    re[v] = re[u] - vr
                    im[v] = im[u] - vi
                    re[u] += vr
                    im[u] += vi
                }
                i += len
            }
            len = len shl 1
        }
    }

    private fun fft25(re: DoubleArray, im: DoubleArray) {
        // 25 = 5 * 5 Cooley-Tukey
        val tRe = DoubleArray(25)
        val tIm = DoubleArray(25)
        val r5 = DoubleArray(5)
        val i5 = DoubleArray(5)
        val o5r = DoubleArray(5)
        val o5i = DoubleArray(5)
        for (n2 in 0 until 5) {
            for (n1 in 0 until 5) {
                r5[n1] = re[5 * n1 + n2]
                i5[n1] = im[5 * n1 + n2]
            }
            dft5(r5, i5, o5r, o5i)
            for (k1 in 0 until 5) {
                val tw = (k1 * n2) % 25
                val c = w25Cos[tw]
                val s = w25Sin[tw]
                tRe[k1 * 5 + n2] = o5r[k1] * c - o5i[k1] * s
                tIm[k1 * 5 + n2] = o5r[k1] * s + o5i[k1] * c
            }
        }
        for (k1 in 0 until 5) {
            val base = k1 * 5
            for (n2 in 0 until 5) {
                r5[n2] = tRe[base + n2]
                i5[n2] = tIm[base + n2]
            }
            dft5(r5, i5, o5r, o5i)
            for (k2 in 0 until 5) {
                val k = 5 * k2 + k1
                re[k] = o5r[k2]
                im[k] = o5i[k2]
            }
        }
    }

    private fun dft5(inRe: DoubleArray, inIm: DoubleArray, outRe: DoubleArray, outIm: DoubleArray) {
        val wc = w5Cos
        val ws = w5Sin
        for (k in 0 until 5) {
            var sr = inRe[0]
            var si = inIm[0]
            for (n in 1 until 5) {
                val idx = (k * n) % 5
                val c = wc[idx]
                val s = ws[idx]
                sr += inRe[n] * c - inIm[n] * s
                si += inRe[n] * s + inIm[n] * c
            }
            outRe[k] = sr
            outIm[k] = si
        }
    }

    private fun hzToMelSlaney(freq: Double): Double {
        val minLogHz = 1000.0
        val minLogMel = 15.0
        val logStep = ln(6.4) / 27.0
        return if (freq >= minLogHz) minLogMel + ln(freq / minLogHz) / logStep else freq / (200.0 / 3.0)
    }

    private fun melToHzSlaney(mel: Double): Double {
        val minLogHz = 1000.0
        val minLogMel = 15.0
        val logStep = ln(6.4) / 27.0
        return if (mel >= minLogMel) minLogHz * exp((mel - minLogMel) * logStep) else mel * (200.0 / 3.0)
    }

    private fun buildSlaneyMelFilterbank(): Array<MelBand> {
        val minMel = hzToMelSlaney(0.0)
        val maxMel = hzToMelSlaney(SAMPLE_RATE / 2.0)
        val fPts = DoubleArray(N_MELS + 2) { i ->
            melToHzSlaney(minMel + (maxMel - minMel) * i / (N_MELS + 1))
        }
        val fftFreqs = DoubleArray(N_FREQ) { k -> k.toDouble() * SAMPLE_RATE / N_FFT }
        return Array(N_MELS) { m ->
            val fLeft = fPts[m]
            val fCenter = fPts[m + 1]
            val fRight = fPts[m + 2]
            val enorm = 2.0 / (fRight - fLeft)
            var start = -1
            var end = -1
            val raw = FloatArray(N_FREQ)
            for (k in 0 until N_FREQ) {
                val f = fftFreqs[k]
                val up = (f - fLeft) / (fCenter - fLeft)
                val down = (fRight - f) / (fRight - fCenter)
                val v = max(0.0, minOf(up, down)) * enorm
                if (v > 0.0) {
                    if (start < 0) start = k
                    end = k
                    raw[k] = v.toFloat()
                }
            }
            if (start < 0) MelBand(0, FloatArray(0))
            else MelBand(start, raw.copyOfRange(start, end + 1))
        }
    }
}
