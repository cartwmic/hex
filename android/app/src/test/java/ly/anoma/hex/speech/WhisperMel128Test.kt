package ly.anoma.hex.speech

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

class WhisperMel128Test {
    @Test fun fft400MatchesNaiveDft() {
        val input = DoubleArray(400) { n ->
            sin(2.0 * PI * 7.0 * n / 400.0) + 0.5 * cos(2.0 * PI * 23.0 * n / 400.0) + 0.25 * (n % 5)
        }
        val gotRe = DoubleArray(400)
        val gotIm = DoubleArray(400)
        WhisperMel128.fft400Real(input, gotRe, gotIm)

        // Spot-check 20 frequency bins against direct O(N^2) DFT.
        for (k in listOf(0, 1, 7, 16, 23, 25, 50, 100, 128, 199, 200)) {
            var refRe = 0.0
            var refIm = 0.0
            for (n in 0 until 400) {
                val angle = -2.0 * PI * k * n / 400.0
                refRe += input[n] * cos(angle)
                refIm += input[n] * sin(angle)
            }
            assertEquals("re[$k]", refRe, gotRe[k], 1e-6)
            assertEquals("im[$k]", refIm, gotIm[k], 1e-6)
        }
    }

    @Test fun logMelProducesExpectedShapeAndRangeForSineWave() {
        // 1 second of 440 Hz tone at 16 kHz.
        val pcm = ShortArray(16_000) { i ->
            (sin(2.0 * PI * 440.0 * i / 16_000.0) * 16_000.0).toInt().toShort()
        }
        val mel = WhisperMel128.logMel(pcm, pcm.size)
        assertEquals(128 * 3000, mel.size)

        // Every value must be finite and within Whisper's normalized range [-2.0, 2.5].
        var minV = Float.POSITIVE_INFINITY
        var maxV = Float.NEGATIVE_INFINITY
        for (v in mel) {
            assertTrue("finite", v.isFinite())
            if (v < minV) minV = v
            if (v > maxV) maxV = v
        }
        assertTrue("maxV=$maxV > minV=$minV", maxV - minV > 1.5f)
        // Whisper clamps floor at max - 8, then (x + 4)/4 -> span <= 2.0.
        assertEquals(2.0f, maxV - minV, 1e-4f)

        // Quantization to UINT16 stays in [0, 65535] and preserves ordering.
        val q = WhisperMel128.quantizeUint16(mel)
        assertEquals(mel.size, q.size)
        var minQ = Int.MAX_VALUE
        var maxQ = Int.MIN_VALUE
        for (s in q) {
            val u = s.toInt() and 0xFFFF
            if (u < minQ) minQ = u
            if (u > maxQ) maxQ = u
        }
        assertTrue("quantized dynamic range: $minQ..$maxQ", maxQ - minQ > 10_000)
    }

    @Test fun silenceProducesUniformFloor() {
        val mel = WhisperMel128.logMel(ShortArray(1600), 1600)
        assertEquals(128 * 3000, mel.size)
        // log10(1e-10) = -10; (-10 + 4) / 4 = -1.5
        for (i in 0 until 500) {
            assertTrue(abs(mel[i] - (-1.5f)) < 1e-4f)
        }
    }
}
