package ly.anoma.hex.speech

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class SpeechDetectorTest {
    @Test fun pureSilenceReturnsNull() {
        assertNull(normalizeForVad(ShortArray(16_000)))
        assertNull(normalizeForVad(ShortArray(16_000) { 8 })) // -72 dBFS quantization floor
    }

    @Test fun quietAudioIsBoostedUpToTargetPeak() {
        val quiet = ShortArray(16_000) { if (it % 2 == 0) 2048 else -2048 } // -24 dBFS (0.0625)
        val out = normalizeForVad(quiet)
        assertNotNull(out)
        val peak = out!!.maxOf { abs(it) }
        assertEquals(0.5f, peak, 0.01f)
    }

    @Test fun gainIsCappedAt16x() {
        val veryQuiet = ShortArray(16_000) { 100 } // ~0.00305
        val out = normalizeForVad(veryQuiet)!!
        val peak = out.maxOf { abs(it) }
        assertEquals((100 / 32768f) * 16f, peak, 0.001f)
    }

    @Test fun normalLoudAudioIsNotAttenuated() {
        val loud = ShortArray(16_000) { 24_000 }
        val out = normalizeForVad(loud)!!
        assertEquals(24_000 / 32768f, out[0], 0.001f)
    }

    @Test fun prepareKeepsWholeRecordingAndPadsShortClips() {
        val shortClip = ShortArray(8_000) { (it % 100).toShort() }
        val prepared = SpeechPieces.prepare(shortClip)
        assertEquals(17_600, prepared.size)
        for (i in shortClip.indices) assertEquals(shortClip[i], prepared[i])
        assertTrue(prepared.copyOfRange(8_000, prepared.size).all { it == 0.toShort() })

        val longClip = ShortArray(48_000) { (it % 200).toShort() }
        val preparedLong = SpeechPieces.prepare(longClip)
        assertEquals(48_000, preparedLong.size)
        assertEquals(longClip[0], preparedLong[0])
        assertEquals(longClip.last(), preparedLong.last())
    }
}
