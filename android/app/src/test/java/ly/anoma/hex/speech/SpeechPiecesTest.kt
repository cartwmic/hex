package ly.anoma.hex.speech

import kotlin.random.Random
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SpeechPiecesTest {
    private val rate = 16_000

    /** Noise as loud as speech, silent within [pauses] (ms). */
    private fun audio(ms: Int, vararg pauses: IntRange, floor: Int = 0) = Random(1).let { random ->
        ShortArray(rate / 1000 * ms) { i ->
            val loud = pauses.none { i / 16 in it }
            (if (loud) random.nextInt(-6_000, 6_000) else if (floor == 0) 0 else random.nextInt(-floor, floor)).toShort()
        }
    }
    private val minute = PieceLimits(40_000, 50_000, 60_000)
    private fun cut(pcm: ShortArray, limits: PieceLimits = minute) =
        SpeechPieces.all(pcm.size, limits) { from, to -> pcm.copyOfRange(from, to) }

    private fun covers(pieces: List<IntRange>, count: Int) {
        assertEquals(0, pieces.first().first)
        pieces.zipWithNext { a, b -> assertEquals(a.last + 1, b.first) }
        assertEquals(count - 1, pieces.last().last)
    }

    @Test fun fortySecondsStayWhole() = assertEquals(1, cut(audio(40_000, 20_000..21_500)).size)

    @Test fun cutsInsideALongPause() {
        val pcm = audio(70_000, 30_000..31_000, 44_000..45_000)
        val pieces = cut(pcm)
        covers(pieces, pcm.size)
        assertEquals(2, pieces.size)
        assertTrue(pieces[1].first / 16 in 44_000..45_000)
    }

    @Test fun takesAShortPauseLater() {
        val pieces = cut(audio(65_000, 43_000..43_300, 52_000..52_300))
        assertTrue(pieces[1].first / 16 in 52_000..52_300)
    }

    /** In a noisy place nothing counts as silence, so the cut goes where it is quietest. */
    @Test fun noiseIsCutWhereItIsQuietest() {
        val pcm = audio(70_000, 54_000..54_400, floor = 900)
        val pieces = cut(pcm)
        covers(pieces, pcm.size)
        assertTrue("${pieces[1].first / 16}", pieces[1].first / 16 in 53_950..54_450)
    }

    @Test fun anHourHasNoLimitAndServerPiecesStayUnderFiveMinutes() {
        // One block stands for every block: only levels matter.
        val loud = audio(40)
        val count = rate * 3_600
        val read = { from: Int, to: Int -> ShortArray(to - from) { loud[it % loud.size] } }
        for (limits in listOf(PieceLimits.Phone, PieceLimits.Server)) {
            val pieces = SpeechPieces.all(count, limits, read = read)
            covers(pieces, count)
            assertTrue(pieces.all { (it.last + 1 - it.first) / 16 <= limits.maxMs + 40 })
            assertTrue(limits.maxMs + 40 < if (limits === PieceLimits.Phone) 30_000 else 300_000)
        }
    }

    @Test fun hearsSpeechWithItsMarginsOnly() {
        val pcm = audio(10_000, 0..3_999, 6_000..10_000)
        assertEquals((2_000 + SPEECH_LEAD_MS + SPEECH_TAIL_MS) * 16, SpeechPieces.speech(pcm)!!.size)
        assertNull(SpeechPieces.speech(audio(5_000, 0..5_000)))
    }

    @Test fun joins() {
        assertEquals("Hello there. Next.", SpeechPieces.join(listOf(" Hello there.", "", "Next. "), DictationLanguage.English))
        assertEquals("你好。再见。", SpeechPieces.join(listOf("你好。", "再见。"), DictationLanguage.Chinese))
    }

    /** Fifteen minutes of speech is about 2,500 words; formatting it must not make the person wait. */
    @Test fun formatsAnHourOfWords() {
        val raw = List(1_000) { "So the ${it + 1}th thing we talked about, um, was the plan for next week." }.joinToString(" ")
        val options = SpeechOptions(Style.Polished, DictationLanguage.English, true, false)
        val start = System.nanoTime()
        val text = SpokenText.format(raw, options)
        val ms = (System.nanoTime() - start) / 1_000_000
        println("formatted ${raw.length} characters in $ms ms")
        assertTrue(text.length > raw.length / 2)
        assertTrue("$ms ms", ms < 5_000)
    }
}
