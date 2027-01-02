package ly.anoma.hex.speech

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SpeechCompareTest {
    @Test fun exactMatchHasZeroWordErrors() {
        val text = "And so, my fellow Americans: ask not what your country can do for you—ask what you can do for your country."
        assertEquals(0, SpeechCompare.wordErrors(SpeechCompare.REFERENCE, text))
        assertEquals(0, SpeechCompare.wordErrors(SpeechCompare.CLIPS.first().reference, "And so, my fellow Americans."))
    }

    @Test fun countsSubstitutionsInsertionsAndDeletions() {
        assertEquals(2, SpeechCompare.wordErrors("one two three four", "one too three four five"))
        assertEquals(3, SpeechCompare.wordErrors("one two three", ""))
    }

    @Test fun formatsShortAndLongClipsPhoneBesideServerWithText() {
        val result = SpeechCompare.ComparisonResult(
            clips = listOf(
                SpeechCompare.ClipComparison(
                    title = "2.5 s clip",
                    local = SpeechCompare.Side("Phone (CPU)", coldMs = 1420L, warmMs = 140L, errors = 0, words = 5, text = "And so my fellow Americans."),
                    npu = SpeechCompare.Side("Phone (AI chip)", coldMs = 950L, warmMs = 210L, errors = 0, words = 5, text = "And so my fellow Americans."),
                    server = SpeechCompare.Side("My server", coldMs = null, warmMs = 450L, errors = 0, words = 5, text = "And so my fellow Americans."),
                ),
                SpeechCompare.ClipComparison(
                    title = "11 s clip",
                    local = SpeechCompare.Side("Phone (CPU)", coldMs = null, warmMs = 240L, errors = 1, words = 21, text = "And so my fellow Americans..."),
                    npu = SpeechCompare.Side("Phone (AI chip)", coldMs = null, warmMs = 310L, errors = 0, words = 21, text = "And so my fellow Americans..."),
                    server = SpeechCompare.Side("My server", coldMs = null, warmMs = 610L, errors = 2, words = 21, text = "And so my fellow Americans..."),
                ),
            ),
            battery = SpeechCompare.BatteryDelta(microAmpHours = 4500, percentDrop = 1),
        )
        val text = SpeechCompare.formatComparison(result)
        assertTrue(text.contains("2.5 s clip:"))
        assertTrue(text.contains("Phone: cold 1.42s, warm 0.14s (0/5 err) \"And so my fellow Americans.\""))
        assertTrue(text.contains("AI chip: cold 0.95s, warm 0.21s (0/5 err) \"And so my fellow Americans.\""))
        assertTrue(text.contains("Server: 0.45s (0/5 err) \"And so my fellow Americans.\""))
        assertTrue(text.contains("11 s clip:"))
        assertTrue(text.contains("Battery used: 4.5 mAh / 1%"))
    }

    @Test fun omitsBatteryLineWhenUnreported() {
        val result = SpeechCompare.ComparisonResult(
            clips = listOf(
                SpeechCompare.ClipComparison(
                    title = "2.5 s clip",
                    local = SpeechCompare.Side("Phone", coldMs = 1200L, warmMs = 130L, errors = 0, words = 5, text = "And so my fellow Americans."),
                    server = null,
                ),
            ),
            battery = SpeechCompare.BatteryDelta(null, null),
        )
        val text = SpeechCompare.formatComparison(result)
        assertFalse(text.contains("Battery"))
        assertFalse(text.contains("Server:"))
    }
}
