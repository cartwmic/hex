package ly.anoma.hex.keyboard

import java.io.File
import ly.anoma.hex.typing.KeyGrid
import ly.anoma.hex.typing.KeyPoint
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class SwipeReportReaderTest {
    @get:Rule val folder = TemporaryFolder()

    private val keys = KeyGrid(
        "qwertyuiop".mapIndexed { i, c -> c to KeyPoint(15.0 + 30 * i, 20.0) }.toMap() +
            "asdfghjkl".mapIndexed { i, c -> c to KeyPoint(30.0 + 30 * i, 60.0) } +
            "zxcvbnm".mapIndexed { i, c -> c to KeyPoint(60.0 + 30 * i, 100.0) },
        30.0, 40.0,
    )

    private object Always : kotlin.random.Random() { override fun nextBits(bitCount: Int) = 0 }

    @Test fun roundTripsCopiedSwipeLogReportAndRedactsWords() {
        val log = SwipeLog(File(folder.root, "swipes"), { it.run() }, Always) { "2027-01-02" }
        val p1 = SwipePath.of(doubleArrayOf(45.0, 120.0), doubleArrayOf(20.0, 60.0), doubleArrayOf(1.0, 1.3), 2, keys, 200, "folded, one-handed")
        val p2 = SwipePath.of(doubleArrayOf(200.0, 120.0), doubleArrayOf(20.0, 60.0), doubleArrayOf(2.0, 2.3), 2, keys, 200, "folded, one-handed")

        log.watch.swiped(p1, "world", listOf("would", "word"), "See ")
        log.watch.picked("would")
        log.watch.swiped(p2, "form", listOf("firm"), "See would ")
        log.watch.deleted()
        log.watch.wordEnded("See would zxqvblorp ")
        log.watch.settle()

        val text = log.report("0.2.4-fold.23")
        assertNotNull(text)
        val parsed = SwipeReportReader.parse(text!!)
        assertNotNull(parsed)
        assertEquals("0.2.4-fold.23", parsed!!.version)
        assertEquals("2027-01-02", parsed.since)
        assertEquals(1, parsed.modes.size)
        assertEquals(2, parsed.modes[0].total)
        assertEquals(2, parsed.modes[0].misread)
        assertEquals(2, parsed.entries.size)
        assertEquals(null, parsed.swipeLm)

        val withLm = SwipeReportReader.parse(
            text + "\nLarger swipe language model: 10 swipes tried, 8 in time, 2 over 50 ms (old way answered)."
        )
        assertEquals(SwipeLmReportTiming(10, 8, 2), withLm?.swipeLm)

        val summary = SwipeReportReader.summarize(parsed, inVocab = { it != "zxqvblorp" })
        assertEquals(1, summary.inStrip)
        assertEquals(1, summary.outOfVocab)

        val redacted = SwipeReportReader.redactedSummary(parsed, summary)
        assertFalse("zxqvblorp" in redacted)
        assertFalse("would" in redacted)
        assertTrue("in_strip=1" in redacted && "oov=1" in redacted)
    }
}
