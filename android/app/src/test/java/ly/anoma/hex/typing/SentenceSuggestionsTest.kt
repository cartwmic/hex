package ly.anoma.hex.typing

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SentenceSuggestionsTest {
    private val decoder = SpatialDecoder(TypingModel.file(File("src/main/assets/typing/en.hextm"), "en"))
    private val grid = KeyGrid(buildMap {
        for ((row, letters) in listOf("qwertyuiop", "asdfghjkl", "zxcvbnm").withIndex())
            for ((i, c) in letters.withIndex()) put(c, KeyPoint((i - letters.length / 2.0) * 39.5, row * 56.0))
    }, 39.5, 56.0)

    private fun type(before: String, text: String) = TypingWord(decoder, spatial = true).apply {
        reset(before)
        for (c in text) {
            val p = grid.centres.getValue(c)
            letter(c.toString(), p.x, p.y, grid)
        }
    }

    @Test fun aSwapCannotAlsoClaimTheAdjacentTapDiscount() {
        val typed = "watre"
        val taps = typed.map { c -> grid.centres.getValue(c).let { decoder.score(grid, it.x, it.y) } }
        val reading = SpatialDecoder.Reading("water", 32.0, 0)
        val uncertain = SpatialDecoder.Decision(null, listOf(reading))
        assertNull(decoder.resolve(uncertain, typed, taps, -1, emptyList()).replace)
    }

    @Test fun twoOmissionsAreOfferedOnlyForATap() {
        val word = type("", "photogph")
        assertTrue(Suggestion("photograph", Suggestion.Kind.Word) in word.strip())
        assertNull(word.replacement())
    }

    @Test fun earlierWordsRankAlternativesOnlyWithinTheSentence() {
        fun first(before: String) = type(before, "qream").strip().first { it.kind == Suggestion.Kind.Word }.text
        assertEquals("cream", first("Ice then "))
        assertEquals("dream", first("Ice. Then "))
    }
}
