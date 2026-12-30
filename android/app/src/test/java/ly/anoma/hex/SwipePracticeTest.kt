package ly.anoma.hex

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class SwipePracticeTest {
    @Test fun countsEachPromptOnceIncludingMisses() {
        assertEquals(30, practiceWords.size)
        assertEquals(30, practiceWords.toSet().size)
        var round = PracticeRound()
        practiceWords.forEachIndexed { index, word ->
            assertEquals(word, round.prompt)
            round = round.score(when (index) {
                0 -> ""
                3 -> "wrong"
                else -> word.uppercase()
            })
        }
        assertNull(round.prompt)
        assertEquals(28, round.correct)
        assertEquals(round, round.score("thanks"))
    }
}
