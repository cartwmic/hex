package ly.anoma.hex.keyboard

import java.io.File
import ly.anoma.hex.typing.KeyGrid
import ly.anoma.hex.typing.KeyPoint
import ly.anoma.hex.typing.SpatialDecoder
import ly.anoma.hex.typing.SwipeReader
import ly.anoma.hex.typing.TypingModel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SwipeLearningTest {
    private val model = TypingModel.file(File("src/main/assets/typing/en.hextm"), "en")
    private val reader = SwipeReader(SpatialDecoder(model)).also { it.prepare(false) }

    private fun qwertyKeys(): Map<Char, KeyPoint> {
        val rows = listOf("qwertyuiop", "asdfghjkl", "zxcvbnm")
        val out = LinkedHashMap<Char, KeyPoint>()
        val px = 20.0; val py = 58.9
        for (r in rows.indices) {
            val row = rows[r]
            val offset = (10 - row.length) / 2.0
            for (i in row.indices) {
                out[row[i]] = KeyPoint((offset + i + 0.5) * px, (r + 0.5) * py)
            }
        }
        return out
    }

    private fun syntheticPath(word: String, keys: Map<Char, KeyPoint>, shiftX: Double, shiftY: Double): SwipePath {
        val letters = word.filter { it in keys }
        val xs = ArrayList<Int>(); val ys = ArrayList<Int>(); val ms = ArrayList<Int>()
        var t = 0
        for (i in 0 until letters.length - 1) {
            val a = keys.getValue(letters[i]); val b = keys.getValue(letters[i + 1])
            for (step in 0 until 6) {
                val u = step / 6.0
                xs += (a.x + u * (b.x - a.x) + shiftX).toInt()
                ys += (a.y + u * (b.y - a.y) + shiftY).toInt()
                ms += t; t += 15
            }
        }
        val last = keys.getValue(letters.last())
        xs += (last.x + shiftX).toInt(); ys += (last.y + shiftY).toInt(); ms += t
        return SwipePath(xs.toIntArray(), ys.toIntArray(), ms.toIntArray(), keys, 20.0, 58.9, 200, "folded, one-handed")
    }

    @Test fun causalReplayRecoversSystematicThumbBias() {
        val keys = qwertyKeys()
        val words = listOf(
            "world", "water", "right", "from", "home", "please", "time", "after", "work", "school",
            "where", "bright", "send", "about", "phone", "write", "people", "like", "before", "place",
            "first", "could", "again", "watch", "night", "good", "think", "today", "stop", "thanks",
            "brown", "tower", "offer", "each", "feel", "their", "call", "table", "have", "music",
            "earth", "front", "near", "maybe", "final", "bring", "level", "know", "often", "would",
        )
        // Systematic thumb shift: +0.65 key widths right, +0.20 key heights down.
        val samples = words.map { w ->
            val path = syntheticPath(w, keys, shiftX = 13.0, shiftY = 12.0)
            SwipeSample(SwipeSign.Replaced, "other", w, 0, "2027-01-02", path)
        }
        val result = SwipeLearning.replay(samples, reader, minSamplesToEngage = 15)
        assertEquals(words.size, result.evaluated)
        assertTrue("Expected causal learning to repair biased swipes: $result", result.repaired > result.spoiled)
        assertTrue("Expected learned top-1 (${result.learnedTop1}) > base top-1 (${result.baseTop1})", result.learnedTop1 > result.baseTop1)
    }

    @Test fun causalReplayDoesNotHurtUnbiasedSwipes() {
        val keys = qwertyKeys()
        val words = listOf(
            "world", "water", "right", "from", "home", "please", "time", "after", "work", "school",
            "where", "bright", "send", "about", "phone", "write", "people", "like", "before", "place",
            "first", "could", "again", "watch", "night", "good", "think", "today", "stop", "thanks",
        )
        val samples = words.map { w ->
            val path = syntheticPath(w, keys, shiftX = 0.0, shiftY = 0.0)
            SwipeSample(SwipeSign.Right, w, w, 0, "2027-01-02", path)
        }
        val result = SwipeLearning.replay(samples, reader, minSamplesToEngage = 10)
        assertEquals(words.size * SwipeLog.SHARE, result.evaluated)
        assertEquals(0, result.spoiled)
        assertEquals(result.baseTop1, result.learnedTop1)
    }
}
