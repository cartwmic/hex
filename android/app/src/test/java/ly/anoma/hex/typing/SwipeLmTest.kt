package ly.anoma.hex.typing

import android.text.InputType
import android.view.inputmethod.EditorInfo
import java.io.File
import ly.anoma.hex.keyboard.KeyboardEngine
import ly.anoma.hex.keyboard.KeyboardPage
import ly.anoma.hex.keyboard.KeyboardSurface
import ly.anoma.hex.keyboard.KeyboardTextTarget
import ly.anoma.hex.speech.ModelStore
import ly.anoma.hex.speech.Spoken
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], application = android.app.Application::class)
class SwipeLmTest {
    @Test fun rerankPromotesRunnerUpOnlyPastMargin() {
        val cands = listOf(
            SwipeDecoder.Candidate("world", cost = 8.0, lmCost = 3.0),
            SwipeDecoder.Candidate("would", cost = 8.5, lmCost = 3.5),
            SwipeDecoder.Candidate("word", cost = 9.0, lmCost = 4.0),
        )
        // Small LM gain (0.2 nats) below default margin 0.5: top-1 must stay "world".
        val smallGain = SwipeLmRerank.rerank(cands, floatArrayOf(-5.0f, -4.5f, -8.0f), wLm = 0.4, alpha = 0.8, margin = 0.5)
        assertEquals("world", smallGain.first().text)

        // Clear LM gain: "would" is much likelier in context -> promoted to top-1.
        val clearGain = SwipeLmRerank.rerank(cands, floatArrayOf(-9.0f, -2.0f, -8.0f), wLm = 0.4, alpha = 0.8, margin = 0.5)
        assertEquals("would", clearGain.first().text)
        assertEquals("word", clearGain[1].text)
    }

    @Test fun rerankRequiresLanguageModelPreferenceOverTopOne() {
        // Runner-up beats combined score by 0.80 nats solely because wLm reduces the unigram prior,
        // while the LM only prefers it by +0.21 nats (< 0.5 minLmGain): top-1 must stay "due".
        val closeLm = listOf(
            SwipeDecoder.Candidate("due", cost = 12.26, lmCost = 9.17),
            SwipeDecoder.Candidate("die", cost = 12.30, lmCost = 10.29),
        )
        val guarded = SwipeLmRerank.rerank(closeLm, floatArrayOf(-10.15f, -9.94f))
        assertEquals("due", guarded.first().text)

        // Runner-up loses in LM (-0.57 nats) despite winning combined via spatial/prior shift: top-1 stays "car".
        val worseLm = listOf(
            SwipeDecoder.Candidate("car", cost = 10.0, lmCost = 5.0),
            SwipeDecoder.Candidate("cat", cost = 10.4, lmCost = 8.0),
        )
        assertEquals("car", SwipeLmRerank.rerank(worseLm, floatArrayOf(-7.0f, -7.57f)).first().text)
    }

    @Test fun rerankGuardedOrderSurvivesSwipeReaderRanked() {
        val reader = SwipeReader(SpatialDecoder(TypingModel.file(File("src/main/assets/typing/en.hextm"), "en")))

        // Guarded by margin (< 0.5 combined gain): returned cost must keep "world" first through reader.ranked().
        val marginBlocked = SwipeLmRerank.rerank(
            listOf(
                SwipeDecoder.Candidate("world", cost = 8.0, lmCost = 3.0),
                SwipeDecoder.Candidate("would", cost = 8.5, lmCost = 3.5),
            ),
            floatArrayOf(-5.0f, -4.5f),
            wLm = 0.4, alpha = 0.8, margin = 0.5, minLmGain = 0.5,
        )
        assertEquals("world", reader.ranked(marginBlocked).first())

        // Guarded by minLmGain (+0.21 < 0.5, even though combined favors "die" by 0.80): must keep "due" first.
        val lmGainBlocked = SwipeLmRerank.rerank(
            listOf(
                SwipeDecoder.Candidate("due", cost = 12.26, lmCost = 9.17),
                SwipeDecoder.Candidate("die", cost = 12.30, lmCost = 10.29),
            ),
            floatArrayOf(-10.15f, -9.94f),
        )
        assertEquals("due", reader.ranked(lmGainBlocked).first())
        assertTrue(lmGainBlocked[0].cost < lmGainBlocked[1].cost)

        // Unblocked promotion: "would" stays first through reader.ranked().
        val promoted = SwipeLmRerank.rerank(
            listOf(
                SwipeDecoder.Candidate("world", cost = 8.0, lmCost = 3.0),
                SwipeDecoder.Candidate("would", cost = 8.5, lmCost = 3.5),
            ),
            floatArrayOf(-9.0f, -2.0f),
        )
        assertEquals("would", reader.ranked(promoted).first())
    }

    @Test fun rerankFailsClosedOnNonFiniteLogProbs() {
        val cands = listOf(
            SwipeDecoder.Candidate("world", cost = 8.0, lmCost = 3.0),
            SwipeDecoder.Candidate("would", cost = 8.5, lmCost = 3.5),
        )
        val out = SwipeLmRerank.rerank(cands, floatArrayOf(Float.NaN, -1.0f))
        assertEquals(cands, out)
    }

    @Test fun modelStoreSwipeLmIsPinnedAndWifiFirst() {
        assertTrue(ModelStore.swipeLm.wifiFirst)
        assertEquals(145, ModelStore.swipeLm.megabytes)
        assertTrue(ModelStore.swipeLm.fileName.endsWith(".gguf"))
    }

    @Test fun timeoutStatsCountSlowSwipesAndFormatReportLine() {
        val stats = SwipeLmStats()
        assertEquals(null, stats.reportLine())
        stats.recordInTime()
        stats.recordInTime()
        stats.recordTimeout()
        assertEquals(3, stats.attempted)
        assertEquals(2, stats.inTime)
        assertEquals(1, stats.timedOut)
        assertEquals(
            "Larger swipe language model: 3 swipes tried, 2 in time, 1 over 50 ms (old way answered).",
            stats.reportLine(),
        )
        stats.reset()
        assertEquals(null, stats.reportLine())
    }

    @Test fun swipeLmIsOffByDefaultAndBlockedInPrivateOrPasswordFields() {
        val context = RuntimeEnvironment.getApplication()
        val prefs = TypingPreferences(context)
        assertFalse(prefs.swipeLm)

        val seenPrefixes = ArrayList<String>()
        fun tryField(enabled: Boolean, type: Int, options: Int, text: String) {
            prefs.swipeLm = enabled
            val target = object : KeyboardTextTarget, KeyboardSurface {
                override val connected = true
                override fun before(length: Int) = text.takeLast(length)
                override fun after(length: Int) = ""
                override fun selected(): String? = null
                override fun capsMode(mask: Int) = 0
                override fun commit(text: String) = true
                override fun deleteBefore(length: Int) = true
                override fun deleteCodePointsBefore(count: Int) = true
                override fun beginBatch() {}
                override fun endBatch() {}
                override fun setSelection(start: Int, end: Int) = false
                override fun performEditorAction(id: Int) = false
                override fun defaultEditorAction() = false
                override fun sendKey(code: Int) {}
                override fun showPage(page: KeyboardPage) {}
                override fun shown(slots: List<Suggestion?>) {}
                override fun undoDictation(shown: Boolean) {}
            }
            val engine = KeyboardEngine(
                target, prefs, { Spoken.English }, { "en" },
                { SpatialDecoder(TypingModel.sharedAsset(context.assets, it)) },
                main = null, clock = { 0L },
                swipeLmPrepare = { seenPrefixes += it },
                swipeLmRerank = { p, c -> seenPrefixes += "score:$p"; c },
            ).also {
                it.surface = target
                it.startInput(EditorInfo().apply { inputType = type; imeOptions = options; initialSelStart = text.length; initialSelEnd = text.length })
                it.configureTyping()
            }
            engine.beginSwipe()
            engine.rerankSwipe(listOf(
                SwipeDecoder.Candidate("world", 8.0, 3.0),
                SwipeDecoder.Candidate("would", 8.5, 3.5),
            ))
        }

        // Off -> never called.
        tryField(false, InputType.TYPE_CLASS_TEXT, 0, "See you ")
        // Password -> never called.
        tryField(true, InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD, 0, "See you ")
        // Incognito / no personalized learning -> never called.
        tryField(true, InputType.TYPE_CLASS_TEXT, EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING, "See you ")
        // URI -> never called.
        tryField(true, InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI, 0, "See you ")
        // Blank prefix (sentence start) -> never called.
        tryField(true, InputType.TYPE_CLASS_TEXT, 0, "")
        assertEquals(emptyList<String>(), seenPrefixes)

        // Normal plain text field with non-empty prefix when enabled -> called.
        tryField(true, InputType.TYPE_CLASS_TEXT, 0, "See you ")
        assertEquals(listOf("See you", "score:See you"), seenPrefixes)
        prefs.swipeLm = false
    }
}
