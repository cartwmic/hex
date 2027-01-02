package ly.anoma.hex.keyboard

import android.content.SharedPreferences
import android.text.InputType
import android.view.inputmethod.EditorInfo
import java.io.File
import java.util.concurrent.Executor
import ly.anoma.hex.speech.Spoken
import ly.anoma.hex.typing.*
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SentenceBaselineTest {
    private val model = TypingModel.file(File("src/main/assets/typing/en.hextm"), "en")
    private val grid = KeyGrid(buildMap {
        for ((row, letters) in KeyboardLetters.rows("en").withIndex()) {
            for ((i, c) in letters.withIndex()) {
                put(c, KeyPoint(201 + (i - (letters.length - 1) / 2.0) * 39.5, 66.5 + row * 56))
            }
        }
    }, 39.5, 56.0, KeyRect(64.76, 212.0, 303.1, 257.0))

    private class Defaults(val learning: Boolean, val context: Boolean) : SharedPreferences {
        override fun getBoolean(key: String, def: Boolean) = when (key) {
            TypingPreferences.LEARN_WORDS -> learning
            TypingPreferences.SENTENCE_CONTEXT -> context
            else -> def
        }
        override fun getString(key: String, def: String?) = def
        override fun getStringSet(key: String, def: MutableSet<String>?) = def
        override fun getInt(key: String, def: Int) = def
        override fun getLong(key: String, def: Long) = def
        override fun getFloat(key: String, def: Float) = def
        override fun getAll() = mutableMapOf(TypingPreferences.LEARN_WORDS to learning)
        override fun contains(key: String) = key == TypingPreferences.LEARN_WORDS
        override fun edit(): SharedPreferences.Editor = error("Unexpected preference write")
        override fun registerOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) {}
        override fun unregisterOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) {}
    }

    private inner class Replay(learning: Boolean = false, worker: Executor? = null, context: Boolean = false,
        score: ((String, List<String>) -> Map<String, Float>)? = null) : KeyboardTextTarget, KeyboardSurface {
        var text = ""
        var strip = emptyList<String>()
        val learned = mutableListOf<String>()
        private var now = 0L
        val engine = KeyboardEngine(this, TypingPreferences(Defaults(learning, context)), { Spoken.English }, { "en" },
            { SpatialDecoder(model) }, readPersonal = { PersonalWords(it, learned, emptyMap()) },
            main = null, candidateWorker = worker, sentenceScores = score, clock = { now }, rememberSpelling = { language, word ->
                assertEquals("en", language)
                learned.add(word)
            }, learnWord = { word, language ->
                assertEquals("en", language)
                learned.add(word)
            }).also { it.surface = this }

        fun type(before: String, token: String, privateField: Boolean = false) {
            text = "$before "
            strip = emptyList()
            engine.startInput(EditorInfo().apply {
                inputType = InputType.TYPE_CLASS_TEXT
                imeOptions = if (privateField) EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING else 0
                initialSelStart = text.length
                initialSelEnd = text.length
            })
            engine.configureTyping()
            for (c in token) {
                val p = grid.centres.getValue(c.lowercaseChar())
                val old = text.length
                now += 200
                engine.letter(c.toString(), p.x, p.y, grid)
                engine.updateSelection(old, old, text.length, text.length)
            }
            assertEquals("$before $token", text)
            assertTrue("No strip for $text", strip.isNotEmpty())
        }

        fun space() {
            now += 200
            engine.space(KeyPoint(201.0, 234.5), grid)
            assertTrue(text.endsWith(' '))
            engine.personalWordsChanged()
        }

        override val connected = true
        override fun before(length: Int) = text.takeLast(length)
        override fun after(length: Int) = ""
        override fun selected(): String? = null
        override fun capsMode(mask: Int) = 0
        override fun commit(text: String): Boolean { this.text += text; return true }
        override fun deleteBefore(length: Int): Boolean { text = text.dropLast(length); return true }
        override fun deleteCodePointsBefore(count: Int) = deleteBefore(count)
        override fun beginBatch() {}
        override fun endBatch() {}
        override fun setSelection(start: Int, end: Int) = false
        override fun performEditorAction(id: Int) = false
        override fun defaultEditorAction() = false
        override fun sendKey(code: Int) = error("Unexpected key event")
        override fun showPage(page: KeyboardPage) {}
        override fun shown(slots: List<Suggestion?>) { strip = slots.mapNotNull { it?.text } }
        override fun undoDictation(shown: Boolean) {}
    }

    @Test fun sentences() {
        val rows = listOf("sentence-baseline", "thumb-sentences").flatMap {
            File("../benchmark/typing/$it.tsv").readLines().drop(1)
        }
        assertTrue(rows.isNotEmpty())
        val replay = Replay()
        val changed = mutableListOf<String>()
        for (row in rows) {
            val (group, before, typed, expected) = row.split('\t')
            replay.type(before, typed)
            val offers = replay.strip
            replay.space()
            val correct = replay.text == "$before $expected "
            println("sentence\t$row\t${replay.text.trimEnd()}\t$correct\t${expected in offers}\t${offers.joinToString("|")}")
            if (group == "keep" && !correct) changed.add("$before $typed -> ${replay.text}")
        }
        assertTrue(changed.joinToString("\n"), changed.isEmpty())
    }

    @Test fun ambiguousOmissionKeepsTheTapsAndOffersBothSpellings() {
        for (before in listOf("For the race we ran another", "For the gold rush they opened a")) {
            val replay = Replay()
            replay.type(before, "mie")
            assertTrue(replay.strip.containsAll(listOf("mile", "mine")))
            replay.space()
            assertEquals("$before mie ", replay.text)
        }
    }

    @Test fun missingLetterOfferLeavesSpaceAlone() {
        val replay = Replay(worker = Executor { it.run() })
        replay.type("She caught the ball in her", "and")
        assertTrue("hand" in replay.strip && "and" in replay.strip)
        replay.space()
        assertEquals("She caught the ball in her and ", replay.text)
    }

    @Test fun extraSuggestionsKeepPersonalCompletions() {
        val replay = Replay(worker = Executor { it.run() })
        replay.learned.add("Zorbex")
        replay.type("We visited", "zor")
        assertTrue("Zorbex" in replay.strip)
    }

    @Test fun delayedOffersCannotFollowTheSameWordIntoAPrivateField() {
        var pending: Runnable? = null
        val replay = Replay(worker = Executor { pending = it })
        replay.type("We visited", "bll")
        val old = checkNotNull(pending)
        pending = null
        replay.type("We visited", "bll", privateField = true)
        assertEquals(null, pending)
        val unchanged = replay.strip
        old.run()
        assertEquals(unchanged, replay.strip)
    }

    @Test fun contextOnlyChangesAReadyFixInTheSameField() {
        val prefix = "The bananas were finally"
        var calls = 0
        val score = { before: String, choices: List<String> ->
            calls++
            assertEquals(prefix, before.trim())
            assertTrue(choices.containsAll(listOf("pie", "ripe")))
            choices.associateWith { if (it == "ripe") 4f else 0f }
        }
        val immediate = Executor { it.run() }
        val off = Replay(worker = immediate, score = score)
        off.type(prefix, "ipe")
        off.space()
        assertEquals("$prefix pie ", off.text)
        val privateInput = Replay(worker = immediate, context = true, score = score)
        privateInput.type(prefix, "ipe", privateField = true)
        val pending = ArrayDeque<Runnable>()
        val late = Replay(worker = Executor { pending.addLast(it) }, context = true, score = score)
        late.type(prefix, "ipe")
        pending.removeLast().run()
        val waiting = pending.removeLast()
        late.space()
        waiting.run()
        assertEquals(off.text, late.text)
        assertEquals(0, calls)
        val ready = Replay(worker = immediate, context = true, score = score)
        ready.type(prefix, "ipe")
        ready.space()
        assertEquals("$prefix ripe ", ready.text)
        assertEquals(1, calls)
    }

    @Test fun agreementSavesOnlyAnInsertionAndNeverStartsANewCorrection() {
        val scores = mapOf("hope" to 1f, "rope" to 0f)
        assertEquals("hope", SentenceChoice.choose("ope", "hope", scores)?.replacement)
        assertEquals(null, SentenceChoice.choose("ope", null, scores)?.replacement)
        assertEquals(null, SentenceChoice.choose("ope", "rope", scores)?.replacement)
        assertEquals(null, SentenceChoice.choose("oast", "past", mapOf("past" to 1f, "coast" to 0f))?.replacement)
    }

    @Test fun unpromptedLearning() {
        for ((before, word) in listOf("We invited" to "Zelvori", "We installed" to "brindleflux")) {
            val replay = Replay(learning = true)
            val prefix = word.take(4)
            replay.type("We mentioned", prefix)
            assertTrue(word !in replay.strip)
            for (attempt in 1..3) {
                replay.type(before, word)
                replay.space()
                if (attempt == 1) assertTrue(replay.learned.isEmpty())
                val committed = replay.text.trimEnd()
                replay.type("We mentioned", prefix)
                println("learning\t$before $word\t$attempt\t$committed\t${replay.learned.joinToString("|")}\t${word in replay.strip}\t${replay.strip.joinToString("|")}")
            }
            assertEquals(listOf(word), replay.learned)
            assertTrue(word in replay.strip)
        }
    }

    @Test fun explicitKeepControl() {
        val replay = Replay(learning = true)
        replay.type("We invited", "Zelvori")
        assertTrue("Zelvori" in replay.strip)
        replay.engine.pickSuggestion("Zelvori")
        assertEquals(listOf("Zelvori"), replay.learned)
        replay.engine.personalWordsChanged()
        replay.type("We mentioned", "Zelv")
        assertTrue("Zelvori" in replay.strip)
    }

    @Test fun privateVocabularyCountsPunctuationAndKeptSpellings() {
        val replay = Replay()
        replay.type("We invited", "Zelvori")
        replay.engine.type(".")
        assertTrue(replay.learned.isEmpty())
        replay.type("We invited", "Zelvori")
        replay.engine.pickSuggestion("Zelvori")
        assertEquals(listOf("Zelvori"), replay.learned)
    }

    @Test fun privateFieldsDoNotTeach() {
        val replay = Replay(learning = true)
        repeat(3) {
            replay.type("We invited", "Zelvori", privateField = true)
            replay.space()
        }
        assertTrue(replay.learned.isEmpty())
        replay.type("We mentioned", "Zelv")
        assertTrue("Zelvori" !in replay.strip)
    }

    @Test fun swipeAlternativesReorderWithoutChangingCommittedWord() {
        val readings = listOf("sun", "sin", "son", "sum", "run", "fun")
        val costs = mapOf("sun" to 10.0, "sin" to 11.0, "son" to 11.2, "sum" to 11.4, "run" to 11.8, "fun" to 12.0)
        val score: (String, List<String>) -> Map<String, Float> = { prefix, words ->
            assertEquals("I went for a", prefix)
            words.associateWith { if (it == "run") 10f else 0f }
        }
        val immediate = Executor { it.run() }

        // Context off: original strip order (sin, son, sum), committed word stays "sun".
        val off = Replay(worker = immediate, context = false, score = score)
        off.type("I went for a", "")
        off.engine.beginSwipe()
        off.engine.endSwipe(readings, costs)
        assertEquals("I went for a sun", off.text)
        assertEquals(listOf("sin", "son", "sum"), off.strip)

        // Context on: committed word NEVER changes ("sun"), "run" (rank 5) surfaces in slot 1 of strip.
        val on = Replay(worker = immediate, context = true, score = score)
        on.type("I went for a", "")
        on.engine.beginSwipe()
        on.engine.endSwipe(readings, costs)
        assertEquals("I went for a sun", on.text)
        assertEquals("run", on.strip.first())
        // Tapping the surfaced alternative replaces the swiped word cleanly.
        on.engine.pickSuggestion("run")
        assertEquals("I went for a run", on.text)
    }
}
