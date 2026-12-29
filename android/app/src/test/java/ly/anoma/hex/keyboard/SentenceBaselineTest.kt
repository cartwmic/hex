package ly.anoma.hex.keyboard

import android.content.SharedPreferences
import android.text.InputType
import android.view.inputmethod.EditorInfo
import java.io.File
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

    private class Defaults(val learning: Boolean) : SharedPreferences {
        override fun getBoolean(key: String, def: Boolean) = if (key == TypingPreferences.LEARN_WORDS) learning else def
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

    private inner class Replay(learning: Boolean = false) : KeyboardTextTarget, KeyboardSurface {
        var text = ""
        var strip = emptyList<String>()
        val learned = mutableListOf<String>()
        private var now = 0L
        val engine = KeyboardEngine(this, TypingPreferences(Defaults(learning)), { Spoken.English }, { "en" },
            { SpatialDecoder(model) }, readPersonal = { PersonalWords(it, learned, emptyMap()) },
            main = null, clock = { now }, rememberSpelling = { language, word ->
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
        val rows = File("../benchmark/typing/context-pairs.tsv").readLines().drop(1)
        val cases = rows.map { it.split('\t') }
        val mistakes = cases.filter { it[0] == "context" }
        val controls = cases.filter { it[0] == "keep" }
        assertEquals(mistakes.map { it[1] to it[3] }, controls.map { it[1] to it[2] })
        assertTrue(controls.all { it[2] == it[3] })
        assertTrue(mistakes.groupBy { it[2] }.values.all { pair ->
            pair.size == 2 && pair[0][3] != pair[1][3] &&
                pair.all { (_, _, typed, expected) -> expected.indices.any { expected.removeRange(it, it + 1) == typed } }
        })
        val previous = listOf("thumb-sentences", "context-held-out", "sentence-baseline").associateWith { name ->
            File("../benchmark/typing/$name.tsv").readLines().drop(1).filter { it.startsWith("context\t") }
        }
        val oldTypos = previous.values.flatten().map { it.split('\t')[2] }.toSet()
        assertTrue(mistakes.none { it[2] in oldTypos })
        val reference = previous.getValue("thumb-sentences").map { "reference" + it.removePrefix("context") }
        for (line in rows + reference) {
            val (_, before, typed, expected) = line.split('\t')
            val replay = Replay()
            replay.type(before, typed)
            val offers = replay.strip
            replay.space()
            assertTrue(replay.text.startsWith("$before "))
            val correct = replay.text == "$before $expected "
            println("sentence\t$line\t${replay.text.trimEnd()}\t$correct\t${expected in offers}\t${offers.joinToString("|")}")
        }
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
}
