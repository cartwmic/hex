package ly.anoma.hex.keyboard

import android.text.InputType
import android.view.inputmethod.EditorInfo
import androidx.test.platform.app.InstrumentationRegistry
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import ly.anoma.hex.speech.Spoken
import ly.anoma.hex.typing.*
import org.junit.Assert.*
import org.junit.Test

class StripTimingTest {
    private val runner = InstrumentationRegistry.getInstrumentation()
    private val context = runner.targetContext
    private val model = TypingModel.sharedAsset(context.assets, "en")
    private val grid = KeyGrid(buildMap {
        for ((row, letters) in KeyboardLetters.rows("en").withIndex()) {
            for ((i, c) in letters.withIndex()) {
                put(c, KeyPoint(277.5 + (i - (letters.length - 1) / 2.0) * 24.5, 66.5 + row * 56))
            }
        }
    }, 24.5, 56.0)
    private val pool = Executors.newSingleThreadExecutor()

    private inner class Field(val enabled: Boolean) : KeyboardTextTarget, KeyboardSurface {
        var text = ""
        var strip = emptyList<String>()
        var done = CountDownLatch(1)
        var starts = 0
        var idle = false
        val times = mutableListOf<Long>()
        val work = mutableListOf<Long>()
        val worker = Executor { job ->
            starts++
            val signal = done
            pool.execute {
                val start = System.nanoTime()
                job.run()
                work.add(System.nanoTime() - start)
                signal.countDown()
            }
        }
        val engine = KeyboardEngine(this, TypingPreferences(context.getSharedPreferences("bench", 0)),
            { Spoken.English }, { "en" }, { SpatialDecoder(model) }, candidateWorker = if (enabled) worker else null)
            .also { it.surface = this }

        fun type(letters: String) {
            done = CountDownLatch(1)
            val prior = starts
            runner.runOnMainSync {
                idle = false
                text = "We need another "
                engine.startInput(EditorInfo().apply {
                    inputType = InputType.TYPE_CLASS_TEXT
                    initialSelStart = text.length
                    initialSelEnd = text.length
                })
                engine.configureTyping()
                for (c in letters) {
                    val p = grid.centres.getValue(c)
                    val old = text.length
                    val start = System.nanoTime()
                    engine.letter(c.toString(), p.x, p.y, grid)
                    engine.updateSelection(old, old, text.length, text.length)
                    times.add(System.nanoTime() - start)
                }
                assertEquals(prior, starts)
                idle = true
            }
            assertTrue(done.await(5, TimeUnit.SECONDS))
            runner.runOnMainSync {
                assertEquals("We need another $letters", text)
                assertTrue(strip.size in 1..3)
                assertEquals(prior + if (enabled) 1 else 0, starts)
            }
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
        override fun shown(slots: List<Suggestion?>) { strip = slots.mapNotNull { it?.text }; if (idle && !enabled) done.countDown() }
        override fun undoDictation(shown: Boolean) {}
    }


    @Test fun sentenceModelRunsLocally() {
        val bert = checkNotNull(SentenceModel.open(context.assets))
        val scores = bert.scores("The bananas were finally", listOf("pie", "ripe"))
        android.util.Log.i("StripTiming", "sample logits=$scores")
        assertTrue(scores.getValue("ripe") - scores.getValue("pie") >= 2f)
        val ms = checkNotNull(SentenceModel.sample(context.assets))
        assertTrue(ms > 0)
        android.util.Log.i("StripTiming", "sentence ms per word=$ms")
    }

    @Test fun pairedTiming() {
        val off = Field(false)
        val on = Field(true)
        val words = listOf("bll", "keybiarf", "schedylee", "grae", "kitcjem", "rie", "mointaim", "tomirroe")
        try {
            for (word in words) { off.type(word); on.type(word) }
            off.times.clear(); on.times.clear(); on.work.clear()
            repeat(12) { i ->
                for ((j, word) in words.withIndex()) {
                    if ((i+j)%2 == 0) { off.type(word); on.type(word) }
                    else { on.type(word); off.type(word) }
                }
            }
            for ((label, sample) in listOf("off" to off.times, "on" to on.times, "background" to on.work)) {
                val sorted = sample.sorted()
                android.util.Log.i("StripTiming", "$label n=${sorted.size} median_ns=${sorted[sorted.size/2]} p95_ns=${sorted[(sorted.size*95-1)/100]}")
            }
        } finally { pool.shutdownNow() }
    }
}
