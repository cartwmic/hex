package ly.anoma.hex.keyboard

import android.text.InputType
import android.view.inputmethod.EditorInfo
import java.io.File
import java.util.Random
import ly.anoma.hex.speech.Spoken
import ly.anoma.hex.SWIPE_REPORT_SAYS
import ly.anoma.hex.typing.KeyGrid
import ly.anoma.hex.typing.KeyPoint
import ly.anoma.hex.typing.SpatialDecoder
import ly.anoma.hex.typing.Suggestion
import ly.anoma.hex.typing.SwipeLmOutcome
import ly.anoma.hex.typing.TypingModel
import ly.anoma.hex.typing.TypingPreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], application = android.app.Application::class)
class SwipeLogTest {
    @get:Rule val folder = TemporaryFolder()
    private lateinit var log: SwipeLog
    private val keys = KeyGrid("qwertyuiop".mapIndexed { i, c -> c to KeyPoint(15.0 + 30 * i, 20.0) }.toMap() +
        "asdfghjkl".mapIndexed { i, c -> c to KeyPoint(30.0 + 30 * i, 60.0) } + "zxcvbnm".mapIndexed { i, c -> c to KeyPoint(60.0 + 30 * i, 100.0) }, 30.0, 40.0)
    private val path = SwipePath.of(doubleArrayOf(45.0, 120.0), doubleArrayOf(20.0, 60.0), doubleArrayOf(5.0, 5.25), 2, keys, 200, "folded, one-handed")

    /** Every right swipe is kept too, so a test sees all of them. */
    private object Always : kotlin.random.Random() { override fun nextBits(bitCount: Int) = 0 }
    @Before fun open() { log = SwipeLog(File(folder.root, "swipes"), { it.run() }, Always) { "2027-01-02" } }

    private inner class Field(type: Int = InputType.TYPE_CLASS_TEXT, options: Int = 0, on: Boolean = true) : KeyboardTextTarget, KeyboardSurface {
        var text = "See you "
        private val context = RuntimeEnvironment.getApplication()
        val engine = KeyboardEngine(this, TypingPreferences(context), { Spoken.English }, { "en" },
            { SpatialDecoder(TypingModel.sharedAsset(context.assets, it)) }, main = null, clock = { 0L },
            swipeWatch = { if (on) log.watch else null }).also {
            it.surface = this
            it.startInput(EditorInfo().apply { inputType = type; imeOptions = options; initialSelStart = text.length; initialSelEnd = text.length })
            it.configureTyping()
        }
        fun swipe(vararg readings: String) { engine.beginSwipe(); engine.endSwipe(readings.toList(), path = path) }
        fun key(c: Char) = keys.centres.getValue(c).let { engine.letter(c.toString(), it.x, it.y, keys) }
        fun leave() = engine.leave()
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
        override fun sendKey(code: Int) {}
        override fun showPage(page: KeyboardPage) {}
        override fun shown(slots: List<Suggestion?>) {}
        override fun undoDictation(shown: Boolean) {}
    }
    private fun kept() = log.kept().map { "${it.sign} ${it.word}>${it.became} ${it.place}" }

    @Test fun anotherWordPickedIsASureMiss() {
        Field().run { swipe("world", "would", "word"); engine.pickSuggestion("word"); swipe("again"); leave() }
        assertEquals(listOf("Picked world>word 2", "Right again>again 0"), kept())
    }
    @Test fun goingBackToTheFirstWordIsNoMiss() {
        Field().run { swipe("world", "would"); engine.pickSuggestion("would"); engine.pickSuggestion("world"); leave() }
        assertEquals(listOf("Right world>world 0"), kept())
    }
    @Test fun deletedAndSwipedAgain() {
        Field().run { swipe("world", "would"); engine.delete(); swipe("would", "world"); leave() }
        assertEquals(listOf("Replaced world>would 1", "Right would>would 0"), kept())
    }
    @Test fun deletedAndTyped() {
        Field().run { swipe("world", "would"); engine.delete(); for (c in "tomorrow") key(c); engine.space(); leave() }
        assertEquals(listOf("Replaced world>tomorrow 0"), kept())
    }
    @Test fun onlyDeletedIsUnsure() {
        Field().run { swipe("world", "would"); engine.delete(); leave() }
        assertEquals(listOf("Deleted world> 0"), kept())
        assertTrue(log.report("x")!!.contains("1 swipes, 0 misread (0.0%)"))
    }
    @Test fun deletedAndPutBackIsNoMiss() {
        Field().run { swipe("world", "would"); engine.delete(); engine.pickSuggestion("world"); leave() }
        assertEquals(listOf("Right world>world 0"), kept())
    }

    private fun nothing(type: Int, options: Int = 0) {
        Field(type, options).run { swipe("world", "would"); engine.pickSuggestion("would"); swipe("again"); leave() }
        assertEquals(emptyList<String>(), kept()); assertNull(log.report("x"))
        assertFalse(File(folder.root, "swipes").exists())
    }
    @Test fun nothingFromPasswords() {
        nothing(InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD)
        nothing(InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD)
        nothing(InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD)
    }
    @Test fun nothingFromFieldsThatAskNotToBeLearnedFrom() = nothing(InputType.TYPE_CLASS_TEXT, EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING)
    /** Chrome marks every field of an incognito tab, with its own action and flags beside the one that says so. */
    @Test fun nothingFromIncognito() = nothing(
        InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_WEB_EDIT_TEXT or InputType.TYPE_TEXT_FLAG_AUTO_CORRECT,
        EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING or EditorInfo.IME_FLAG_NO_FULLSCREEN or EditorInfo.IME_ACTION_GO)
    @Test fun nothingFromWebAddresses() = nothing(InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI)
    @Test fun nothingWhileOffAndOffAtFirst() {
        assertFalse(TypingPreferences(RuntimeEnvironment.getApplication()).swipeReport)
        Field(on = false).run { swipe("world", "would"); engine.pickSuggestion("would"); leave() }
        assertEquals(emptyList<String>(), kept())
    }

    @Test fun noWordsAroundASwipe() {
        Field().run { text = "My secret plan for Bob "; swipe("world", "would"); engine.pickSuggestion("would")
            for (c in "friend") key(c); engine.space(); leave() }
        val all = File(folder.root, "swipes").listFiles()!!.joinToString("\n") { it.readText() } + log.report("x")
        assertTrue("world" in all && "would" in all)
        for (word in listOf("secret", "plan", "Bob", "friend")) assertFalse(word, word in all)
    }
    @Test fun onlyAShareOfTheRightWords() {
        val some = SwipeLog(File(folder.root, "share"), { it.run() }, kotlin.random.Random(7)) { "d" }
        repeat(1000) { some.watch.swiped(path, "world", emptyList(), "") }
        some.watch.settle()
        assertTrue(some.kept().size in 150..250)
        assertTrue(some.report("x")!!.contains("1000 swipes, 0 misread"))
    }
    @Test fun keptInTheFolderAndroidLeavesOutOfBackups() {
        val context = RuntimeEnvironment.getApplication()
        assertEquals(context.noBackupFilesDir, SwipeLog.folder(context.noBackupFilesDir).parentFile)
        val rules = File("src/main/res/xml/data_extraction_rules.xml").readText()
        assertEquals(2, Regex("""exclude domain="root" path="."""").findAll(rules).count())
        assertTrue("android:allowBackup=\"false\"" in File("src/main/AndroidManifest.xml").readText())
    }
    /** The page that shows the report is the only code that reads what is kept, and it copies the text it shows. */
    @Test fun leavesThePhoneOnlyByTheCopyOfTheReportShown() {
        val users = File("src/main").walk().filter { it.extension == "kt" && "SwipeLog" in it.readText() }.map { it.name }.toSortedSet()
        assertEquals(sortedSetOf("HexKeyboard.kt", "SwipeLog.kt", "SwipeReportPage.kt", "TypingPreferences.kt"), users)
        val page = File("src/main/java/ly/anoma/hex/SwipeReportPage.kt").readText()
        assertTrue("Label(report," in page && "hexClip(\"Hex swipe report\", report)" in page && ".kept()" !in page)
        Field().run { swipe("world", "would"); engine.pickSuggestion("would"); leave() }
        assertFalse("paths stay out of the report", "45,20,0" in log.report("x")!!)
        assertTrue("45,20,0" in File(folder.root, "swipes/swipes.tsv").readText())
    }

    @Test fun readBackAfterARestartAndDamage() {
        Field().run { swipe("world", "would"); engine.pickSuggestion("would"); leave() }
        File(folder.root, "swipes/swipes.tsv").appendText("Picked\tcut sh")
        val again = SwipeLog(File(folder.root, "swipes"), { it.run() }, Always) { "later" }
        val one = again.kept().single()
        assertEquals("world would 1 200 folded, one-handed", "${one.word} ${one.became} ${one.place} ${one.path.widthDp} ${one.path.mode}")
        assertEquals(0.0, one.path.off("would", end = false)!!, 1e-9)
        assertEquals(1.0, one.path.off("dad", end = true)!! / (30.0 / 30.0), 1e-9)
        assertTrue(again.report("22")!!.contains("world → would · picked another word (sure) · choice 1 in the strip · start 0.0"))
    }
    @Test fun deletingLeavesNothingEvenFromASwipeOnItsWay() {
        val waiting = ArrayList<Runnable>()
        val slow = SwipeLog(File(folder.root, "slow"), { waiting.add(it) }, Always) { "d" }
        slow.watch.swiped(path, "world", emptyList(), ""); slow.watch.settle()
        slow.clear(); waiting.forEach(Runnable::run)
        assertNull(slow.report("x")); assertEquals(0, slow.kept().size)
    }
    @Test fun theSwitchSaysWhatIsKept() {
        for (said in listOf("one in 5", "passwords", "private tabs", "never the words around", "stays on this phone", "no backup"))
            assertTrue(said, said in SWIPE_REPORT_SAYS)
    }
    @Test fun largerSwipeLmTimingSurvivesRestartAndClearsWithReport() {
        log.recordLm(SwipeLmOutcome.InTime)
        log.recordLm(SwipeLmOutcome.TimedOut)
        Field().run { swipe("world", "would"); leave() }
        log.recordLm(SwipeLmOutcome.InTime)
        val expected = "Larger swipe language model: 3 swipes tried, 2 in time, 1 over 50 ms (old way answered)."
        assertTrue(expected in log.report("24")!!)
        // LM counts live in lm.tsv, not counts.tsv, so older versions reading counts.tsv never break.
        assertFalse("lm\t" in File(folder.root, "swipes/counts.tsv").readText())
        assertTrue(File(folder.root, "swipes/lm.tsv").isFile)
        val again = SwipeLog(File(folder.root, "swipes"), { it.run() }, Always) { "later" }
        assertTrue(expected in again.report("24")!!)
        again.clear()
        assertNull(again.report("24"))
        assertFalse(File(folder.root, "swipes/lm.tsv").exists())
    }
}
