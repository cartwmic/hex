package ly.anoma.hex.speech

import java.io.File
import java.io.RandomAccessFile
import java.nio.file.Files
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class DictationHistoryTest {
    private val dir: File = Files.createTempDirectory("dictations").toFile()
    @After fun gone() { dir.deleteRecursively() }

    private fun samples(n: Int) = ShortArray(n) { (it * 7 - 20_000).toShort() }

    @Test fun keepsWordsAndRecording() {
        val history = DictationHistory(dir)
        val (id, recording) = history.begin(1_000, "Small")
        val said = samples(4_000)
        recording.append(said, 4_000)
        recording.close()
        history.finish(id, "one\ntwo = “three” 中文", null, "Turbo")
        val entry = DictationHistory(dir).entries().single()
        assertEquals("one\ntwo = “three” 中文", entry.text)
        assertEquals("Turbo", entry.model)
        assertEquals(1_000L, entry.at)
        assertArrayEquals(said, FileRecording.read(history.file(id), 0, entry.samples))
    }

    /** The process dies while the person speaks: nothing closes the file and no outcome is written. */
    @Test fun recordingSurvivesAKill() {
        val (id, recording) = DictationHistory(dir).begin(1_000, "Small")
        val said = samples(50_000)
        for (at in 0 until 50_000 step 640) said.copyOfRange(at, minOf(50_000, at + 640)).let { recording.append(it, it.size) }
        val restarted = DictationHistory(dir)
        val entry = restarted.entries().single()
        assertNull(restarted.progress(id))
        assertEquals("", entry.text)
        assertEquals(50_000, entry.samples)
        assertArrayEquals(said, FileRecording.read(restarted.file(id), 0, 50_000))
        // Players read the length from the header, which only a close writes.
        val header = ByteArray(FileRecording.HEADER)
        RandomAccessFile(restarted.file(id), "r").use { it.readFully(header) }
        assertArrayEquals(SpeechUpload.header(50_000), header)
    }

    @Test fun failedRetryKeepsTheWords() {
        val history = DictationHistory(dir)
        val (id, recording) = history.begin(1, "Small")
        recording.append(samples(640), 640); recording.close()
        history.finish(id, "first words", null)
        history.finish(id, null, "Can’t reach server.", "My server")
        val entry = history.entry(id)!!
        assertEquals("first words", entry.text)
        assertEquals("Small", entry.model)
        assertEquals("Can’t reach server.", entry.note)
    }

    @Test fun deletesAndClearsWithoutTouchingTheOneGoingOn() {
        val history = DictationHistory(dir)
        val ids = List(3) { history.begin(5, "Small").also { (_, r) -> r.append(samples(640), 640); r.close() }.first }
        assertEquals(3, ids.toSet().size)
        history.finish(ids[0], "a", null); history.finish(ids[1], "b", null)
        history.delete(ids[0])
        assertEquals(listOf(ids[2], ids[1]), history.entries().map { it.id })
        history.clear()
        assertEquals(listOf(ids[2]), history.entries().map { it.id })
        history.finish(ids[2], null, "Discarded")
        history.clear()
        assertEquals(0L, history.bytes())
        assertTrue(dir.list()!!.isEmpty())
    }

    @Test fun memoryRecordingCrossesMinutes() {
        val recording = MemoryRecording(minute = 1_000)
        val said = samples(2_750)
        for (at in 0 until 2_750 step 640) said.copyOfRange(at, minOf(2_750, at + 640)).let { recording.append(it, it.size) }
        assertArrayEquals(said, recording.read(0, 2_750))
        assertArrayEquals(said.copyOfRange(990, 2_010), recording.read(990, 2_010))
    }

    @Test fun clocks() {
        assertEquals("0:05", clock(5)); assertEquals("15:00", clock(900)); assertEquals("1:01:05", clock(3_665))
    }
}
