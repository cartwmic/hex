package ly.anoma.hex.speech

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.file.Files
import java.util.Base64

class NpuWhisperStoreTest {
    @Test fun pinnedBundleMetadataMatchesExpectedSize() {
        assertEquals(5, NpuWhisperStore.unpackedFiles.size)
        assertEquals(826_574_323L, NpuWhisperStore.downloadBytes)
        assertEquals(827, NpuWhisperStore.megabytes)
        assertEquals(982_531_735L, NpuWhisperStore.unpackedBytes)
        assertEquals(983, NpuWhisperStore.unpackedMegabytes)
    }

    @Test fun emptyDirectoryIsNotInstalled() {
        val root = Files.createTempDirectory("npu-whisper-test").toFile()
        try {
            assertNull(NpuWhisperStore.installedIn(root))
            assertNull(NpuWhisperStore.verifiedIn(root))
            val dir = NpuWhisperStore.dirIn(root)
            dir.mkdirs()
            dir.resolve("multilingual.tiktoken").writeText("wrong")
            assertNull(NpuWhisperStore.installedIn(root))
            NpuWhisperStore.deleteIn(root)
            assertFalse(dir.exists())
        } finally {
            root.deleteRecursively()
        }
    }

    @Test fun tiktokenDecoderDecodesUtf8AndSkipsSpecialTokens() {
        val tmp = Files.createTempFile("tiktoken-test", ".txt").toFile()
        try {
            val enc = Base64.getEncoder()
            tmp.writeText(
                listOf(
                    "${enc.encodeToString("Hello".toByteArray())} 10",
                    "${enc.encodeToString(", world!".toByteArray())} 11",
                ).joinToString("\n"),
            )
            val decoder = TiktokenDecoder.load(tmp)
            val text = decoder.decode(intArrayOf(50258, 50259, 50360, 50364, 10, 11, 50257))
            assertEquals("Hello, world!", text)
        } finally {
            tmp.delete()
        }
    }

    @Test fun diagnosticReportContainsNoSpokenText() {
        val report = NpuWhisperRecognizer.Diagnostics(
            chip = "Qualcomm SM8750 (hw: qcom)",
            qnnFound = true,
            loadMs = 640L,
            clipTimesMs = listOf("2.5 s clip" to 210L, "11 s clip" to 380L),
            error = null,
        ).format()
        assertTrue(report.contains("Chip: Qualcomm SM8750"))
        assertTrue(report.contains("AI chip (QNN HTP) found: yes"))
        assertTrue(report.contains("Model load: 0.64s (640 ms)"))
        assertTrue(report.contains("2.5 s clip: 0.21s (210 ms)"))
        assertFalse(report.contains("Americans"))
    }

    @Test fun aFailedStartReportsEveryAttemptInFull() {
        val long = "QNN SetupBackend failed " + "x".repeat(600) + " end"
        val report = NpuWhisperRecognizer.Diagnostics("QTI SM8750", true, error = long,
            details = listOf("Load libcdsprpc.so: ok", "Attempt 1 (standard): failed after 9 ms: $long", "  log E a.cc: why")).format()
        assertTrue(report.contains("Error: $long\n"))
        assertTrue(report.contains("Load libcdsprpc.so: ok\nAttempt 1 (standard): failed after 9 ms: $long\n  log E a.cc: why"))
    }

    @Test fun attemptsNeverNameBothWaysToFindTheLibrary() {
        val attempts = NpuWhisperRecognizer.attempts("/lib/libQnnHtp.so")
        assertEquals(4, attempts.size)
        for (a in attempts) assertEquals(a.name, 1, listOf("backend_path", "backend_type").count { it in a.options })
    }

    /** Whisper's own list ends in "= 50256", an entry with no text, which Java's decoder refuses. */
    @Test fun aWordListEntryWithoutTextReads() {
        val list = File.createTempFile("words", ".tiktoken")
        try {
            list.writeText("SGVsbG8= 10\nIQ== 11\n= 50256\n")
            assertEquals("Hello!", TiktokenDecoder.load(list).decode(intArrayOf(10, 50256, 11)))
        } finally { list.delete() }
    }
}
