package ly.anoma.hex.speech

import java.io.File
import ly.anoma.hex.diagnostics.wavSamples
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

/** Everything around the AI chip, off the phone: the app's own open, sound picture, native decoder loop and word list,
 * with the chip's network on the processor behind the same inputs, outputs and rounding (android/benchmark/ai-chip).
 * Runs where CHIP_TEST_DIR has that model; the other tests here need nothing. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], application = android.app.Application::class)
class ChipPathTest {
    private val dir = System.getenv("CHIP_TEST_DIR")?.let(::File)

    @Test fun theRealWordListReads() {
        val list = dir?.resolve("multilingual.tiktoken"); assumeTrue(list?.isFile == true)
        val decoder = TiktokenDecoder.load(list!!)
        assertEquals("And so my fellow Americans", decoder.decode(intArrayOf(50258, 50259, 50360, 50364, 400, 370, 452, 7177, 6280, 50257)))
        assertEquals("", decoder.decode(intArrayOf(50256)))
    }

    @Test fun clipsComeOutAsText() {
        assumeTrue(dir?.resolve("encoder_onnx/encoder.onnx")?.isFile == true)
        val app = RuntimeEnvironment.getApplication()
        app.applicationInfo.nativeLibraryDir = dir!!.resolve("lib").path
        val bundle = NpuWhisperStore.Bundle(dir.resolve("encoder_onnx/encoder.onnx"), dir.resolve("encoder_onnx/encoder.bin"),
            dir.resolve("decoder_onnx/decoder.onnx"), dir.resolve("decoder_onnx/decoder.bin"), dir.resolve("multilingual.tiktoken"))
        val chip = NpuWhisperRecognizer.open(app, bundle)
        println(NpuWhisperRecognizer.lastDiagnostics.format())
        assertNotNull(NpuWhisperRecognizer.lastDiagnostics.error, chip)
        val pcm = wavSamples(File("src/diagnostics/assets/speech-test.wav".replace("speech-test", "speed-test")).readBytes())!!
        // A clip cut in the middle of a sentence makes Whisper guess a word, so the 5 s clip is judged only by what
        // OpenAI's untouched model writes for it; the others must also match what was said.
        val original = dir.resolve("original.txt").readLines().associate { it.substringBefore('\t').toInt() to it.substringAfter('\t') }
        val wrong = mutableListOf<String>()
        for (clip in SpeechCompare.CLIPS) {
            val part = pcm.copyOf(minOf(clip.samples, pcm.size))
            val expected = listOfNotNull(original.getValue(clip.samples), clip.reference.takeIf { clip.samples != 80_000 })
            // The second language has no name here: it finds the language itself.
            for (language in listOf(DictationLanguage.English, DictationLanguage.entries.first { it != DictationLanguage.English })) {
                val text = chip!!.decode(part, part.size, language, clip.title)
                println("${clip.title}, $language: $text")
                for (want in expected) if (text == null || SpeechCompare.wordErrors(want, text) != 0) wrong += "${clip.title}, $language: '$text', wanted '$want'"
            }
        }
        assertEquals("silence is not a crash", true, chip!!.decode(ShortArray(16_000), 16_000) != null)
        val report = NpuWhisperRecognizer.lastDiagnostics.format()
        println(report)
        for (said in listOf("encoder ", "ended with the end token", "k_cache_cross_0: ", "text: And so, my fellow Americans".substring(0, 12)))
            assertTrue(said, said in report)
        assertFalse(File(app.noBackupFilesDir, "ai-chip-at-work.txt").exists())
        chip.release()
        assertEquals(emptyList<String>(), wrong)
    }
}
