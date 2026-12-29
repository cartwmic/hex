package ly.anoma.hex.speech

import java.nio.ByteBuffer
import java.nio.ByteOrder
import ly.anoma.hex.validServerUrl
import org.junit.Assert.*
import org.junit.Test

class SpeechUploadTest {
    @Test fun baseOrCompleteAddress() {
        val root = "https://example.invalid"
        val full = "$root/v1/audio/transcriptions"
        for (url in listOf(root, "$root/", "$root/v1", "$root/v1/", full))
            assertEquals(full, transcriptionUrl(url))
        assertEquals("$root/api/v1/audio/transcriptions", transcriptionUrl("$root/api/v1/"))
        assertEquals("$root/custom/", transcriptionUrl("$root/custom/"))
    }

    @Test fun onlyTheRecordedSamplesGoIntoTheFile() {
        val bytes = SpeechUpload.body("boundary", "example", shortArrayOf(-1, 1234, 3000), 2)
        val text = bytes.toString(Charsets.ISO_8859_1)
        assertTrue(text.startsWith("--boundary\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nexample\r\n"))
        val start = text.indexOf("RIFF")
        val wave = ByteBuffer.wrap(bytes, start, 48).slice().order(ByteOrder.LITTLE_ENDIAN)
        assertEquals(40, wave.getInt(4))
        assertEquals(16000, wave.getInt(24))
        assertEquals(4, wave.getInt(40))
        assertEquals(-1, wave.getShort(44).toInt())
        assertEquals(1234, wave.getShort(46).toInt())
        assertEquals("\r\n--boundary--\r\n", text.substring(start + 48))
    }

    @Test fun destinationMustBeHttpsWithoutCredentialsOrQuery() {
        assertTrue(validServerUrl("https://example.invalid/v1/audio/transcriptions"))
        assertFalse(validServerUrl("http://example.invalid"))
        assertFalse(validServerUrl("https://user@example.invalid"))
        assertFalse(validServerUrl("https://example.invalid/?query"))
        assertFalse(validServerUrl(""))
    }
}
