package ly.anoma.hex

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** Version 22 went out without Hex's own licence and without ONNX Runtime's: both must be in the app, not only named. */
class LicencesTest {
    private val folder = File("src/main/assets/licenses")

    @Test fun everyLicenceTheCreditsNameIsInTheApp() {
        val named = Regex("""[\w.+-]+\.(?:txt|md)\b""").findAll(folder.resolve("credits.txt").readText()).map { it.value }.toSet()
        assertEquals(emptyList<String>(), (named - "emoji-test.txt").filterNot { folder.resolve(it).isFile })
        assertTrue(named.containsAll(listOf("hex.txt", "onnxruntime.txt", "qualcomm-ai-stack-license.txt", "qnn-runtime-notice.txt")))
    }

    @Test fun hexsOwnLicenceIsTheRepositorys() = assertEquals(File("../../LICENSE").readText(), folder.resolve("hex.txt").readText())
}
