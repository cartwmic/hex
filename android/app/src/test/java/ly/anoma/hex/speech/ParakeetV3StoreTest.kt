package ly.anoma.hex.speech

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test
import java.nio.file.Files

class ParakeetV3StoreTest {
    @Test fun pinnedBundleMetadataMatchesExpectedSize() {
        assertEquals(4, ParakeetV3Store.parts.size)
        assertEquals(671_607_391L, ParakeetV3Store.totalBytes)
        assertEquals(672, ParakeetV3Store.megabytes)
    }

    @Test fun emptyDirectoryIsNotInstalled() {
        val root = Files.createTempDirectory("parakeet-v3-test").toFile()
        try {
            assertNull(ParakeetV3Store.installedIn(root))
            assertNull(ParakeetV3Store.verifiedIn(root))
            val dir = ParakeetV3Store.dirIn(root)
            dir.mkdirs()
            dir.resolve("tokens.txt").writeText("wrong")
            assertNull(ParakeetV3Store.installedIn(root))
            ParakeetV3Store.deleteIn(root)
            assertNotNull(root)
            assertEquals(false, dir.exists())
        } finally {
            root.deleteRecursively()
        }
    }
}
