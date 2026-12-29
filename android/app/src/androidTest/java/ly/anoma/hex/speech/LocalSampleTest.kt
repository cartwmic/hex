package ly.anoma.hex.speech

import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.*
import org.junit.Test

class LocalSampleTest {
    @Test fun timeInstalledChoiceWithoutChangingDictation() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val name = InstrumentationRegistry.getArguments().getString("sampleModel")
        val preferences = SpeechPreferences(context)
        val before = preferences.localModel
        if (name == null) {
            assertTrue(context.assets.open("speed-test.wav").use { it.readBytes().size } >= 320044)
            return
        }
        val store = ModelStore.localModels.entries.single { it.value == name }.key
        val result = checkNotNull(LocalSample.run(context, store))
        assertTrue(result.downloaded && result.wallMs > 0 && result.text.isNotBlank())
        assertSame(before, preferences.localModel)
        assertNull(LocalSample.running.value)
        try {
            preferences.localModel = store
            assertSame(store, SpeechPreferences(context).localModel)
        } finally {
            preferences.localModel = before
        }
    }
}
