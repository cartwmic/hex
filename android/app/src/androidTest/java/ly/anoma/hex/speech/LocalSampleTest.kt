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
        val speech = LocalSpeech(context)
        val options = preferences.options(null)
        fun prepare(): Long {
            val start = android.os.SystemClock.elapsedRealtime()
            speech.prepare(options)
            return android.os.SystemClock.elapsedRealtime() - start
        }
        val idle = prepare()
        val task = java.util.concurrent.FutureTask { LocalSample.run(context, store) }
        Thread(task).start()
        while (LocalSample.running.value == null && !task.isDone) Thread.yield()
        Thread.sleep(1500)
        preferences.localModel = ModelStore.small
        val busy = prepare()
        val finished = task.isDone
        val result = checkNotNull(task.get())
        android.util.Log.i("ModelProbe", "model=$name idleMs=$idle busyMs=$busy timingMs=${result.wallMs} finished=$finished")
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
