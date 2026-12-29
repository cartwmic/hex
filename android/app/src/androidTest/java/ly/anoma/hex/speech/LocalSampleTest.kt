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
        try {
            preferences.localModel = store
            assertSame(store, SpeechPreferences(context).localModel)
            prepare()
            val task = java.util.concurrent.FutureTask { LocalSample.run(context, store) }
            Thread(task).start()
            while (LocalSample.running.value == null && !task.isDone) Thread.yield()
            Thread.sleep(1500)
            assertFalse(task.isDone)
            val start = android.os.SystemClock.elapsedRealtime()
            preferences.localModel = ModelStore.small
            prepare()
            val busy = android.os.SystemClock.elapsedRealtime() - start
            assertNull(task.get())
            assertEquals("Timing cancelled.", LocalSample.results.value[store])
            assertNull(LocalSample.running.value)
            android.util.Log.i("ModelProbe", "model=$name idleMs=$idle busyMs=$busy")
            if (store == ModelStore.small) {
                val result = checkNotNull(LocalSample.run(context, store))
                assertTrue(result.downloaded && result.wallMs > 0 && result.text.isNotBlank())
                assertTrue(LocalSample.results.value[store]!!.contains("seconds"))
            } else {
                preferences.localModel = store
                prepare()
                val pcm = context.assets.open("speed-test.wav").use {
                    checkNotNull(ly.anoma.hex.diagnostics.wavSamples(it.readBytes())).copyOf(48000)
                }
                if (store == ModelStore.large) {
                    val brief = checkNotNull(SpeechModel.measure(context, pcm, SpeechModel.threads,
                        SpeechModel.threads, SpeechModel.poolMask, 41L, store))
                    assertTrue(brief.text.isNotBlank())
                    assertEquals(384L, brief.timings[5])
                    android.util.Log.i("ModelProbe", "Large v3 3s window=384 elapsedMs=${brief.wallMs}")
                }
                val dictation = java.util.concurrent.FutureTask { speech.decode(pcm, pcm.size, options, 42L) }
                Thread(dictation).start()
                Thread.sleep(1500)
                assertFalse(dictation.isDone)
                val switch = android.os.SystemClock.elapsedRealtime()
                preferences.localModel = ModelStore.small
                assertFalse(dictation.get().text.isNullOrBlank())
                val elapsed = android.os.SystemClock.elapsedRealtime() - switch
                android.util.Log.i("ModelProbe", "model=$name switchedAndTranscribedMs=$elapsed")
            }
        } finally {
            preferences.localModel = before
        }
    }
}
