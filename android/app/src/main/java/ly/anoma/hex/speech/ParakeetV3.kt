package ly.anoma.hex.speech

import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig

/** Wraps sherpa-onnx's OfflineRecognizer for NVIDIA Parakeet TDT 0.6B v3 (int8).
 * Only touched when the person selects Parakeet v3 or runs Compare with my server, so libsherpa-onnx-jni.so
 * stays unloaded otherwise. */
internal class ParakeetV3Recognizer private constructor(private val recognizer: OfflineRecognizer) {
    fun decode(pcm: ShortArray, count: Int): String? {
        if (count <= 0) return ""
        val samples = FloatArray(count) { pcm[it] / 32768f }
        val stream = recognizer.createStream()
        return try {
            stream.acceptWaveform(samples, 16_000)
            recognizer.decode(stream)
            recognizer.getResult(stream).text.trim()
        } finally {
            stream.release()
        }
    }

    fun release() {
        runCatching { recognizer.release() }
    }

    companion object {
        fun open(bundle: ParakeetV3Store.Bundle, threads: Int): ParakeetV3Recognizer? = runCatching {
            val config = OfflineRecognizerConfig(
                featConfig = FeatureConfig(sampleRate = 16_000, featureDim = 80),
                modelConfig = OfflineModelConfig(
                    transducer = OfflineTransducerModelConfig(
                        encoder = bundle.encoder.absolutePath,
                        decoder = bundle.decoder.absolutePath,
                        joiner = bundle.joiner.absolutePath,
                    ),
                    tokens = bundle.tokens.absolutePath,
                    numThreads = threads.coerceIn(1, 4),
                    debug = false,
                    provider = "cpu",
                    modelType = "nemo_transducer",
                ),
                decodingMethod = "greedy_search",
            )
            ParakeetV3Recognizer(OfflineRecognizer(null, config))
        }.getOrNull()
    }
}
