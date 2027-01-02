package ly.anoma.hex.speech

import android.content.Context
import android.os.Build
import android.system.Os
import ly.anoma.hex.BuildConfig
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.Base64
import java.util.Locale

/** JNI bridge to libhexnpu.so (ONNX Runtime 1.30.0 C API + Qualcomm QNN EP 2.7.0 + QNN Runtime 2.51.0).
 * Loaded lazily only when Whisper Turbo (AI chip) is opened. */
internal object NpuWhisperNative {
    @Volatile private var loaded = false

    fun ensureLoaded(): Boolean {
        if (loaded) return true
        return synchronized(this) {
            if (loaded) return true
            runCatching {
                System.loadLibrary("hexnpu")
                loaded = true
                true
            }.getOrDefault(false)
        }
    }

    @JvmStatic external fun open(
        qnnEpPath: String,
        encoderOnnxPath: String,
        decoderOnnxPath: String,
        optionNames: Array<String>,
        optionValues: Array<String>,
    ): Long

    /** ONNX Runtime's and the QNN plugin's warnings and errors since the last call, where a failed chip setup says why. */
    @JvmStatic external fun takeLog(): String

    @JvmStatic external fun runtimeVersion(): String

    @JvmStatic external fun decode(handle: Long, melUint16: ShortArray, promptTokens: IntArray, numbers: Boolean): IntArray?

    /** The last [decode] in numbers: each step's time, how it ended and, when asked for, the encoder's outputs. */
    @JvmStatic external fun lastRun(): String

    @JvmStatic external fun close(handle: Long)

    @JvmStatic external fun lastError(): String

    @JvmStatic external fun qnnFound(): Boolean
}

/** Decodes Whisper multilingual.tiktoken token IDs (< 50257) into UTF-8 text. */
internal class TiktokenDecoder(private val vocab: Array<ByteArray?>) {
    fun decode(tokens: IntArray): String {
        val out = ByteArrayOutputStream()
        for (id in tokens) {
            if (id in 0 until VOCAB_BASE) {
                vocab[id]?.let { out.write(it) }
            }
        }
        return out.toString(Charsets.UTF_8.name()).trim()
    }

    companion object {
        const val VOCAB_BASE = 50257

        fun load(file: File): TiktokenDecoder {
            val table = arrayOfNulls<ByteArray>(VOCAB_BASE)
            val b64 = Base64.getDecoder()
            file.bufferedReader(Charsets.UTF_8).useLines { lines ->
                for (line in lines) {
                    val sp = line.indexOf(' ')
                    if (sp <= 0) continue
                    val id = line.substring(sp + 1).trim().toIntOrNull() ?: continue
                    if (id in 0 until VOCAB_BASE) {
                        // Java wants no "=" without letters before it, as Whisper's last entry has ("= 50256", no text).
                        table[id] = b64.decode(line.substring(0, sp).trimEnd('='))
                    }
                }
            }
            return TiktokenDecoder(table)
        }
    }
}

/** Runs Qualcomm AI Hub's precompiled Whisper-Large-V3-Turbo-Quantized (w8a16) on the Hexagon NPU
 * via ONNX Runtime 1.30.0 C API + Qualcomm QNN Execution Provider plugin 2.7.0 + QNN Runtime 2.51.0.
 * Never throws out of [open] or [decode]: any unsupported chip or driver error records a plain-English
 * fallback sentence and a privacy-safe diagnostic report, allowing the caller to fall back cleanly. */
internal class NpuWhisperRecognizer private constructor(
    private var handle: Long,
    private val tokenizer: TiktokenDecoder,
    val loadMs: Long,
    private val guard: File?,
) {
    /** Privacy-safe AI chip report: chip info, load time, clip times, error text; never recordings or spoken text. */
    internal data class Diagnostics(
        val chip: String,
        val qnnFound: Boolean,
        val loadMs: Long? = null,
        val clipTimesMs: List<Pair<String, Long>> = emptyList(),
        val error: String? = null,
        /** Versions, files, loader checks and every attempt, in the order they happened. */
        val details: List<String> = emptyList(),
    ) {
        fun format(): String {
            val lines = ArrayList<String>()
            lines += "Hex AI chip report (Whisper Large V3 Turbo w8a16)"
            lines += "Chip: $chip"
            lines += "AI chip (QNN HTP) found: ${if (qnnFound) "yes" else "no"}"
            loadMs?.let { lines += String.format(Locale.ROOT, "Model load: %.2fs (%d ms)", it / 1000.0, it) }
            if (clipTimesMs.isNotEmpty()) {
                lines += "Built-in clip times:"
                for ((label, ms) in clipTimesMs) {
                    lines += String.format(Locale.ROOT, "  %s: %.2fs (%d ms)", label, ms / 1000.0, ms)
                }
            }
            error?.let { lines += "Error: $it" }
            lines += details
            return lines.joinToString("\n")
        }
    }

    /** [clip] names a built-in clip: its numbers, and the public sample's text, then go into the report. */
    fun decode(pcm: ShortArray, count: Int, language: DictationLanguage = DictationLanguage.English, clip: String? = null): String? {
        if (count <= 0) return ""
        val h = handle
        if (h == 0L) return null
        guard?.let { runCatching { it.writeText(lastDiagnostics.format() + "\nLast step: transcribing on the chip") } }
        return try {
            val start = System.nanoTime()
            val logMel = WhisperMel128.logMel(pcm, count)
            val quantMel = WhisperMel128.quantizeUint16(logMel)
            val melMs = (System.nanoTime() - start) / 1_000_000L
            val tokens = NpuWhisperNative.decode(h, quantMel, promptFor(language), numbers = clip != null)
            val text = tokens?.let(tokenizer::decode)
            if (clip != null) lastDiagnostics = lastDiagnostics.copy(details = lastDiagnostics.details +
                "$clip: sound to picture $melMs ms, ${NpuWhisperNative.lastRun()}".lines().mapIndexed { i, l -> if (i == 0) l else "  $l" } +
                "  text: ${text ?: "none"}")
            if (tokens == null) {
                val err = runCatching { NpuWhisperNative.lastError() }.getOrDefault("decode failed")
                lastDiagnostics = lastDiagnostics.copy(error = err.ifBlank { "decode failed" },
                    details = lastDiagnostics.details + logLines())
                unavailable = true; release()
                statusFlow.value = FALLBACK_MESSAGE
                null
            } else {
                text
            }
        } catch (t: Throwable) {
            recordFailure(t)
            unavailable = true; release()
            null
        } finally {
            guard?.delete()
        }
    }

    /** False once a transcription failed: the chip is then left alone until Compare with my server tries again. */
    val usable get() = handle != 0L

    fun release() {
        val h = handle
        handle = 0L
        if (h != 0L) runCatching { NpuWhisperNative.close(h) }
    }

    companion object {
        private const val TOKEN_SOT = 50_258
        private const val TOKEN_EN = 50_259
        private const val TOKEN_TRANSCRIBE = 50_360
        private const val TOKEN_NO_TIMESTAMPS = 50_364

        private const val FALLBACK_MESSAGE =
            "AI chip isn’t available on this phone, so Hex used the normal model instead."

        private val statusFlow = MutableStateFlow<String?>(null)
        /** Plain-English one-sentence notice when AI chip fell back to the normal model; null when healthy. */
        val fallbackNotice = statusFlow.asStateFlow()

        @Volatile var lastDiagnostics: Diagnostics = Diagnostics(chip = chipSummary(), qnnFound = false)
            private set

        internal fun chipSummary(): String {
            val soc = runCatching {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    listOf(Build.SOC_MANUFACTURER, Build.SOC_MODEL)
                        .filter { it.isNotBlank() && !it.equals("unknown", ignoreCase = true) }
                        .joinToString(" ")
                } else ""
            }.getOrDefault("")
            val hw = Build.HARDWARE.orEmpty()
            return when {
                soc.isNotBlank() && hw.isNotBlank() -> "$soc (hw: $hw)"
                soc.isNotBlank() -> soc
                hw.isNotBlank() -> hw
                else -> "unknown"
            }
        }

        internal fun recordClipTimes(times: List<Pair<String, Long>>) {
            lastDiagnostics = lastDiagnostics.copy(clipTimesMs = times)
        }

        private fun recordFailure(t: Throwable, qnnFound: Boolean = lastDiagnostics.qnnFound) {
            val msg = "${t.javaClass.simpleName}: ${t.message ?: "unknown error"}"
            lastDiagnostics = lastDiagnostics.copy(qnnFound = qnnFound, error = msg)
            statusFlow.value = FALLBACK_MESSAGE
        }

        internal fun promptFor(language: DictationLanguage): IntArray =
            if (language == DictationLanguage.English) {
                intArrayOf(TOKEN_SOT, TOKEN_EN, TOKEN_TRANSCRIBE, TOKEN_NO_TIMESTAMPS)
            } else {
                intArrayOf(TOKEN_SOT)
            }

        /** One way to start the chip: its name in the report and the QNN plugin's options. */
        internal class Attempt(val name: String, val options: Map<String, String>)

        /** Tried in order until one opens, so one tap on a phone settles which of them works. */
        internal fun attempts(htp: String) = listOf(
            Attempt("standard", mapOf("backend_path" to htp, "htp_performance_mode" to "burst")),
            Attempt("no performance mode", mapOf("backend_path" to htp)),
            Attempt("Snapdragon 8 Elite named", mapOf("backend_path" to htp, "soc_model" to "69", "htp_arch" to "79")),
            Attempt("library found by name", mapOf("backend_type" to "htp")),
        )

        private fun logLines() = runCatching { NpuWhisperNative.takeLog() }.getOrDefault("")
            .lines().filter { it.isNotBlank() }.distinct().map { "  log $it" }

        /** Set when the chip couldn't start: dictation then goes straight to the normal model instead of waiting
         * for the same failure each time. Compare with my server tries again ([retry]). */
        @Volatile private var unavailable = false
        fun retry(app: Context) { unavailable = false; runCatching { guardFile(app).delete() } }

        /** There while the chip is at work, holding the report so far. Found at the start, the process died in the
         * chip's own code: Hex then leaves the chip alone, so the keyboard keeps working. */
        private fun guardFile(app: Context) = File(app.noBackupFilesDir, "ai-chip-at-work.txt")

        /** "ok" when Android lets this app load the library, else the loader's own words. */
        private fun loads(load: () -> Unit) = try { load(); "ok" } catch (t: Throwable) { t.message ?: t.javaClass.simpleName }

        private fun fail(diagnostics: Diagnostics): NpuWhisperRecognizer? {
            lastDiagnostics = diagnostics
            unavailable = true
            statusFlow.value = FALLBACK_MESSAGE
            return null
        }

        fun open(app: Context, bundle: NpuWhisperStore.Bundle): NpuWhisperRecognizer? {
            if (unavailable) return null
            val chip = chipSummary()
            val guard = guardFile(app)
            val details = ArrayList<String>()
            var qnnFound = false
            // The file stays, so the next start leaves the chip alone too, until Compare with my server tries again.
            if (guard.isFile) return fail(Diagnostics(chip, false,
                error = "Hex stopped while the AI chip was at work. Report from then:",
                details = runCatching { guard.readLines() }.getOrDefault(emptyList())))
            return try {
                details += "Hex ${BuildConfig.VERSION_NAME}, ${Build.MODEL}, Android ${Build.VERSION.SDK_INT} (${Build.DISPLAY})"
                val nativeDir = app.applicationInfo.nativeLibraryDir
                val qnnEpLib = File(nativeDir, "libonnxruntime_providers_qnn.so")
                val qnnHtpLib = File(nativeDir, "libQnnHtp.so")
                for (name in listOf("libonnxruntime_providers_qnn.so", "libQnnHtp.so", "libQnnHtpV79Stub.so", "libQnnHtpV79Skel.so", "libQnnSystem.so"))
                    details += "File $name: " + File(nativeDir, name).let { if (it.isFile) "${it.length()} bytes" else "missing" }
                for (folder in listOfNotNull(bundle.encoderOnnx.parentFile, bundle.decoderOnnx.parentFile).distinct())
                    folder.listFiles()?.sorted()?.filter { it.isFile }?.forEach { details += "File ${it.name}: ${it.length()} bytes" }
                if (!qnnEpLib.isFile || !qnnHtpLib.isFile)
                    return fail(Diagnostics(chip, false, error = "QNN native libraries missing in nativeLibraryDir.", details = details))

                // Required so Hexagon FastRPC can load libQnnHtpV79Skel.so from nativeLibraryDir.
                runCatching {
                    Os.setenv(
                        "ADSP_LIBRARY_PATH",
                        "$nativeDir;/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp",
                        true,
                    )
                }

                if (!NpuWhisperNative.ensureLoaded())
                    return fail(Diagnostics(chip, false, error = "Couldn’t load libhexnpu.so.", details = details))
                details += "ONNX Runtime ${NpuWhisperNative.runtimeVersion()}, QNN plugin 2.7.0, QNN 2.51.0"

                fun working(step: String) = guard.writeText(
                    Diagnostics(chip, qnnFound, details = details).format() + "\nLast step: $step")
                working("loading the chip’s libraries")
                details += "Load libcdsprpc.so: ${loads { System.loadLibrary("cdsprpc") }}"
                for (name in listOf("libQnnSystem.so", "libQnnHtp.so", "libQnnHtpV79Stub.so"))
                    details += "Load $name: ${loads { System.load(File(nativeDir, name).path) }}"

                // Before the chip: a word list that can't be read must not look like the chip's fault.
                working("reading the word list")
                val tokenizer = TiktokenDecoder.load(bundle.tiktoken)
                val errors = LinkedHashSet<String>()
                for ((index, attempt) in attempts(qnnHtpLib.absolutePath).withIndex()) {
                    val label = "Attempt ${index + 1} (${attempt.name})"
                    working(label)
                    NpuWhisperNative.takeLog()
                    val start = System.nanoTime()
                    val handle = NpuWhisperNative.open(
                        qnnEpLib.absolutePath,
                        bundle.encoderOnnx.absolutePath,
                        bundle.decoderOnnx.absolutePath,
                        attempt.options.keys.toTypedArray(),
                        attempt.options.values.toTypedArray(),
                    )
                    val elapsedMs = (System.nanoTime() - start) / 1_000_000L
                    qnnFound = NpuWhisperNative.qnnFound()
                    if (handle == 0L) {
                        val error = NpuWhisperNative.lastError().ifBlank { "open failed" }
                        errors += error
                        details += "$label: failed after $elapsedMs ms: $error"
                        details += logLines()
                        continue
                    }
                    details += "$label: opened in $elapsedMs ms"
                    details += logLines()
                    lastDiagnostics = Diagnostics(chip = chip, qnnFound = true, loadMs = elapsedMs, details = details)
                    statusFlow.value = null
                    return NpuWhisperRecognizer(handle, tokenizer, elapsedMs, guard)
                }
                fail(Diagnostics(chip, qnnFound, error = errors.joinToString(" | "), details = details))
            } catch (t: Throwable) {
                fail(Diagnostics(chip, qnnFound, error = "${t.javaClass.simpleName}: ${t.message ?: "load failed"}", details = details))
            } finally {
                guard.delete()
            }
        }
    }
}
