package ly.anoma.hex.speech

import android.content.Context
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.URL
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.zip.ZipInputStream
import javax.net.ssl.HttpsURLConnection

/** Optional on-device Whisper Large V3 Turbo (w8a16 quantized, precompiled QNN ONNX for Snapdragon 8 Elite / Hexagon V79).
 * Downloaded on Wi-Fi first only when the person asks; never downloaded by the keyboard.
 * Zip is unpacked atomically and removed after verifying the unpacked files by SHA-256. */
internal object NpuWhisperStore {
    private const val DIR = "whisper-large-v3-turbo-qnn"

    internal const val MODEL_ZIP_NAME =
        "whisper_large_v3_turbo_quantized-precompiled_qnn_onnx-w8a16-qualcomm_snapdragon_8_elite_for_galaxy.zip"
    internal const val MODEL_ZIP_URL =
        "https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/whisper_large_v3_turbo_quantized/releases/v0.70.0/$MODEL_ZIP_NAME"
    internal const val MODEL_ZIP_SIZE = 825_757_593L
    internal const val MODEL_ZIP_SHA256 = "8fa31d1508c6766b309770926145ac5542e334b22ebd0b1d1f265af36f9999ed"

    internal const val TIKTOKEN_NAME = "multilingual.tiktoken"
    internal const val TIKTOKEN_URL =
        "https://raw.githubusercontent.com/openai/whisper/839639a223b92ad61851baae9ad8a695ccb41ce5/whisper/assets/multilingual.tiktoken"
    internal const val TIKTOKEN_SIZE = 816_730L
    internal const val TIKTOKEN_SHA256 = "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126"

    internal data class UnpackedFile(val relativePath: String, val size: Long, val sha256: String)

    internal val unpackedFiles = listOf(
        UnpackedFile("encoder_onnx/encoder.onnx", 4_644L, "d3415a0e57c24cbd39bbf5cc0ced24f8cf85e65f5dab6bcfa74528de94543ff2"),
        UnpackedFile("encoder_onnx/encoder.bin", 685_924_352L, "8f60dc6f022b1b04c4773ff55e57bb1cc9b315d6c8436cb66880ec8dab167d1f"),
        UnpackedFile("decoder_onnx/decoder.onnx", 13_849L, "7dc02c661e747412c40d42d5e1ef527396df6551ceffd42a5543089159db9859"),
        UnpackedFile("decoder_onnx/decoder.bin", 295_772_160L, "15a66eee78af991903e19703add6e5e4c65cf1b9d9c4f2baee48bb59a8736e53"),
        UnpackedFile(TIKTOKEN_NAME, TIKTOKEN_SIZE, TIKTOKEN_SHA256),
    )

    internal val downloadBytes: Long = MODEL_ZIP_SIZE + TIKTOKEN_SIZE
    internal val unpackedBytes: Long = unpackedFiles.sumOf { it.size }
    /** Download size shown to the person before they tap Download (827 MB). */
    val megabytes: Int = ((downloadBytes + 500_000) / 1_000_000).toInt()
    /** Disk space kept after unpacking and removing the zip (~983 MB). */
    val unpackedMegabytes: Int = ((unpackedBytes + 500_000) / 1_000_000).toInt()

    internal data class Bundle(
        val encoderOnnx: File,
        val encoderBin: File,
        val decoderOnnx: File,
        val decoderBin: File,
        val tiktoken: File,
    )

    private val progress = MutableStateFlow<ModelStore.State>(ModelStore.State.Available)
    val state = progress.asStateFlow()

    @Volatile private var generation = 0
    @Volatile private var verifiedDir: File? = null
    private var running = false
    private var waiting = false

    internal fun dirIn(root: File) = File(root, DIR)

    fun installed(context: Context): Bundle? = installedIn(context.noBackupFilesDir)

    internal fun installedIn(root: File): Bundle? {
        val d = dirIn(root)
        val files = unpackedFiles.map { spec ->
            File(d, spec.relativePath).takeIf { it.isFile && it.length() == spec.size } ?: return null
        }
        return Bundle(files[0], files[1], files[2], files[3], files[4])
    }

    fun verified(context: Context): Bundle? = verifiedIn(context.noBackupFilesDir)

    internal fun verifiedIn(root: File): Bundle? {
        val bundle = installedIn(root) ?: return null
        val d = dirIn(root)
        if (verifiedDir == d) return bundle
        val files = listOf(bundle.encoderOnnx, bundle.encoderBin, bundle.decoderOnnx, bundle.decoderBin, bundle.tiktoken)
        val ok = unpackedFiles.zip(files).all { (spec, file) -> sha256(file) == spec.sha256 }
        if (ok) {
            verifiedDir = d
            return bundle
        }
        deleteIn(root)
        return null
    }

    private fun sha256(file: File): String? = runCatching {
        val digest = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(65536)
        file.inputStream().use { input ->
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                if (n > 0) digest.update(buf, 0, n)
            }
        }
        digest.digest().joinToString("") { "%02x".format(it) }
    }.getOrNull()

    @Synchronized fun refresh(context: Context) {
        if (running || waiting) return
        progress.value = if (installed(context) != null) ModelStore.State.Ready else ModelStore.State.Available
    }

    @Synchronized fun delete(context: Context) {
        deleteIn(context.noBackupFilesDir)
        context.applicationContext.getSharedPreferences("models", Context.MODE_PRIVATE)
            .edit().remove("$DIR.mobileData").apply()
    }

    @Synchronized internal fun deleteIn(root: File) {
        generation++
        running = false
        waiting = false
        verifiedDir = null
        dirIn(root).deleteRecursively()
        progress.value = ModelStore.State.Available
    }

    fun useMobileData(context: Context) {
        val app = context.applicationContext
        app.getSharedPreferences("models", Context.MODE_PRIVATE)
            .edit().putBoolean("$DIR.mobileData", true).apply()
        download(app)
    }

    fun download(context: Context) {
        val app = context.applicationContext
        val mine = synchronized(this) {
            if (running) return
            if (installed(app) != null) { progress.value = ModelStore.State.Ready; return }
            val mobileChosen = app.getSharedPreferences("models", Context.MODE_PRIVATE)
                .getBoolean("$DIR.mobileData", false)
            if (waitsForWifi(mobileChosen, unmeteredNetwork(app))) {
                waiting = true
                progress.value = ModelStore.State.WaitingForWifi
                return
            }
            running = true
            waiting = false
            progress.value = ModelStore.State.Loading(0)
            generation
        }
        Thread({
            runDownload(app, mine)
        }, "Hex npu whisper download").apply { isDaemon = true }.start()
    }

    private fun runDownload(app: Context, mine: Int) {
        val root = app.noBackupFilesDir
        val targetDir = dirIn(root)
        try {
            targetDir.mkdirs()
            // Need space for the zip plus unpacked binaries before the zip is removed.
            if (targetDir.usableSpace < downloadBytes + unpackedBytes + 64_000_000L) {
                fail(mine, ModelStore.Problem.Space)
                return
            }
            // 1. Download tokenizer (816 KB).
            val tiktokenFile = File(targetDir, TIKTOKEN_NAME)
            if (!tiktokenFile.isFile || tiktokenFile.length() != TIKTOKEN_SIZE || sha256(tiktokenFile) != TIKTOKEN_SHA256) {
                val part = File(targetDir, "$TIKTOKEN_NAME.part")
                downloadFile(TIKTOKEN_URL, TIKTOKEN_SIZE, TIKTOKEN_SHA256, part, tiktokenFile, mine, 0L)
            }
            if (generation != mine) return

            // 2. Download precompiled QNN zip (826 MB) unless unpacked files are already verified.
            if (installedIn(root) == null) {
                val zipFile = File(targetDir, "$MODEL_ZIP_NAME.zip")
                val zipPart = File(targetDir, "$MODEL_ZIP_NAME.part")
                if (!zipFile.isFile || zipFile.length() != MODEL_ZIP_SIZE || sha256(zipFile) != MODEL_ZIP_SHA256) {
                    downloadFile(MODEL_ZIP_URL, MODEL_ZIP_SIZE, MODEL_ZIP_SHA256, zipPart, zipFile, mine, TIKTOKEN_SIZE)
                }
                if (generation != mine) return
                updatePercent(mine, downloadBytes)
                unpackZip(zipFile, targetDir, mine)
                zipFile.delete()
            }
            if (generation != mine) return
            if (verifiedIn(root) == null) throw IOException("Unpacked model checksum mismatch")
            synchronized(this) {
                if (generation == mine) {
                    running = false
                    verifiedDir = targetDir
                    progress.value = ModelStore.State.Ready
                }
            }
        } catch (_: ModelStore.Deleted) {
            // Cancelled by delete().
        } catch (e: IOException) {
            val problem = if (e.message?.contains("ENOSPC", ignoreCase = true) == true) ModelStore.Problem.Space
                else ModelStore.Problem.Connection
            fail(mine, problem)
        } catch (_: Exception) {
            fail(mine, ModelStore.Problem.Server)
        }
    }

    private fun downloadFile(
        url: String,
        expectedSize: Long,
        expectedSha256: String,
        partFile: File,
        destFile: File,
        mine: Int,
        completedBefore: Long,
    ) {
        var existing = if (partFile.isFile && partFile.length() < expectedSize) partFile.length() else 0L
        if (existing == 0L) partFile.delete()
        val conn = URL(url).openConnection() as HttpsURLConnection
        conn.connectTimeout = 20_000
        conn.readTimeout = 60_000
        if (existing > 0L) conn.setRequestProperty("Range", "bytes=$existing-")
        try {
            val code = conn.responseCode
            val resume = code == 206 && existing > 0L
            if (code != 200 && !resume) throw IOException("HTTP $code")
            if (!resume) { existing = 0L; partFile.delete() }
            var written = existing
            val buf = ByteArray(65536)
            conn.inputStream.use { input ->
                FileOutputStream(partFile, resume).use { out ->
                    while (true) {
                        if (generation != mine) throw ModelStore.Deleted()
                        val n = input.read(buf)
                        if (n < 0) break
                        if (n > 0) {
                            out.write(buf, 0, n)
                            written += n
                            updatePercent(mine, completedBefore + written)
                        }
                    }
                }
            }
        } finally {
            conn.disconnect()
        }
        if (generation != mine) throw ModelStore.Deleted()
        if (partFile.length() != expectedSize || sha256(partFile) != expectedSha256) {
            partFile.delete()
            throw IOException("Checksum mismatch for ${destFile.name}")
        }
        Files.move(partFile.toPath(), destFile.toPath(), StandardCopyOption.REPLACE_EXISTING)
    }

    private fun unpackZip(zipFile: File, targetDir: File, mine: Int) {
        val wanted = unpackedFiles.map { it.relativePath }.toSet()
        val buf = ByteArray(65536)
        ZipInputStream(zipFile.inputStream().buffered()).use { zis ->
            while (true) {
                if (generation != mine) throw ModelStore.Deleted()
                val entry = zis.nextEntry ?: break
                if (entry.isDirectory) { zis.closeEntry(); continue }
                val rel = entry.name.substringAfter('/', entry.name)
                if (rel in wanted && !rel.contains("..")) {
                    val out = File(targetDir, rel)
                    out.parentFile?.mkdirs()
                    val part = File(out.parentFile, "${out.name}.part")
                    FileOutputStream(part).use { fos ->
                        while (true) {
                            if (generation != mine) throw ModelStore.Deleted()
                            val n = zis.read(buf)
                            if (n < 0) break
                            if (n > 0) fos.write(buf, 0, n)
                        }
                    }
                    Files.move(part.toPath(), out.toPath(), StandardCopyOption.REPLACE_EXISTING)
                }
                zis.closeEntry()
            }
        }
    }

    private fun updatePercent(mine: Int, bytes: Long) {
        val pct = ((bytes * 100L) / downloadBytes).toInt().coerceIn(0, 99)
        synchronized(this) {
            if (generation == mine && running) progress.value = ModelStore.State.Loading(pct)
        }
    }

    private fun fail(mine: Int, problem: ModelStore.Problem) {
        synchronized(this) {
            if (generation == mine) {
                running = false
                progress.value = ModelStore.State.Retry(problem)
            }
        }
    }
}
