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
import javax.net.ssl.HttpsURLConnection

/** Optional on-device Parakeet TDT 0.6B v3 (int8 ONNX, NVIDIA CC BY 4.0, via sherpa-onnx Apache 2.0).
 * Four pinned files downloaded on Wi-Fi first only when the person asks; never downloaded by the keyboard. */
internal object ParakeetV3Store {
    private const val DIR = "parakeet-tdt-0.6b-v3-int8"
    private const val BASE =
        "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/1b9656b62082e659d631466eedad15e7fa75b2e0"

    internal data class Part(val name: String, val size: Long, val sha256: String)

    internal val parts = listOf(
        Part("encoder.int8.onnx", 653_312_901L, "75746d7d8c3c386eb12e4a853f97bc821c577f2635aba078777ed3466c5dfd2f"),
        Part("decoder.int8.onnx", 11_845_274L, "0222a86147299d4dee90edf95b6d13827edb42ad8b7c9cf0b2582f030937c0b5"),
        Part("joiner.int8.onnx", 6_355_277L, "cbd02f3696e9944970111fb439d9c3fd365a80374565f13f2b9c7007d253fc98"),
        Part("tokens.txt", 93_939L, "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d"),
    )

    internal val totalBytes: Long = parts.sumOf { it.size }
    val megabytes: Int = ((totalBytes + 500_000) / 1_000_000).toInt()

    internal data class Bundle(val encoder: File, val decoder: File, val joiner: File, val tokens: File)

    private val progress = MutableStateFlow<ModelStore.State>(ModelStore.State.Available)
    val state = progress.asStateFlow()

    @Volatile private var generation = 0
    @Volatile private var verifiedDir: File? = null
    private var running = false
    private var waiting = false

    internal fun dirIn(root: File) = File(root, DIR)
    private fun dir(context: Context) = dirIn(context.noBackupFilesDir)

    fun installed(context: Context): Bundle? = installedIn(context.noBackupFilesDir)

    internal fun installedIn(root: File): Bundle? {
        val d = dirIn(root)
        val files = parts.map { part ->
            File(d, part.name).takeIf { it.isFile && it.length() == part.size } ?: return null
        }
        return Bundle(files[0], files[1], files[2], files[3])
    }

    fun verified(context: Context): Bundle? = verifiedIn(context.noBackupFilesDir)

    internal fun verifiedIn(root: File): Bundle? {
        val bundle = installedIn(root) ?: return null
        val d = dirIn(root)
        if (verifiedDir == d) return bundle
        val files = listOf(bundle.encoder, bundle.decoder, bundle.joiner, bundle.tokens)
        val ok = parts.zip(files).all { (part, file) -> sha256(file) == part.sha256 }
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
        }, "Hex parakeet v3 download").apply { isDaemon = true }.start()
    }

    private fun runDownload(app: Context, mine: Int) {
        val root = app.noBackupFilesDir
        val targetDir = dirIn(root)
        try {
            targetDir.mkdirs()
            if (targetDir.usableSpace < totalBytes + 32_000_000L) {
                fail(mine, ModelStore.Problem.Space)
                return
            }
            var completedBefore = 0L
            for (part in parts) {
                if (generation != mine) return
                val dest = File(targetDir, part.name)
                if (dest.isFile && dest.length() == part.size && sha256(dest) == part.sha256) {
                    completedBefore += part.size
                    updatePercent(mine, completedBefore)
                    continue
                }
                val partFile = File(targetDir, "${part.name}.part")
                downloadPart(part, partFile, dest, mine, completedBefore)
                if (generation != mine) return
                completedBefore += part.size
                updatePercent(mine, completedBefore)
            }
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

    private fun downloadPart(part: Part, partFile: File, dest: File, mine: Int, completedBefore: Long) {
        var existing = if (partFile.isFile && partFile.length() < part.size) partFile.length() else 0L
        if (existing == 0L) partFile.delete()
        val conn = URL("$BASE/${part.name}").openConnection() as HttpsURLConnection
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
        if (partFile.length() != part.size || sha256(partFile) != part.sha256) {
            partFile.delete()
            throw IOException("Checksum mismatch for ${part.name}")
        }
        Files.move(partFile.toPath(), dest.toPath(), StandardCopyOption.REPLACE_EXISTING)
    }

    private fun updatePercent(mine: Int, bytes: Long) {
        val pct = ((bytes * 100L) / totalBytes).toInt().coerceIn(0, 99)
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
