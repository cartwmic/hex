package ly.anoma.hex.speech

import android.content.Context
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.UUID
import javax.net.ssl.HttpsURLConnection
import ly.anoma.hex.ServerDestination
import ly.anoma.hex.ServerSettingsStore
import org.json.JSONObject

internal fun transcriptionUrl(url: String): String {
    val base = url.trimEnd('/')
    return when (val path = java.net.URI(base).rawPath) {
        "" -> "$base/v1/audio/transcriptions"
        else -> if (path.endsWith("/v1")) "$base/audio/transcriptions" else url
    }
}

internal object SpeechUpload {
    fun header(samples: Int): ByteArray = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
        put("RIFF".toByteArray())
        putInt(36 + samples * 2)
        put("WAVEfmt ".toByteArray())
        putInt(16)
        putShort(1)
        putShort(1)
        putInt(16000)
        putInt(32000)
        putShort(2)
        putShort(16)
        put("data".toByteArray())
        putInt(samples * 2)
    }.array()

    fun body(boundary: String, model: String, pcm: ShortArray, count: Int): ByteArray {
        require(count in 1..pcm.size && model.isNotBlank() && model.none(Char::isISOControl))
        val prefix = ("--$boundary\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n$model\r\n" +
            "--$boundary\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\n" +
            "Content-Type: audio/wav\r\n\r\n").toByteArray()
        val suffix = "\r\n--$boundary--\r\n".toByteArray()
        return ByteBuffer.allocate(prefix.size + 44 + count * 2 + suffix.size).order(ByteOrder.LITTLE_ENDIAN).apply {
            put(prefix)
            put(header(count))
            for (i in 0 until count) putShort(pcm[i])
            put(suffix)
        }.array()
    }
}

internal class ServerSpeech(private val context: Context) {
    @Volatile private var sending: Pair<Long, HttpsURLConnection>? = null

    fun abort(job: Long) {
        sending?.takeIf { it.first == job }?.second?.disconnect()
    }

    fun test(destination: ServerDestination): String {
        val samples = context.assets.open("speed-test.wav").use { ly.anoma.hex.diagnostics.wavSamples(it.readBytes()) }
            ?: return "Couldn’t open the built-in sample."
        val heard = decode(destination, samples, minOf(samples.size, 48000), 0L) { false }
        return heard.note ?: if (heard.text.isNullOrBlank()) "The server returned no speech. Check the model."
            else "Test succeeded. The server transcribed the sample."
    }

    fun decode(destination: ServerDestination, pcm: ShortArray, count: Int, job: Long, cancelled: () -> Boolean): Heard {
        val connection = URL(transcriptionUrl(destination.url)).openConnection() as HttpsURLConnection
        sending = job to connection
        try {
            val boundary = UUID.randomUUID().toString()
            val body = SpeechUpload.body(boundary, destination.model, pcm, count)
            connection.instanceFollowRedirects = false
            connection.useCaches = false
            connection.connectTimeout = 15000
            // A slow server gets as long as the audio lasts on top.
            connection.readTimeout = 120000 + count / 16
            connection.requestMethod = "POST"
            connection.doOutput = true
            connection.setRequestProperty("Content-Type", "multipart/form-data; boundary=$boundary")
            connection.setFixedLengthStreamingMode(body.size)
            ServerSettingsStore.key(context, destination)?.let {
                connection.setRequestProperty("Authorization", "Bearer $it")
            }
            if (cancelled()) return Heard(null)
            connection.outputStream.use { it.write(body) }
            val status = connection.responseCode
            if (status !in 200..299) return Heard(null, when (status) {
                401, 403 -> "Server denied access ($status). Check the key."
                404, 405, in 300..399 -> "Check the server address ($status)."
                400, 422 -> "Server rejected the request ($status). Check the model."
                else -> "Speech server error ($status)."
            })
            val result = connection.inputStream.bufferedReader().use { JSONObject(it.readText()) }
            val text = result.opt("text") as? String ?: return Heard(null, "Server reply has no text field.")
            return Heard(text)
        } catch (_: org.json.JSONException) {
            return Heard(null, "Server reply was not valid JSON.")
        } catch (_: javax.net.ssl.SSLException) {
            return Heard(null, "Secure connection failed. Check the certificate.")
        } catch (_: java.net.SocketTimeoutException) {
            return Heard(null, "Speech server timed out.")
        } catch (_: java.io.IOException) {
            return Heard(null, "Can’t reach server. Check network and address.")
        } finally {
            sending = null
            connection.disconnect()
        }
    }
}
