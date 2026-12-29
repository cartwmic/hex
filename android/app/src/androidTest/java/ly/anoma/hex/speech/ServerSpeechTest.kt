package ly.anoma.hex.speech

import androidx.test.platform.app.InstrumentationRegistry
import java.util.UUID
import javax.net.ssl.HttpsURLConnection
import ly.anoma.hex.ServerSettingsStore
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okhttp3.tls.HandshakeCertificates
import okhttp3.tls.HeldCertificate
import org.junit.Assert.*
import org.junit.Test

class ServerSpeechTest {
    @Test fun localServerReceivesOnlyAnEnabledRecording() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val store = ServerSettingsStore
        check(store.read(context).destination.url.isEmpty())
        val speech = ServerSpeech(context)
        val original = HttpsURLConnection.getDefaultSSLSocketFactory()
        val cert = HeldCertificate.Builder().addSubjectAlternativeName("localhost").build()
        val serverTls = HandshakeCertificates.Builder().heldCertificate(cert).build()
        val clientTls = HandshakeCertificates.Builder().addTrustedCertificate(cert.certificate).build()
        MockWebServer().use { server ->
            server.useHttps(serverTls.sslSocketFactory(), false)
            server.start(java.net.InetAddress.getByName("127.0.0.1"), 0)
            val url = "https://localhost:${server.port}/v1/"
            val key = UUID.randomUUID().toString()
            try {
                HttpsURLConnection.setDefaultSSLSocketFactory(clientTls.sslSocketFactory())
                assertNull(store.active(context))
                store.enable(context, url, "example", key)
                val destination = checkNotNull(store.active(context))
                assertFalse(store.read(context).encrypted.orEmpty().contains(key))
                val pcm = shortArrayOf(10, -20, 30)
                fun send(cancel: Boolean) = speech.decode(destination, pcm, pcm.size, 1L) { cancel }.text
                assertNull(send(true))
                assertEquals(0, server.requestCount)
                server.enqueue(MockResponse().setBody("""{"text":"test result"}"""))
                assertEquals("test result", send(false))
                val request = server.takeRequest()
                assertEquals("POST", request.method)
                assertEquals("/v1/audio/transcriptions", request.path)
                assertTrue(request.getHeader("Authorization") == "Bearer $key")
                val body = request.body.readUtf8()
                assertTrue("RIFF" in body && "example" in body && "prompt" !in body)
                server.enqueue(MockResponse().setResponseCode(307).setHeader("Location", "$url/other"))
                assertNull(send(false))
                assertEquals(2, server.requestCount)
                server.enqueue(MockResponse().setResponseCode(404))
                assertTrue(speech.test(destination).contains("404"))
                server.enqueue(MockResponse().setBody("{}"))
                assertTrue(speech.test(destination).contains("text"))
                server.enqueue(MockResponse().setBody("""{"text":"sample"}"""))
                assertEquals("Test succeeded. The server transcribed the sample.", speech.test(destination))
                store.disable(context)
                assertNull(store.active(context))
                assertTrue(runCatching { send(false) }.isFailure)
                store.enable(context, url, "example", "")
                assertTrue(store.key(context, checkNotNull(store.active(context))) == key)
                assertTrue(runCatching { send(false) }.isFailure)
                assertEquals(5, server.requestCount)
            } finally {
                HttpsURLConnection.setDefaultSSLSocketFactory(original)
                store.erase(context)
            }
            assertNull(store.active(context))
            assertFalse(store.read(context).hasKey)
        }
    }
}
