package ly.anoma.hex

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.Button
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import java.net.URI
import java.security.KeyStore
import java.util.UUID
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

internal class ServerDestination(val url: String, val model: String, val revision: String = "")

internal fun validServerUrl(url: String): Boolean = runCatching {
    val uri = URI(url)
    uri.scheme.equals("https", ignoreCase = true) && !uri.host.isNullOrEmpty() &&
        uri.rawUserInfo == null && uri.rawQuery == null && uri.rawFragment == null &&
        (uri.port == -1 || uri.port in 1..65535) && !uri.rawAuthority.endsWith(':')
}.getOrDefault(false)

internal object ServerSettingsStore {
    private const val ALIAS = "keyboard-transcription"
    private const val PROVIDER = "AndroidKeyStore"
    private const val TRANSFORMATION = "AES/GCM/NoPadding"

    private fun prefs(context: Context) = context.getSharedPreferences("server", Context.MODE_PRIVATE)

    internal class Settings(val destination: ServerDestination, val encrypted: String?) {
        val enabled get() = destination.revision.isNotEmpty()
        val hasKey get() = !encrypted.isNullOrEmpty()
        fun matches(url: String, model: String) = destination.url == url && destination.model == model
    }

    fun read(context: Context): Settings {
        val values = prefs(context).all
        return Settings(ServerDestination(values["url"] as? String ?: "", values["model"] as? String ?: "",
            values["revision"] as? String ?: ""), values["key"] as? String)
    }

    fun active(context: Context): ServerDestination? {
        val saved = read(context)
        return saved.destination.takeIf { saved.enabled && it.model.isNotBlank() && validServerUrl(it.url) }
    }

    private fun current(context: Context, destination: ServerDestination): Settings {
        val saved = read(context)
        check(saved.enabled && saved.destination.revision == destination.revision &&
            saved.matches(destination.url, destination.model))
        return saved
    }

    fun key(context: Context, destination: ServerDestination): String? {
        val encrypted = checkNotNull(current(context, destination).encrypted)
        if (encrypted.isEmpty()) return null
        val key = decrypt(destination, encrypted)
        current(context, destination)
        return key
    }

    private fun keyStore() = KeyStore.getInstance(PROVIDER).apply { load(null) }

    private fun generateKey(): SecretKey {
        val generator = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, PROVIDER)
        generator.init(KeyGenParameterSpec.Builder(ALIAS, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
            .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
            .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
            .build())
        return generator.generateKey()
    }

    private fun ServerDestination.binding() = "$url\u0000$model".toByteArray()

    private fun encrypt(destination: ServerDestination, key: String): String {
        val cipher = Cipher.getInstance(TRANSFORMATION)
        cipher.init(Cipher.ENCRYPT_MODE, keyStore().getKey(ALIAS, null) as? SecretKey ?: generateKey())
        cipher.updateAAD(destination.binding())
        return Base64.encodeToString(cipher.iv + cipher.doFinal(key.toByteArray()), Base64.NO_WRAP)
    }

    private fun decrypt(destination: ServerDestination, encrypted: String): String {
        val bytes = Base64.decode(encrypted, Base64.NO_WRAP)
        val cipher = Cipher.getInstance(TRANSFORMATION)
        cipher.init(Cipher.DECRYPT_MODE, checkNotNull(keyStore().getKey(ALIAS, null)), GCMParameterSpec(128, bytes, 0, 12))
        cipher.updateAAD(destination.binding())
        return cipher.doFinal(bytes, 12, bytes.size - 12).decodeToString().also { check(it.isNotBlank()) }
    }

    @Synchronized fun enable(context: Context, url: String, model: String, key: String) {
        require(validServerUrl(url) && model.isNotBlank() && model.none { it.isISOControl() })
        require(key.all { it in '!'..'~' })
        val saved = read(context)
        val destination = ServerDestination(url, model)
        val encrypted = when {
            key.isNotEmpty() -> encrypt(destination, key)
            saved.hasKey -> {
                require(saved.matches(url, model))
                checkNotNull(saved.encrypted).also { decrypt(destination, it) }
            }
            else -> ""
        }
        val written = prefs(context).edit().putString("url", url).putString("model", model)
            .putString("key", encrypted).putString("revision", UUID.randomUUID().toString()).commit()
        if (!written) {
            disable(context)
            error("Could not save server settings")
        }
    }

    @Synchronized fun disable(context: Context) {
        check(prefs(context).edit().remove("revision").commit())
    }

    @Synchronized fun erase(context: Context) {
        check(prefs(context).edit().clear().commit())
        keyStore().deleteEntry(ALIAS)
    }
}

@Composable internal fun ServerSettings() {
    val context = LocalContext.current
    val store = ServerSettingsStore
    val scope = rememberCoroutineScope()
    var saved by remember { mutableStateOf(store.read(context)) }
    var url by remember(saved) { mutableStateOf(saved.destination.url) }
    var model by remember(saved) { mutableStateOf(saved.destination.model) }
    var key by remember(saved) { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }
    var testing by remember(saved) { mutableStateOf(false) }
    var testResult by remember(saved) { mutableStateOf<String?>(null) }
    var failed by remember { mutableStateOf(false) }
    val valid = validServerUrl(url.trim())
    val changed = saved.hasKey && !saved.matches(url.trim(), model.trim())

    fun update(action: () -> Unit) {
        busy = true
        scope.launch {
            failed = withContext(Dispatchers.IO) { runCatching(action).isFailure }
            saved = store.read(context)
            busy = false
        }
    }

    Card {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Label(stringResource(if (saved.enabled) R.string.server_on else R.string.server_local),
                weight = FontWeight.Medium, lines = Int.MAX_VALUE)
            Label(stringResource(R.string.server_disclosure), size = 13, muted = true, lines = Int.MAX_VALUE)
            if (saved.enabled) {
                Label(ly.anoma.hex.speech.transcriptionUrl(saved.destination.url), lines = Int.MAX_VALUE)
                Label(saved.destination.model, lines = Int.MAX_VALUE)
                Label("Test sends three seconds of built-in speech. It doesn’t use the microphone.", size = 13, lines = Int.MAX_VALUE)
                Button(enabled = !busy && !testing, onClick = {
                    testing = true
                    testResult = "Testing…"
                    scope.launch {
                        testResult = withContext(Dispatchers.IO) {
                            try { ly.anoma.hex.speech.ServerSpeech(context).test(saved.destination) }
                            catch (_: Exception) { "Check the saved server settings and key." }
                        }
                        testing = false
                    }
                }) { Text("Test server") }
                testResult?.let { Label(it, size = 13, lines = Int.MAX_VALUE) }
                Button(onClick = { update { store.disable(context) } }, enabled = !busy) {
                    Text(stringResource(R.string.server_disable))
                }
            } else {
                OutlinedTextField(url, { url = it; key = "" }, Modifier.fillMaxWidth(),
                    enabled = !busy, singleLine = true, label = { Text(stringResource(R.string.server_url)) },
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri),
                    isError = url.isNotBlank() && !valid)
                if (url.isNotBlank() && !valid) Label(stringResource(R.string.server_invalid), size = 13, lines = Int.MAX_VALUE)
                OutlinedTextField(model, { model = it; key = "" }, Modifier.fillMaxWidth(),
                    enabled = !busy, singleLine = true, label = { Text(stringResource(R.string.server_model)) },
                    keyboardOptions = KeyboardOptions(autoCorrectEnabled = false))
                OutlinedTextField(key, { key = it }, Modifier.fillMaxWidth(),
                    enabled = !busy, singleLine = true, label = { Text(stringResource(R.string.server_key)) },
                    visualTransformation = PasswordVisualTransformation(),
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password))
                if (saved.hasKey) Label(stringResource(if (changed) R.string.server_changed else R.string.server_saved_key),
                    size = 13, muted = true, lines = Int.MAX_VALUE)
                Button(enabled = !busy && valid && model.isNotBlank() && (!changed || key.isNotBlank()),
                    onClick = { update { store.enable(context, url.trim(), model.trim(), key.trim()) } }) {
                    Text(stringResource(R.string.server_enable))
                }
            }
            if (saved.destination.url.isNotEmpty() || failed) {
                TextButton(onClick = { update { store.erase(context) } }, enabled = !busy) {
                    Text(stringResource(R.string.server_erase))
                }
            }
            if (failed) Label(stringResource(R.string.server_failed), size = 13, lines = Int.MAX_VALUE)
        }
    }
}
