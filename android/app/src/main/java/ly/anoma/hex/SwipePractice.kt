package ly.anoma.hex

import android.content.Context
import android.os.Bundle
import android.text.InputFilter
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputConnection
import android.view.inputmethod.InputConnectionWrapper
import android.view.inputmethod.InputMethodManager
import android.widget.EditText
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import ly.anoma.hex.keyboard.HexKeyboard

internal val practiceWords = listOf(
    "world", "water", "right", "from", "home", "please", "time", "after", "work", "school",
    "where", "bright", "send", "about", "phone", "write", "people", "like", "before", "place",
    "first", "could", "again", "watch", "night", "good", "think", "today", "stop", "thanks"
)

internal data class PracticeRound(val index: Int = 0, val correct: Int = 0) {
    val prompt get() = practiceWords.getOrNull(index)
    fun score(word: String): PracticeRound {
        val expected = prompt ?: return this
        return PracticeRound(index + 1, correct + if (expected.equals(word, ignoreCase = true)) 1 else 0)
    }
}

private const val PRACTICE = "ly.anoma.hex.SWIPE_PRACTICE"

internal fun HexKeyboard.sendPracticeReading(word: String): Boolean {
    val info = currentInputEditorInfo ?: return false
    if (info.packageName != packageName || info.privateImeOptions != PRACTICE) return false
    currentInputConnection?.performPrivateCommand(PRACTICE, Bundle().apply { putString("word", word) })
    return true
}

private class PracticeField(context: Context, val submit: (String) -> Unit) : EditText(context) {
    init {
        privateImeOptions = PRACTICE
        imeOptions = EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING or EditorInfo.IME_FLAG_NO_EXTRACT_UI
        isSaveEnabled = false
        isSingleLine = true
        hint = "Tap here to show Hex Fold"
        filters = arrayOf(InputFilter.LengthFilter(0))
    }

    override fun onDetachedFromWindow() {
        context.getSystemService(InputMethodManager::class.java)?.hideSoftInputFromWindow(windowToken, 0)
        super.onDetachedFromWindow()
    }

    override fun onCreateInputConnection(outAttrs: EditorInfo): InputConnection? {
        val base = super.onCreateInputConnection(outAttrs) ?: return null
        return object : InputConnectionWrapper(base, false) {
            override fun performPrivateCommand(action: String?, data: Bundle?): Boolean {
                if (action != PRACTICE) return super.performPrivateCommand(action, data)
                if (isAttachedToWindow && isFocused) submit(data?.getString("word").orEmpty())
                return true
            }
        }
    }
}

@Composable
internal fun SwipePracticePage(enabled: Boolean, enable: () -> Unit) {
    val context = LocalContext.current
    val prefs = remember { context.getSharedPreferences("swipe_practice", Context.MODE_PRIVATE) }
    var saved by remember { mutableIntStateOf(prefs.getInt("score", -1)) }
    var index by rememberSaveable { mutableIntStateOf(0) }
    var correct by rememberSaveable { mutableIntStateOf(0) }
    var previous by remember { mutableStateOf("") }
    var running by rememberSaveable { mutableStateOf(false) }
    if (!running) {
        if (saved >= 0) {
            Label("$saved out of ${practiceWords.size} correct", size = 23)
            Action("Delete score") {
                prefs.edit().remove("score").apply()
                saved = -1
            }
        }
        Label("Swipe each English word once with Hex Fold. Only the first choice counts. Only your latest score is saved, on this phone.", lines = 6)
        if (!enabled) Action("Turn on swipe typing", enable)
        else Action(if (saved < 0) "Start practice" else "Try again") {
            index = 0
            correct = 0
            previous = ""
            running = true
        }
        return
    }
    Label("Word ${index + 1} of ${practiceWords.size}", muted = true)
    Label(practiceWords[index], size = 30)
    AndroidView(modifier = Modifier.fillMaxWidth(), factory = { ctx ->
        PracticeField(ctx) { word ->
            val round = PracticeRound(index, correct)
            val next = round.score(word)
            previous = if (next.correct > correct) "Correct" else "Expected ${round.prompt} · Read ${word.ifEmpty { "nothing" }}"
            correct = next.correct
            index = next.index
            if (next.prompt == null) {
                running = false
                saved = correct
                prefs.edit().putInt("score", correct).apply()
                previous = ""
            }
        }.apply {
            post {
                requestFocus()
                context.getSystemService(InputMethodManager::class.java)?.showSoftInput(this, 0)
            }
        }
    })
    Label(previous.ifEmpty { "Swipe the word above. Taps don’t count." }, lines = 2)
    Action("Stop practice") { running = false }
}
