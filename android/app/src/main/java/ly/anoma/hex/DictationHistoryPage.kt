package ly.anoma.hex

import android.content.Context
import android.content.Intent
import android.provider.Settings
import android.text.format.Formatter
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalWindowInfo
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import ly.anoma.hex.speech.DictationHistory
import ly.anoma.hex.speech.RecordingNotice
import ly.anoma.hex.speech.SpeechPreferences

/** Android's own page for Hex's notices. */
internal fun noticeSettings(context: Context) = Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS)
    .putExtra(Settings.EXTRA_APP_PACKAGE, context.packageName).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)

/** Settings › Dictation: whether a recording goes on with the screen locked, which needs Hex's notice allowed. */
@Composable internal fun RecordingLock() {
    val context = LocalContext.current
    // Read again on the way back from Android's page.
    val on = remember(LocalWindowInfo.current.isWindowFocused) { RecordingNotice.allowed(context) }
    Entry(stringResource(R.string.recording_lock), stringResource(if (on) R.string.recording_lock_on else R.string.recording_lock_off),
        noteLines = Int.MAX_VALUE, action = { context.startActivity(noticeSettings(context)) })
}

/** Settings › Dictation › Dictation history: the switch, the space used and one button to delete everything. The
 * dictations themselves are in the keyboard, where they are inserted. */
@Composable internal fun DictationHistoryPage(speech: SpeechPreferences, revision: Int) {
    val context = LocalContext.current
    val history = remember(context) { DictationHistory.of(context) }
    val keep = remember(revision) { speech.history }
    var asking by remember { mutableStateOf(false) }
    var cleared by remember { mutableStateOf(0) }
    val (count, bytes) = remember(revision, cleared) { history.size to history.bytes() }
    Card {
        Toggle(stringResource(R.string.dictation_history_keep), stringResource(R.string.dictation_history_detail), keep,
            noteLines = Int.MAX_VALUE) { speech.history = it }
    }
    if (count > 0) Card {
        Entry(pluralStringResource(R.plurals.dictation_history_used, count, count, Formatter.formatShortFileSize(context, bytes)),
            titleLines = 2)
        Rule()
        Entry(stringResource(if (asking) R.string.dictation_history_clear_sure else R.string.dictation_history_clear), titleLines = 2,
            action = { if (asking) { history.clear(); cleared++ }; asking = !asking })
    }
}
