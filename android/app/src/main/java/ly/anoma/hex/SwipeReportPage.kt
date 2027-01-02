package ly.anoma.hex

import android.content.ClipboardManager
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalContext
import ly.anoma.hex.keyboard.SwipeLog
import ly.anoma.hex.keyboard.hexClip
import ly.anoma.hex.typing.TypingPreferences

internal const val SWIPE_REPORT_SAYS = "Counts your swipes and keeps the swiped words you changed or deleted, the word you used instead and " +
    "your finger’s path. Of the words you kept it saves one in ${SwipeLog.SHARE}, at random. Never in passwords, private tabs, web addresses or " +
    "fields that ask not to be learned from, and never the words around a swipe. It stays on this phone and in no backup."

/** Keyboard › Swipe report: the switch, the report as it would be copied, the copy and one button to delete everything. */
@Composable internal fun SwipeReportPage(typing: TypingPreferences, revision: Int) {
    val context = LocalContext.current
    val log = remember(context) { SwipeLog.of(context) }
    val on = remember(revision) { typing.swipeReport }
    var changed by remember { mutableIntStateOf(0) }
    var asking by remember { mutableStateOf(false) }
    var copied by remember { mutableStateOf(false) }
    val report = remember(revision, changed) { log.report(BuildConfig.VERSION_NAME) }
    Card {
        Toggle("Keep a swipe report", SWIPE_REPORT_SAYS, on, noteLines = Int.MAX_VALUE) {
            typing.swipeReport = it
            if (!it) log.watch.forget()
        }
    }
    if (report == null) { Label("Nothing kept yet.", muted = true); return }
    Card { Label(report, size = 13, lines = Int.MAX_VALUE) }
    Card {
        Entry(if (copied) "Copied" else "Copy swipe report", "Copies exactly the text above. Nothing is sent.", if (copied) "✓" else "Copy", {
            context.getSystemService(ClipboardManager::class.java)?.setPrimaryClip(hexClip("Hex swipe report", report))
            copied = true
        })
        Rule()
        Entry(if (asking) "Tap again to delete everything kept" else "Delete swipe report and paths", action = {
            if (asking) { log.clear(); changed++; copied = false }
            asking = !asking
        })
    }
}
