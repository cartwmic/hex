package ly.anoma.hex.keyboard

import android.content.Context
import android.media.AudioAttributes
import android.media.MediaPlayer
import android.graphics.drawable.GradientDrawable
import android.text.TextUtils
import android.text.format.DateUtils
import android.text.format.Formatter
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.widget.LinearLayout
import android.widget.TextView
import ly.anoma.hex.R
import ly.anoma.hex.speech.DictationEntry
import ly.anoma.hex.speech.DictationHistory
import ly.anoma.hex.speech.clock
import ly.anoma.hex.useInter
import kotlin.math.roundToInt

/** The Hex menu's Dictation history: every kept dictation, newest first, with its time, length, model and words. A tap
 * opens one to insert, copy, play, retry or delete it. */
internal class HistoryPage(private val context: Context, private val body: LinearLayout, private val ime: HexKeyboard,
                           private val insert: (String) -> Unit, private val redraw: () -> Unit) {
    private val history = DictationHistory.of(context)
    private var open: String? = null
    private var retrying = false
    private var deleting = false
    private var shown = PAGE
    private var player: MediaPlayer? = null
    private var playing: String? = null
    private val density = context.resources.displayMetrics.density
    private fun dp(n: Float) = (density * n).roundToInt()
    private fun s(id: Int) = context.getString(id)

    fun reset() { open = null; retrying = false; deleting = false; shown = PAGE; stop() }

    fun stop() {
        player?.release(); player = null; playing = null
    }

    fun fill() {
        val total = history.size
        val line = LinearLayout(context).apply {
            gravity = Gravity.CENTER_VERTICAL; minimumHeight = dp(40f); setPadding(dp(16f), 0, dp(4f), 0)
        }
        line.addView(text(when {
            total == 0 -> s(if (ime.preferences.history) R.string.dictation_history_empty else R.string.dictation_history_off)
            else -> context.resources.getQuantityString(R.plurals.dictation_history_used, total, total,
                Formatter.formatShortFileSize(context, history.bytes()))
        }, 13f, 450, R.color.quiet).apply { maxLines = 3 }, LinearLayout.LayoutParams(0, -2, 1f))
        body.addView(line, LinearLayout.LayoutParams(-1, -2))
        history.entries(shown).forEach(::tile)
        if (total > shown) body.addView(action(s(R.string.dictation_history_older)) { shown += PAGE; redraw() },
            LinearLayout.LayoutParams(-1, dp(44f)))
        body.addView(View(context), LinearLayout.LayoutParams(-1, dp(KeyboardMetrics.GAP)))
    }

    private fun tile(entry: DictationEntry) {
        val held = entry.id == open
        val progress = history.progress(entry.id)
        val tile = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            background = GradientDrawable().apply {
                cornerRadius = KeyboardMetrics.CORNER * density
                setColor(context.getColor(if (held) R.color.modifier else R.color.key))
            }
        }
        val about = listOf(
            DateUtils.formatDateTime(context, entry.at, DateUtils.FORMAT_SHOW_TIME or
                if (DateUtils.isToday(entry.at)) 0 else DateUtils.FORMAT_SHOW_DATE or DateUtils.FORMAT_ABBREV_ALL),
            clock(entry.seconds), entry.model).filter(String::isNotEmpty).joinToString(" · ")
        val state = when {
            progress != null -> s(R.string.keyboard_transcribing) + if (progress.isEmpty()) "" else " $progress"
            entry.note.isNotEmpty() -> entry.note
            entry.text.isEmpty() -> s(R.string.dictation_history_unfinished)
            else -> null
        }
        val face = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL; setPadding(dp(12f), dp(9f), dp(12f), dp(9f)); minimumHeight = dp(44f)
            isFocusable = true
            contentDescription = listOfNotNull(about, state, entry.text.ifEmpty { null }).joinToString(". ")
            setOnClickListener { open = if (held) null else entry.id; retrying = false; deleting = false; redraw() }
        }
        fun row(value: String, size: Float, weight: Int, color: Int, lines: Int) = face.addView(text(value, size, weight, color).apply {
            maxLines = lines; ellipsize = TextUtils.TruncateAt.END; importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
            setPadding(0, 0, 0, dp(3f))
        })
        row(about, 12f, 500, R.color.quiet, 1)
        if (state != null) row(state, 14f, 500, R.color.ink, 2)
        if (entry.text.isNotEmpty()) row(entry.text, 15f, 450, R.color.ink, if (held) Int.MAX_VALUE else 2)
        tile.addView(face, LinearLayout.LayoutParams(-1, -2))
        if (held) actions(tile, entry, progress)
        body.addView(tile, LinearLayout.LayoutParams(-1, -2).apply {
            val side = dp(KeyboardMetrics.SIDE + KeyboardMetrics.GAP / 2)
            marginStart = side; marginEnd = side; topMargin = dp(KeyboardMetrics.GAP)
        })
    }

    private fun actions(tile: LinearLayout, entry: DictationEntry, progress: String?) {
        if (progress != null) {
            // A dictation still going on has its own ✕; only a retry is stopped here.
            if (ime.retrying(entry.id)) tile.addView(action(s(R.string.dictation_history_stop)) { ime.stopRetry(entry.id) },
                LinearLayout.LayoutParams(-1, dp(44f)))
            return
        }
        if (retrying) {
            for ((name, options) in ime.retryChoices()) tile.addView(action(name) {
                retrying = false; ime.retry(entry.id, options); redraw()
            }, LinearLayout.LayoutParams(-1, dp(44f)))
            tile.addView(action(s(R.string.keyboard_clipboard_cancel)) { retrying = false; redraw() }, LinearLayout.LayoutParams(-1, dp(44f)))
            return
        }
        val row = LinearLayout(context).apply { gravity = Gravity.CENTER_VERTICAL }
        fun add(label: String, act: () -> Unit) = row.addView(action(label, act), LinearLayout.LayoutParams(0, dp(44f), 1f))
        if (entry.text.isNotEmpty()) {
            add(s(R.string.dictation_history_insert)) { insert(entry.text) }
            add(s(R.string.keyboard_tool_copy)) { ime.copyText(entry.text) }
        }
        if (entry.samples > 0) {
            add(s(if (playing == entry.id) R.string.dictation_history_stop else R.string.dictation_history_play)) { play(entry.id) }
            add(s(R.string.dictation_history_retry)) { stop(); retrying = true; deleting = false; redraw() }
        }
        // The recording can't be had back, so the second tap deletes.
        add(s(if (deleting) R.string.dictation_history_delete_sure else R.string.keyboard_clipboard_delete)) {
            if (deleting) { reset(); history.delete(entry.id) } else { deleting = true; redraw() }
        }
        tile.addView(row, LinearLayout.LayoutParams(-1, -2))
    }

    private fun play(id: String) {
        val again = playing == id
        stop()
        if (!again) try {
            player = MediaPlayer().apply {
                setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
                setDataSource(history.file(id).path)
                setOnCompletionListener { stop(); redraw() }
                prepare(); start()
            }
            playing = id
        } catch (_: Exception) { stop() }
        redraw()
    }

    private fun action(label: String, act: () -> Unit) = text(label, 14f, 500, R.color.ink).apply {
        gravity = Gravity.CENTER; maxLines = 1; setPadding(dp(4f), 0, dp(4f), 0)
        isFocusable = true; setOnClickListener { act() }
    }

    private fun text(value: String, size: Float, weight: Int, color: Int) = TextView(context).apply {
        text = value; setTextSize(TypedValue.COMPLEX_UNIT_DIP, size); useInter(weight); includeFontPadding = false
        setTextColor(context.getColor(color))
    }

    private companion object { const val PAGE = 30 }
}
