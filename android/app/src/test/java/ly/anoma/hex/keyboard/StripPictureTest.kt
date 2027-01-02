package ly.anoma.hex.keyboard

import android.graphics.Bitmap
import android.graphics.Canvas
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import ly.anoma.hex.R
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.ParameterizedRobolectricTestRunner
import org.robolectric.Robolectric
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.File

/** The real strip, drawn at the folded widths of a Fold, in each language Hex is translated into: a button's label is
 * one whole line. Pictures go to build/strip-pictures. */
@RunWith(ParameterizedRobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [34], application = android.app.Application::class)
class StripPictureTest(private val language: String, private val width: Int, private val font: Float) {
    private fun texts(view: View): List<TextView> = when {
        view.visibility != View.VISIBLE -> emptyList()
        view is TextView -> listOf(view)
        view is ViewGroup -> (0 until view.childCount).flatMap { texts(view.getChildAt(it)) }
        else -> emptyList()
    }

    private fun draw(strip: StripView, name: String) {
        val density = strip.resources.displayMetrics.density
        repeat(2) {
            strip.measure(View.MeasureSpec.makeMeasureSpec((width * density).toInt(), View.MeasureSpec.EXACTLY),
                View.MeasureSpec.makeMeasureSpec(strip.stripHeight, View.MeasureSpec.EXACTLY))
            strip.layout(0, 0, strip.measuredWidth, strip.measuredHeight)
            strip.update()
            Shadows.shadowOf(android.os.Looper.getMainLooper()).idle()
        }
        val picture = Bitmap.createBitmap(strip.width, strip.height, Bitmap.Config.ARGB_8888)
        strip.draw(Canvas(picture).apply { drawColor(strip.context.getColor(R.color.keyboard)) })
        val folder = File("build/strip-pictures").apply { mkdirs() }
        File(folder, "$language-$width-$font-$name.png").outputStream().use { picture.compress(Bitmap.CompressFormat.PNG, 100, it) }
    }

    private fun whole(text: TextView) {
        val said = "$language $width ${text.text}"
        assertEquals(said, 1, text.lineCount)
        assertEquals(said, 0, text.layout.getEllipsisCount(0))
        assertTrue(said, text.layout.getLineWidth(0) <= text.width - text.compoundPaddingLeft - text.compoundPaddingRight + 1)
    }

    @Test fun labelsAreOneWholeLine() {
        RuntimeEnvironment.setQualifiers("$language-w${width}dp-h960dp-420dpi")
        RuntimeEnvironment.setFontScale(font)
        val ime = Robolectric.buildService(HexKeyboard::class.java).create().get()
        // An ordinary field, with every key the strip can have beside a label.
        KeyboardEngine::class.java.getDeclaredField("secure").apply { isAccessible = true }.setBoolean(ime.engine, false)
        ime.feedback.clipboardKeys = true
        val view = KeyboardView(ime, ime)
        val strip = view.getChildAt(0) as StripView
        fun label(vararg ids: Int): TextView {
            val wanted = ids.map { ime.getString(it) }
            return texts(strip).single { it.text.toString() in wanted }
        }
        strip.undo(true)
        draw(strip, "undo")
        whole(label(R.string.keyboard_undo_dictation, R.string.keyboard_undo_short))
        for ((name, long, short) in listOf(
            Triple("retry", R.string.keyboard_retry_dictation, R.string.keyboard_retry_short),
            Triple("insert", R.string.keyboard_kept, R.string.keyboard_kept_short))) {
            strip.notice(StripNotice(ime.getString(long), "", {}, {}, ime.getString(short)))
            draw(strip, name)
            whole(label(long, short))
        }
        strip.notice(null); strip.undo(false)
        strip.status(ly.anoma.hex.speech.SpeechPhase.Idle, ime.getString(R.string.keyboard_note_no_speech), false, note = true)
        draw(strip, "no-speech")
        whole(label(R.string.keyboard_note_no_speech))
    }

    companion object {
        @JvmStatic @ParameterizedRobolectricTestRunner.Parameters(name = "{0} {1}dp font {2}")
        fun cases() = listOf("en", "de", "ru", "tr", "zh-rCN").flatMap { l ->
            listOf(arrayOf<Any>(l, 320, 1f), arrayOf<Any>(l, 360, 1f), arrayOf<Any>(l, 360, 2f), arrayOf<Any>(l, 411, 1f))
        }
    }
}
