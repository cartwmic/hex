package ly.anoma.hex.keyboard

import kotlin.math.roundToInt

internal object ThumbWidth {
    const val MIN = 200
    const val MAX = 400

    fun margin(available: Int, density: Float, width: Int, enabled: Boolean): Int =
        if (enabled) (available - (width.coerceIn(MIN, MAX) * density).roundToInt()).coerceAtLeast(0) else 0
}
