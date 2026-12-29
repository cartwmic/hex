package ly.anoma.hex.keyboard

import kotlin.math.roundToInt
import ly.anoma.hex.typing.KeyGrid

internal object ThumbWidth {
    const val MIN = 200
    const val MAX = 400

    fun swipeGrid(grid: KeyGrid, density: Float, oneHanded: Boolean): KeyGrid {
        if (!oneHanded) return grid
        val reference = MAX * density / 10.0
        if (grid.pitchX >= reference) return grid
        return KeyGrid(grid.centres, (reference + grid.pitchX) / 2, grid.pitchY, thumbSwipe = true)
    }

    fun margin(available: Int, density: Float, width: Int, enabled: Boolean): Int =
        if (enabled) (available - (width.coerceIn(MIN, MAX) * density).roundToInt()).coerceAtLeast(0) else 0
}
