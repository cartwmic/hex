package ly.anoma.hex.keyboard

import org.junit.Assert.assertEquals
import org.junit.Test

class ThumbWidthTest {
    @Test fun keepsTheSameReachAcrossScreens() {
        assertEquals(360, ThumbWidth.margin(1080, 3f, 240, true))
        assertEquals(1360, ThumbWidth.margin(2080, 3f, 240, true))
        assertEquals(0, ThumbWidth.margin(2080, 3f, 240, false))
        assertEquals(0, ThumbWidth.margin(500, 3f, 240, true))
    }
}
