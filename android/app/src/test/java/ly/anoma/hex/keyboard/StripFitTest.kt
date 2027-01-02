package ly.anoma.hex.keyboard

import org.junit.Assert.assertEquals
import org.junit.Test

class StripFitTest {
    private fun undo(free: Int) = undoFit(free, all = 200, few = 128, full = 145, short = 83)
    private fun notice(free: Int, short: Int? = 90) = noticeFit(free, all = 200, few = 128, full = 214, short = short)

    @Test fun undoShortensBeforeTheLastKeysGo() {
        assertEquals(StripFit(StripLabel.Full, StripKeys.All), undo(345))
        assertEquals(StripFit(StripLabel.Full, StripKeys.Few), undo(344))
        assertEquals(StripFit(StripLabel.Short, StripKeys.Few), undo(272))
        assertEquals(StripFit(StripLabel.Full, StripKeys.None), undo(210))
        assertEquals(StripFit(StripLabel.Short, StripKeys.None), undo(144))
        assertEquals(StripFit(StripLabel.Icon, StripKeys.None), undo(82))
    }

    @Test fun aNoticeKeepsItsWordsAheadOfTheKeys() {
        assertEquals(StripFit(StripLabel.Full, StripKeys.All), notice(414))
        assertEquals(StripFit(StripLabel.Full, StripKeys.None), notice(260))
        assertEquals(StripFit(StripLabel.Short, StripKeys.None), notice(213))
        assertEquals(StripFit(StripLabel.Full, StripKeys.None), notice(213, short = null))
    }
}
