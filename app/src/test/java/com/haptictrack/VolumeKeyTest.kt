package com.haptictrack

import android.view.KeyEvent
import org.junit.Assert.*
import org.junit.Test

class VolumeKeyTest {

    private var downs = 0
    private var ups = 0

    private fun press(keyCode: Int, repeatCount: Int) =
        handleVolumeKey(keyCode, repeatCount, onVolumeDown = { downs++ }, onVolumeUp = { ups++ })

    @Test
    fun `holding a volume key acts once and consumes every repeat`() {
        for (repeat in 0..20) {
            assertTrue(press(KeyEvent.KEYCODE_VOLUME_DOWN, repeat))
            assertTrue(press(KeyEvent.KEYCODE_VOLUME_UP, repeat))
        }
        assertEquals(1, downs)
        assertEquals(1, ups)
    }

    @Test
    fun `other keys are not consumed`() {
        assertFalse(press(KeyEvent.KEYCODE_BACK, 0))
        assertEquals(0, downs + ups)
    }
}
