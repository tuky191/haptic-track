package com.haptictrack.tracking

import org.junit.Assert.assertEquals
import org.junit.Test

class GuidanceThrottleTest {
    private val gap = GuidanceEngine.MIN_GAP_MS

    @Test fun `first non-none cue speaks immediately`() {
        val e = GuidanceEngine()
        assertEquals(Cue.MOVE_LEFT, e.throttle(listOf(Cue.MOVE_LEFT), 0L))
    }
    @Test fun `same cue within gap is suppressed`() {
        val e = GuidanceEngine()
        e.throttle(listOf(Cue.MOVE_LEFT), 0L)
        assertEquals(Cue.NONE, e.throttle(listOf(Cue.MOVE_LEFT), gap - 1))
    }
    @Test fun `different cue still waits for the gap`() {
        val e = GuidanceEngine()
        e.throttle(listOf(Cue.MOVE_LEFT), 0L)
        assertEquals(Cue.NONE, e.throttle(listOf(Cue.TILT_UP), gap - 1))
        assertEquals(Cue.TILT_UP, e.throttle(listOf(Cue.TILT_UP), gap + 1))
    }
    @Test fun `nothing true speaks nothing`() {
        val e = GuidanceEngine()
        assertEquals(Cue.NONE, e.throttle(emptyList(), 10_000L))
    }
    @Test fun `HOLD speaks once then stays silent`() {
        val e = GuidanceEngine()
        assertEquals(Cue.HOLD, e.throttle(listOf(Cue.HOLD), 0L))
        assertEquals(Cue.NONE, e.throttle(listOf(Cue.HOLD), gap * 5))
    }
    @Test fun `HOLD can speak again after leaving and re-entering hold`() {
        val e = GuidanceEngine()
        e.throttle(listOf(Cue.HOLD), 0L)
        e.throttle(listOf(Cue.MOVE_LEFT), gap + 1)               // left hold
        assertEquals(Cue.HOLD, e.throttle(listOf(Cue.HOLD), gap * 3)) // re-entered hold
    }
    @Test fun `reset clears state`() {
        val e = GuidanceEngine()
        e.throttle(listOf(Cue.MOVE_LEFT), 0L)
        e.reset()
        assertEquals(Cue.MOVE_LEFT, e.throttle(listOf(Cue.MOVE_LEFT), 10L))
    }

    private fun GuidanceEngine.speakFor(utterances: Int, cues: List<Cue>) =
        (0 until utterances).map { throttle(cues, it * gap) }

    @Test fun `permanent LEVEL yields to drift cues`() {
        assertEquals(
            listOf(Cue.LEVEL, Cue.MOVE_LEFT, Cue.TILT_UP, Cue.LEVEL),
            GuidanceEngine().speakFor(4, listOf(Cue.LEVEL, Cue.MOVE_LEFT, Cue.TILT_UP)))
    }
    @Test fun `lone persistent cue keeps repeating at the gap`() {
        assertEquals(listOf(Cue.LEVEL, Cue.LEVEL), GuidanceEngine().speakFor(2, listOf(Cue.LEVEL)))
    }
    @Test fun `flickering high priority cue cannot starve drift`() {
        val e = GuidanceEngine()
        assertEquals(Cue.LEVEL, e.throttle(listOf(Cue.LEVEL, Cue.MOVE_LEFT), 0L))
        e.throttle(listOf(Cue.MOVE_LEFT), gap / 2)
        assertEquals(Cue.MOVE_LEFT, e.throttle(listOf(Cue.LEVEL, Cue.MOVE_LEFT), gap))
    }
    @Test fun `only currently true cues are spoken`() {
        val e = GuidanceEngine()
        e.throttle(listOf(Cue.LEVEL, Cue.MOVE_LEFT), 0L)
        assertEquals(Cue.TILT_UP, e.throttle(listOf(Cue.TILT_UP), gap))
    }
    @Test fun `HOLD is spoken once after persistent cues clear`() {
        val e = GuidanceEngine()
        e.speakFor(3, listOf(Cue.LEVEL, Cue.MOVE_LEFT))
        assertEquals(Cue.HOLD, e.throttle(listOf(Cue.HOLD), gap * 3))
        assertEquals(Cue.NONE, e.throttle(listOf(Cue.HOLD), gap * 9))
    }
}
