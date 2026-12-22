package com.haptictrack.tracking

import org.junit.Assert.assertEquals
import org.junit.Test

/** #214: pacing of visual-tracker re-initialisation while the detector holds the lock. */
class VtReinitBackoffTest {

    private fun backoff() = VtReinitBackoff(baseDelayFrames = 5, maxDelayFrames = 160, healthyFrames = 90)

    /** Detector-only frames until the next attempt is due. */
    private fun framesUntilAttempt(b: VtReinitBackoff): Int {
        var n = 1
        while (!b.attemptDue()) n++
        return n
    }

    private fun vtRuns(b: VtReinitBackoff, frames: Int) = repeat(frames) { b.onVtFrame() }

    @Test
    fun `first attempt comes after the base delay`() {
        assertEquals(5, framesUntilAttempt(backoff()))
    }

    @Test
    fun `tracker that keeps dying young is retried less and less often`() {
        // Small/transparent object: every re-init survives ~20 frames.
        val b = backoff()
        val gaps = (1..8).map { framesUntilAttempt(b).also { vtRuns(b, 20) } }
        assertEquals(listOf(5, 10, 20, 40, 80, 160, 160, 160), gaps)
    }

    @Test
    fun `refused attempts back off the same way`() {
        // Identity check keeps failing, so the tracker never runs in between.
        val b = backoff()
        val gaps = (1..4).map { framesUntilAttempt(b) }
        assertEquals(listOf(5, 10, 20, 40), gaps)
    }

    @Test
    fun `a healthy run restores the base delay`() {
        val b = backoff()
        repeat(4) { framesUntilAttempt(b); vtRuns(b, 20) }
        framesUntilAttempt(b)
        vtRuns(b, 90)
        assertEquals(5, framesUntilAttempt(b))
    }

    @Test
    fun `short runs do not add up to a healthy one`() {
        val b = backoff()
        framesUntilAttempt(b); vtRuns(b, 60)
        framesUntilAttempt(b); vtRuns(b, 60)
        assertEquals(20, framesUntilAttempt(b))
    }

    @Test
    fun `reset restores the base delay`() {
        val b = backoff()
        repeat(3) { framesUntilAttempt(b) }
        b.reset()
        assertEquals(5, framesUntilAttempt(b))
    }
}
