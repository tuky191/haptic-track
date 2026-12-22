package com.haptictrack.camera

import org.junit.Assert.*
import org.junit.Test

class RecordingSessionTest {

    private val session = RecordingSession<String>()

    private fun start(handle: String, nowMs: Long = 0L): Long =
        session.begin(nowMs).also { assertTrue(session.attach(it, handle)) }

    @Test
    fun `recording that finalizes on its own is no longer active`() {
        val token = start("a")
        val outcome = session.onFinalize(token)
        assertFalse(session.isRecording)
        assertTrue(outcome.isLatest)
        assertFalse(outcome.cancelledEarly)
        assertNull("nothing left to stop", session.stop(100))
    }

    @Test
    fun `late finalize from a stopped recording does not clear a newer one`() {
        val old = start("old")
        assertEquals("old", session.stop(5_000))
        start("new", nowMs = 5_100)

        assertFalse(session.onFinalize(old).isLatest)

        assertTrue(session.isRecording)
        assertEquals("new", session.stop(9_000))
    }

    @Test
    fun `finalize after a user stop with no newer recording is still the latest`() {
        val token = start("a")
        session.stop(5_000)
        assertFalse(session.isRecording)
        assertTrue(session.onFinalize(token).isLatest)
    }

    @Test
    fun `only a user stop soon after start counts as an early cancel`() {
        val quick = start("quick", nowMs = 1_000)
        session.stop(1_200)
        assertTrue(session.onFinalize(quick).cancelledEarly)

        val long = start("long", nowMs = 2_000)
        session.stop(12_000)
        assertFalse(session.onFinalize(long).cancelledEarly)
    }

    @Test
    fun `early cancel is attributed to its own recording after a restart`() {
        val old = start("old", nowMs = 0)
        session.stop(200)
        val new = start("new", nowMs = 300)
        assertTrue(session.onFinalize(old).cancelledEarly)
        assertFalse(session.onFinalize(new).cancelledEarly)
    }

    @Test
    fun `counts as recording between begin and attach`() {
        session.begin(0)
        assertTrue(session.isRecording)
    }

    @Test
    fun `attach is refused when stopped or finalized before the handle arrived`() {
        val stopped = session.begin(0)
        assertNull(session.stop(10))
        assertFalse(session.attach(stopped, "a"))

        val finalized = session.begin(20)
        session.onFinalize(finalized)
        assertFalse(session.attach(finalized, "b"))
        assertFalse(session.isRecording)
    }
}
