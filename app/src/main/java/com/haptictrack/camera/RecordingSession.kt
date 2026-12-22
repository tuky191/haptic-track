package com.haptictrack.camera

/**
 * Which recording, if any, is active. [H] is the handle used to stop it.
 *
 * CameraX's Finalize event doesn't identify its Recording, so every start gets a token that
 * the event listener captures. Synchronized: sentry starts recordings on the camera
 * processing thread while stop and Finalize arrive on main.
 */
internal class RecordingSession<H : Any> {

    /**
     * @property isLatest no newer recording has started since this one
     * @property cancelledEarly the user stopped it within [EARLY_CANCEL_MS] of starting
     */
    data class FinalizeOutcome(val isLatest: Boolean, val cancelledEarly: Boolean)

    companion object {
        const val EARLY_CANCEL_MS = 2_000L
    }

    private var latestToken = 0L
    private var activeToken: Long? = null
    private var activeHandle: H? = null
    private var startedAtMs = 0L
    private val earlyCancelled = mutableSetOf<Long>()

    val isRecording: Boolean
        @Synchronized get() = activeToken != null

    @Synchronized
    fun begin(nowMs: Long): Long {
        latestToken++
        activeToken = latestToken
        activeHandle = null
        startedAtMs = nowMs
        return latestToken
    }

    /** Returns false if the recording already ended, in which case the caller must stop [handle]. */
    @Synchronized
    fun attach(token: Long, handle: H): Boolean {
        if (token != activeToken) return false
        activeHandle = handle
        return true
    }

    @Synchronized
    fun isActive(token: Long): Boolean = token == activeToken

    /** User-requested stop. Returns the handle to stop, if there is one. */
    @Synchronized
    fun stop(nowMs: Long): H? {
        val token = activeToken ?: return null
        if (nowMs - startedAtMs <= EARLY_CANCEL_MS) earlyCancelled += token
        return activeHandle.also { clearActive() }
    }

    @Synchronized
    fun onFinalize(token: Long): FinalizeOutcome {
        if (token == activeToken) clearActive()
        return FinalizeOutcome(
            isLatest = token == latestToken,
            cancelledEarly = earlyCancelled.remove(token)
        )
    }

    private fun clearActive() {
        activeToken = null
        activeHandle = null
    }
}
