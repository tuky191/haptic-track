package com.haptictrack.tracking

/**
 * Paces attempts to restart the visual tracker while the detector alone is
 * holding the lock (#214).
 *
 * Each attempt costs an identity embed and, if it passes, a tracker init, so
 * they are spaced out: the wait starts at [baseDelayFrames] and doubles after
 * every attempt up to [maxDelayFrames]. It returns to the base only once the
 * tracker has run for [healthyFrames] consecutive frames — on objects where it
 * dies within seconds every time (small, transparent) attempts become rare
 * instead of thrashing.
 *
 * Extracted from [ObjectTracker] so the pacing is unit-testable.
 */
class VtReinitBackoff(
    private val baseDelayFrames: Int,
    private val maxDelayFrames: Int,
    private val healthyFrames: Int,
) {
    private var delay = baseDelayFrames
    private var waited = 0
    private var aliveFrames = 0

    /** Call on every frame the visual tracker produced a result. */
    fun onVtFrame() {
        if (++aliveFrames >= healthyFrames) delay = baseDelayFrames
    }

    /**
     * Call on every frame where the tracker is off and the detector holds the
     * lock. Returns true when a re-init attempt should be made on this frame.
     */
    fun attemptDue(): Boolean {
        aliveFrames = 0
        if (++waited < delay) return false
        waited = 0
        delay = (delay * 2).coerceAtMost(maxDelayFrames)
        return true
    }

    fun reset() {
        delay = baseDelayFrames
        waited = 0
        aliveFrames = 0
    }
}
