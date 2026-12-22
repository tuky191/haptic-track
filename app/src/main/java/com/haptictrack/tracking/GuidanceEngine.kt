package com.haptictrack.tracking

import android.graphics.PointF
import android.graphics.RectF
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Pure per-frame framing assessment. Given the locked subject geometry + camera roll + the chosen
 * framing target, it computes a composition bullseye, the desired subject size, a drift vector
 * (for the haptic channel), and every currently-true correction cue in priority order (for the
 * voice channel). assess() is stateless; throttle()/reset() carry the spoken-cue cadence state and
 * pick the one cue to speak.
 */
class GuidanceEngine {
    companion object {
        const val LEVEL_TOL_DEG = 8f
        const val DRIFT_TOL = 0.10f
        const val OCC_LOW = 0.7f
        const val OCC_HIGH = 1.4f
        const val YAW_PROFILE_DEG = 35f
        const val MIN_GAP_MS = 1800L
        private const val HEADROOM_TOP = 0.18f
        private const val ZOOM_LIMIT_EPS = 0.05f
    }

    // Cues already spoken, least recent first. throttle() runs on the camera processing thread,
    // reset() on the main thread, hence @Synchronized.
    private val spokenOrder = mutableListOf<Cue>()
    // Seeded one gap in the past so the first cue always clears MIN_GAP_MS. (Do NOT use
    // Long.MIN_VALUE — `frameTimeMs - Long.MIN_VALUE` overflows and silences the first cue.)
    private var lastSpokenMs: Long = -MIN_GAP_MS

    /**
     * Pick which of the currently-true [cues] (priority order) to speak this frame, or NONE.
     * The least recently spoken one wins, unspoken ones first, so a cue the operator can't or
     * won't act on takes turns with the others instead of masking them.
     */
    @Synchronized
    fun throttle(cues: List<Cue>, frameTimeMs: Long): Cue {
        val cue = cues.minByOrNull { spokenOrder.indexOf(it) } ?: return Cue.NONE
        if (cue == Cue.HOLD && spokenOrder.lastOrNull() == Cue.HOLD) return Cue.NONE  // hold spoken once
        if (frameTimeMs - lastSpokenMs < MIN_GAP_MS) return Cue.NONE
        spokenOrder.remove(cue)
        spokenOrder.add(cue)
        lastSpokenMs = frameTimeMs
        return cue
    }

    @Synchronized
    fun reset() {
        spokenOrder.clear()
        lastSpokenMs = -MIN_GAP_MS
    }

    fun assess(input: FramingInput): FramingAssessment {
        val subject = input.subject
        if (input.status != TrackingStatus.LOCKED || subject == null) {
            return FramingAssessment(emptyList(), PointF(0.5f, 0.5f), 0.15f, 0f, 0f, satisfied = false)
        }
        val region = regionFor(input.target, subject, input.face)
        val desiredOcc = occupancyFor(input.target)
        val bullseye = bullseyeFor(region, input.face?.yawDeg)
        val rcx = region.centerX(); val rcy = region.centerY()
        val driftX = ((rcx - bullseye.x) * 2f).coerceIn(-1f, 1f)
        val driftY = ((rcy - bullseye.y) * 2f).coerceIn(-1f, 1f)

        val cues = deriveCues(input, region, desiredOcc, driftX, driftY)
        return FramingAssessment(cues, bullseye, desiredOcc, driftX, driftY, satisfied = Cue.HOLD in cues)
    }

    private fun regionFor(target: FramingTarget, subject: RectF, face: FaceFraming?): RectF = when (target) {
        FramingTarget.FULL_BODY -> RectF(subject)
        FramingTarget.UPPER_BODY -> RectF(subject.left, subject.top, subject.right,
            subject.top + subject.height() * 0.55f)
        FramingTarget.FACE_HEAD -> face?.faceBox?.let { RectF(it) }
            ?: RectF(subject.left, subject.top, subject.right, subject.top + subject.height() * 0.25f)
    }

    private fun occupancyFor(target: FramingTarget): Float = when (target) {
        FramingTarget.FULL_BODY -> 0.45f
        FramingTarget.UPPER_BODY -> 0.40f
        FramingTarget.FACE_HEAD -> 0.22f
    }

    private fun bullseyeFor(region: RectF, yawDeg: Float?): PointF {
        val x = when {
            yawDeg == null || abs(yawDeg) < 12f -> 0.5f
            yawDeg > 0f -> 0.33f   // facing image-right -> seat on left third (lead room ahead)
            else -> 0.67f
        }
        val y = (HEADROOM_TOP + region.height() / 2f).coerceIn(0.2f, 0.8f)
        return PointF(x, y)
    }

    private fun deriveCues(
        input: FramingInput, region: RectF, desiredOcc: Float, driftX: Float, driftY: Float,
    ): List<Cue> {
        val cues = mutableListOf<Cue>()
        val holdDeg = (input.rollDeg / 90f).roundToInt() * 90
        if (abs(input.rollDeg - holdDeg) > LEVEL_TOL_DEG) cues += Cue.LEVEL

        val area = (region.width() * region.height()).coerceAtLeast(1e-6f)
        val occRatio = desiredOcc / area  // >1 = too small, <1 = too big
        val atMaxZoom = input.zoomRatio >= input.maxZoom - ZOOM_LIMIT_EPS
        val atMinZoom = input.zoomRatio <= input.minZoom + ZOOM_LIMIT_EPS
        if (occRatio > OCC_HIGH && atMaxZoom) cues += Cue.STEP_CLOSER
        if (occRatio < OCC_LOW && atMinZoom) cues += Cue.STEP_BACK

        // Region, bullseye and face yaw all assume an upright portrait frame, and detector boxes are
        // point-reflected in landscape holds (#179), so neither a direction nor HOLD can be trusted.
        if (holdDeg != 0) return cues

        // Aim toward the subject. Left/right are the operator's, facing the screen: image-right is
        // their right except for a front-camera frame that is not mirrored.
        val operatorDriftX = if (input.isFrontCamera && !input.frontFrameMirrored) -driftX else driftX
        if (abs(driftX) > DRIFT_TOL) cues += if (operatorDriftX > 0f) Cue.MOVE_RIGHT else Cue.MOVE_LEFT
        if (abs(driftY) > DRIFT_TOL) cues += if (driftY > 0f) Cue.TILT_DOWN else Cue.TILT_UP

        val yaw = input.face?.yawDeg
        if (yaw != null && abs(yaw) > YAW_PROFILE_DEG && input.target != FramingTarget.FULL_BODY) cues += Cue.FACING_AWAY
        return cues.ifEmpty { listOf(Cue.HOLD) }
    }
}
