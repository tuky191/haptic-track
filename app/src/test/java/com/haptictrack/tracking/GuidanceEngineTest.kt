package com.haptictrack.tracking

import android.graphics.RectF
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

@RunWith(RobolectricTestRunner::class)
class GuidanceEngineTest {
    private val eng = GuidanceEngine()

    private fun input(
        subject: RectF? = RectF(0.40f, 0.30f, 0.60f, 0.90f),  // centered-ish full body, ~0.12 area
        face: FaceFraming? = null,
        roll: Float = 0f,
        zoom: Float = 2f,
        target: FramingTarget = FramingTarget.FULL_BODY,
        status: TrackingStatus = TrackingStatus.LOCKED,
        front: Boolean = false,
        frontMirrored: Boolean = true,
    ) = FramingInput(status, subject, face, roll, zoom, 1f, 10f, target, frameTimeMs = 0L,
        isFrontCamera = front, frontFrameMirrored = frontMirrored)

    // Full-body boxes 0.2 x 0.6; the bullseye for that height is (0.5, 0.48).
    private val leftOfBullseye = RectF(0.20f, 0.18f, 0.40f, 0.78f)
    private val rightOfBullseye = RectF(0.60f, 0.18f, 0.80f, 0.78f)
    private val aboveBullseye = RectF(0.40f, 0.02f, 0.60f, 0.62f)
    private val belowBullseye = RectF(0.40f, 0.38f, 0.60f, 0.98f)

    @Test fun `not locked yields NONE`() {
        assertEquals(Cue.NONE, eng.assess(input(status = TrackingStatus.SEARCHING)).cue)
    }
    @Test fun `tilted camera asks to level first`() {
        assertEquals(Cue.LEVEL, eng.assess(input(roll = 14f)).cue)
    }
    @Test fun `level cue is relative to the nearest 90 degree hold`() {
        val centered = RectF(0.35f, 0.18f, 0.65f, 0.78f)
        for (hold in listOf(0f, 90f, -90f, 180f, -180f)) {
            for (tilt in listOf(-7f, 0f, 7f)) {
                val cue = eng.assess(input(subject = centered, roll = hold + tilt)).cue
                assertTrue("hold=$hold tilt=$tilt gave $cue", cue != Cue.LEVEL)
            }
            for (tilt in listOf(-14f, 14f)) {
                assertEquals("hold=$hold tilt=$tilt", Cue.LEVEL,
                    eng.assess(input(subject = centered, roll = hold + tilt)).cue)
            }
        }
    }
    @Test fun `rotated holds stay silent on direction and never claim good framing`() {
        val centered = RectF(0.35f, 0.18f, 0.65f, 0.78f)
        for (hold in listOf(90f, -90f, 180f)) {
            for (box in listOf(centered, leftOfBullseye, rightOfBullseye, aboveBullseye, belowBullseye)) {
                assertEquals("hold=$hold box=$box", Cue.NONE, eng.assess(input(subject = box, roll = hold)).cue)
            }
        }
    }
    @Test fun `rotated holds still give distance cues`() {
        assertEquals(Cue.STEP_CLOSER, eng.assess(input(roll = 90f, zoom = 10f)).cue)
        assertEquals(Cue.STEP_BACK,
            eng.assess(input(subject = RectF(0.05f, 0.05f, 0.95f, 0.95f), roll = -90f, zoom = 1f)).cue)
    }
    @Test fun `rotated holds ignore face yaw`() {
        val face = FaceFraming(RectF(0.27f, 0.18f, 0.39f, 0.30f), yawDeg = 50f)
        val a = eng.assess(input(subject = RectF(0.20f, 0.10f, 0.50f, 1.0f), face = face,
            target = FramingTarget.FACE_HEAD, roll = 90f))
        assertEquals(Cue.NONE, a.cue)
    }
    @Test fun `all true cues are reported in priority order`() {
        // Tilted, small at max zoom, right of and below the bullseye.
        val a = eng.assess(input(subject = RectF(0.80f, 0.80f, 0.90f, 0.90f), roll = 14f, zoom = 10f))
        assertEquals(listOf(Cue.LEVEL, Cue.STEP_CLOSER, Cue.MOVE_RIGHT, Cue.TILT_DOWN), a.cues)
        assertEquals(Cue.LEVEL, a.cue)
    }
    @Test fun `HOLD is only reported alone`() {
        assertEquals(listOf(Cue.HOLD), eng.assess(input(subject = RectF(0.35f, 0.18f, 0.65f, 0.78f))).cues)
    }
    @Test fun `front camera with a single zoom step still speaks drift for a small subject`() {
        val e = GuidanceEngine()
        val cues = e.assess(FramingInput(TrackingStatus.LOCKED, leftOfBullseye, null, 0f, 1f, 1f, 1f,
            FramingTarget.FULL_BODY, frameTimeMs = 0L, isFrontCamera = true)).cues
        assertEquals(Cue.STEP_CLOSER, e.throttle(cues, 0L))
        assertEquals(Cue.MOVE_LEFT, e.throttle(cues, GuidanceEngine.MIN_GAP_MS))
    }
    @Test fun `rear camera aims toward the subject`() {
        assertEquals(Cue.MOVE_LEFT, eng.assess(input(subject = leftOfBullseye)).cue)
        assertEquals(Cue.MOVE_RIGHT, eng.assess(input(subject = rightOfBullseye)).cue)
        assertEquals(Cue.TILT_UP, eng.assess(input(subject = aboveBullseye)).cue)
        assertEquals(Cue.TILT_DOWN, eng.assess(input(subject = belowBullseye)).cue)
    }
    @Test fun `mirrored front camera aims toward the subject as seen on screen`() {
        assertEquals(Cue.MOVE_LEFT, eng.assess(input(subject = leftOfBullseye, front = true)).cue)
        assertEquals(Cue.MOVE_RIGHT, eng.assess(input(subject = rightOfBullseye, front = true)).cue)
        assertEquals(Cue.TILT_UP, eng.assess(input(subject = aboveBullseye, front = true)).cue)
        assertEquals(Cue.TILT_DOWN, eng.assess(input(subject = belowBullseye, front = true)).cue)
    }
    @Test fun `unmirrored front camera swaps only the horizontal cues`() {
        fun cue(box: RectF) = eng.assess(input(subject = box, front = true, frontMirrored = false)).cue
        assertEquals(Cue.MOVE_RIGHT, cue(leftOfBullseye))
        assertEquals(Cue.MOVE_LEFT, cue(rightOfBullseye))
        assertEquals(Cue.TILT_UP, cue(aboveBullseye))
        assertEquals(Cue.TILT_DOWN, cue(belowBullseye))
    }
    @Test fun `haptic drift stays image-space on every lens`() {
        for ((front, mirrored) in listOf(false to true, true to true, true to false)) {
            fun assess(box: RectF) = eng.assess(input(subject = box, front = front, frontMirrored = mirrored))
            assertEquals(-0.4f, assess(leftOfBullseye).driftX, 0.001f)
            assertEquals(0.4f, assess(belowBullseye).driftY, 0.001f)
        }
    }
    @Test fun `frontal full-body bullseye is centered horizontally`() {
        assertEquals(0.5f, eng.assess(input()).bullseye.x, 0.001f)
    }
    @Test fun `facing right shifts bullseye to the left third for lead room`() {
        val face = FaceFraming(RectF(0.45f, 0.30f, 0.55f, 0.42f), yawDeg = 45f)
        val a = eng.assess(input(face = face, target = FramingTarget.UPPER_BODY))
        assertTrue("bullseye on left third", a.bullseye.x < 0.45f)
    }
    @Test fun `well-framed subject holds`() {
        // Full body, no face -> bullseye (0.5, 0.18+h/2); subject top=0.18, centered x=0.5 -> drift 0.
        // zoom=2 is off both rails so the (too-small) occupancy doesn't surface STEP_CLOSER.
        val a = eng.assess(input(subject = RectF(0.35f, 0.18f, 0.65f, 0.78f)))
        assertEquals(Cue.HOLD, a.cue)
        assertTrue(a.satisfied)
    }
    @Test fun `too small at max zoom says step closer`() {
        val a = eng.assess(input(subject = RectF(0.45f, 0.45f, 0.55f, 0.55f), zoom = 10f))
        assertEquals(Cue.STEP_CLOSER, a.cue)
    }
    @Test fun `too large at min zoom says step back`() {
        val a = eng.assess(input(subject = RectF(0.05f, 0.05f, 0.95f, 0.95f), zoom = 1f))
        assertEquals(Cue.STEP_BACK, a.cue)
    }
    @Test fun `face target with profile face says facing away`() {
        // Face region sits ON its bullseye (yaw>0 -> left third x=0.33; top=0.18 -> driftY=0) so
        // level/drift/zoom cues don't pre-empt and FACING_AWAY is the surfaced cue.
        val face = FaceFraming(RectF(0.27f, 0.18f, 0.39f, 0.30f), yawDeg = 50f)
        val a = eng.assess(input(subject = RectF(0.20f, 0.10f, 0.50f, 1.0f), face = face, target = FramingTarget.FACE_HEAD))
        assertEquals(Cue.FACING_AWAY, a.cue)
    }
}
