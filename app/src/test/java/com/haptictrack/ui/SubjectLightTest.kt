package com.haptictrack.ui

import android.graphics.RectF
import com.haptictrack.tracking.FramingInput
import com.haptictrack.tracking.FramingTarget
import com.haptictrack.tracking.GuidanceEngine
import com.haptictrack.tracking.TrackingStatus
import com.haptictrack.tracking.TrackingUiState
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

@RunWith(RobolectricTestRunner::class)
class SubjectLightTest {

    // --- strength ---

    @Test fun `strength zero produces no indicator of any kind`() {
        assertEquals(0f, scrimAlpha(0f), 0f)
        assertEquals(1f, lostSaturation(0f), 0f)
        assertEquals(0f, idleLiftAlpha(0f), 0f)
    }

    @Test fun `out of range strength is clamped, never amplified or inverted`() {
        assertEquals(scrimAlpha(1f), scrimAlpha(7f), 0f)
        assertEquals(0f, scrimAlpha(-3f), 0f)
        assertEquals(lostSaturation(1f), lostSaturation(7f), 0f)
        assertEquals(1f, lostSaturation(-3f), 0f)
        assertEquals(idleLiftAlpha(1f), idleLiftAlpha(7f), 0f)
        assertEquals(0f, idleLiftAlpha(-3f), 0f)
    }

    @Test fun `default strength stays subdued`() {
        // The owner's constraint: readable to the operator, not to an onlooker.
        val default = TrackingUiState().subjectLightStrength
        assertTrue(scrimAlpha(default) <= 0.10f)
        assertTrue(lostSaturation(default) >= 0.85f)
        assertTrue(scrimAlpha(1f) * (1f + DRIFT_EXTRA_DEPTH) <= 0.45f + 1e-6f)
    }

    @Test fun `idle lift is visible at any non-zero strength and grows with it`() {
        assertTrue(idleLiftAlpha(0.01f) >= 0.04f)
        assertTrue(idleLiftAlpha(1f) > idleLiftAlpha(0.2f))
        assertTrue(idleLiftAlpha(1f) <= 0.07f + 1e-6f)
    }

    // --- drift ---

    @Test fun `drift inside the dead zone shades nothing`() {
        // 0.04 of the frame = 0.08 in haptic drift units.
        assertEquals(0f, driftShade(0f), 0f)
        assertEquals(0f, driftShade(0.079f), 0f)
        assertEquals(0f, driftShade(-0.079f), 0f)
        assertTrue(driftShade(0.10f) > 0f)
    }

    @Test fun `drift shade saturates at full drift and never exceeds one`() {
        assertEquals(1f, driftShade(0.60f), 1e-5f)   // 0.30 of the frame
        assertEquals(1f, driftShade(1f), 0f)
        assertEquals(-1f, driftShade(-1f), 0f)
        assertEquals(0.5f, driftShade(0.34f), 1e-4f) // midway between dead zone and full
    }

    @Test fun `subject right of target deepens the left so the light is on the right`() {
        // Positive shade = low-coordinate (left/top) side deepens.
        assertTrue(driftShade(0.4f) > 0f)
        assertTrue(driftShade(-0.4f) < 0f)
    }

    @Test fun `mirrored picture flips the shaded side`() {
        // The overlay does not un-mirror anything: boxes and picture share one space, so a
        // front-camera (mirrored) scene is simply the box at 1-x. The light must follow it.
        fun shadeForCentre(cx: Float) = driftShade((cx - 0.5f) * 2f)
        assertEquals(-shadeForCentre(0.72f), shadeForCentre(1f - 0.72f), 1e-5f)
        assertTrue(shadeForCentre(0.72f) > 0f)
    }

    @Test fun `sign agrees with the drift GuidanceEngine hands to the haptics`() {
        fun assess(subject: RectF) = GuidanceEngine().assess(
            FramingInput(TrackingStatus.LOCKED, subject, null, 0f, 1f, 1f, 10f, FramingTarget.FULL_BODY, frameTimeMs = 0L)
        )
        // Subject in the left part of the picture -> right side deepens (negative shade).
        assertTrue(driftShade(assess(RectF(0.10f, 0.30f, 0.30f, 0.90f)).driftX) < 0f)
        // Subject in the right part -> left side deepens.
        assertTrue(driftShade(assess(RectF(0.70f, 0.30f, 0.90f, 0.90f)).driftX) > 0f)
        // Subject low in the picture (below the headroom bullseye) -> top deepens.
        assertTrue(driftShade(assess(RectF(0.40f, 0.70f, 0.60f, 1.00f)).driftY) > 0f)
    }

    // --- light region ---

    @Test fun `expanded box always sits inside the clear core`() {
        for ((w, h) in listOf(100f to 100f, 120f to 480f, 600f to 90f, 20f to 30f)) {
            val s = minOf(w, h)
            assertTrue(w * 1.08f / 2f <= lightRadius(w, s, 96f) * LIGHT_CLEAR_CORE + 1e-3f)
            assertTrue(h * 1.08f / 2f <= lightRadius(h, s, 96f) * LIGHT_CLEAR_CORE + 1e-3f)
        }
    }

    @Test fun `feather band is at least half the smaller side and never under the minimum`() {
        fun band(extent: Float, smaller: Float, min: Float) =
            lightRadius(extent, smaller, min) * (1f - LIGHT_CLEAR_CORE)
        assertTrue(band(400f, 400f, 96f) >= 200f - 1e-3f)
        assertTrue(band(1000f, 400f, 96f) >= 200f - 1e-3f)
        // Tiny box: the minimum feather wins, so the light never collapses to a dot.
        assertEquals(96f, band(10f, 10f, 96f), 1e-3f)
    }

    @Test fun `long axis gets a longer light than the short axis`() {
        assertTrue(lightRadius(600f, 150f, 96f) > lightRadius(150f, 150f, 96f))
    }
}
