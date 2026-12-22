package com.haptictrack.tracking

import android.graphics.PointF
import android.graphics.RectF
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

@RunWith(RobolectricTestRunner::class)
class RotationRemapTest {

    // --- 0° (normal portrait) ---

    @Test
    fun `0 degrees returns unchanged coordinates`() {
        val result = unmapRotation(0.2f, 0.3f, 0.6f, 0.7f, 0)
        assertBoxEquals(RectF(0.2f, 0.3f, 0.6f, 0.7f), result)
    }

    // --- 180° (upside down) ---

    @Test
    fun `180 degrees flips both axes`() {
        val result = unmapRotation(0.2f, 0.3f, 0.6f, 0.7f, 180)
        assertBoxEquals(RectF(0.4f, 0.3f, 0.8f, 0.7f), result)
    }

    @Test
    fun `180 degrees center box stays centered`() {
        val result = unmapRotation(0.25f, 0.25f, 0.75f, 0.75f, 180)
        assertBoxEquals(RectF(0.25f, 0.25f, 0.75f, 0.75f), result)
    }

    @Test
    fun `180 degrees top-left becomes bottom-right`() {
        val result = unmapRotation(0.0f, 0.0f, 0.2f, 0.2f, 180)
        assertBoxEquals(RectF(0.8f, 0.8f, 1.0f, 1.0f), result)
    }

    // --- 90° (landscape right) ---

    @Test
    fun `90 degrees maps correctly`() {
        val result = unmapRotation(0.0f, 0.0f, 0.2f, 0.3f, 90)
        assertBoxEquals(RectF(0.0f, 0.8f, 0.3f, 1.0f), result)
    }

    @Test
    fun `90 degrees center box stays centered`() {
        val result = unmapRotation(0.25f, 0.25f, 0.75f, 0.75f, 90)
        assertBoxEquals(RectF(0.25f, 0.25f, 0.75f, 0.75f), result)
    }

    // --- 270° (landscape left) ---

    @Test
    fun `270 degrees maps correctly`() {
        val result = unmapRotation(0.0f, 0.0f, 0.2f, 0.3f, 270)
        assertBoxEquals(RectF(0.7f, 0.0f, 1.0f, 0.2f), result)
    }

    @Test
    fun `270 degrees center box stays centered`() {
        val result = unmapRotation(0.25f, 0.25f, 0.75f, 0.75f, 270)
        assertBoxEquals(RectF(0.25f, 0.25f, 0.75f, 0.75f), result)
    }

    // --- Round-trip: unmap then unmap inverse should return original ---

    @Test
    fun `180 round trip returns original`() {
        val orig = RectF(0.1f, 0.2f, 0.4f, 0.5f)
        val rotated = unmapRotation(orig.left, orig.top, orig.right, orig.bottom, 180)
        val back = unmapRotation(rotated.left, rotated.top, rotated.right, rotated.bottom, 180)
        assertBoxEquals(orig, back)
    }

    @Test
    fun `90 then 270 returns original`() {
        val orig = RectF(0.1f, 0.2f, 0.4f, 0.5f)
        val after90 = unmapRotation(orig.left, orig.top, orig.right, orig.bottom, 90)
        val back = unmapRotation(after90.left, after90.top, after90.right, after90.bottom, 270)
        assertBoxEquals(orig, back)
    }

    @Test
    fun `270 then 90 returns original`() {
        val orig = RectF(0.1f, 0.2f, 0.4f, 0.5f)
        val after270 = unmapRotation(orig.left, orig.top, orig.right, orig.bottom, 270)
        val back = unmapRotation(after270.left, after270.top, after270.right, after270.bottom, 90)
        assertBoxEquals(orig, back)
    }

    // --- Detector input rotation vs box unmapping ---

    @Test
    fun `detector box round-trips at 0 degrees`() = assertDetectorRoundTrip(0)

    @Test
    fun `detector box round-trips at 90 degrees`() = assertDetectorRoundTrip(90)

    @Test
    fun `detector box round-trips at 180 degrees`() = assertDetectorRoundTrip(180)

    @Test
    fun `detector box round-trips at 270 degrees`() = assertDetectorRoundTrip(270)

    @Test
    fun `world-up edge of the frame is at the top of the detector input`() {
        // OrientationEventListener: 90 = device's left side at the top, 270 = right side.
        val worldUpEdge = mapOf(
            0 to PointF(0.5f, 0f),
            90 to PointF(0f, 0.5f),
            180 to PointF(0.5f, 1f),
            270 to PointF(1f, 0.5f),
        )
        for ((rot, edge) in worldUpEdge) {
            val inDetector = toDetectorInput(RectF(edge.x, edge.y, edge.x, edge.y), rot)
            assertEquals("x at $rot", 0.5f, inDetector.left, 0.001f)
            assertEquals("y at $rot", 0f, inDetector.top, 0.001f)
        }
    }

    @Test
    fun `without unmapping VT box misaligns with detector at 90 degrees`() {
        // This test documents the bug: if VT coords are NOT unmapped,
        // they mismatch with unmapped detector coords → low IoU.
        val rawBox = RectF(0.1f, 0.2f, 0.4f, 0.6f)
        val detScreen = unmapRotation(rawBox.left, rawBox.top, rawBox.right, rawBox.bottom, 90)
        // VT raw coords used directly as screen coords (the bug)
        val vtNoUnmap = rawBox
        val iou = FrameToFrameTracker.computeIou(detScreen, vtNoUnmap)
        assertTrue("Without unmapping, IoU should be low (was $iou)", iou < 0.5f)
    }

    // --- mapToRotated / unmapPoint round-trip ---

    @Test
    fun `mapToRotated is inverse of unmapRotation at all rotations`() {
        val orig = RectF(0.15f, 0.25f, 0.6f, 0.8f)
        for (rot in listOf(0, 90, 180, 270)) {
            val unmapped = unmapRotation(orig.left, orig.top, orig.right, orig.bottom, rot)
            val remapped = mapToRotated(unmapped.left, unmapped.top, unmapped.right, unmapped.bottom, rot)
            assertBoxEquals(orig, remapped, "mapToRotated(unmapRotation(box, $rot), $rot) should return original")
        }
    }

    @Test
    fun `unmapPoint round-trip at all rotations`() {
        val x = 0.3f
        val y = 0.7f
        for (rot in listOf(0, 90, 180, 270)) {
            val unmapped = unmapPoint(x, y, rot)
            // Inverse of unmapPoint is mapToRotated applied to a point
            val remapped = mapToRotated(unmapped.x, unmapped.y, unmapped.x, unmapped.y, rot)
            assertEquals("x round-trip at $rot", x, remapped.left, 0.001f)
            assertEquals("y round-trip at $rot", y, remapped.top, 0.001f)
        }
    }

    // --- Helpers ---

    /** Where a normalized display-space box lands in the normalized detector input. */
    private fun toDetectorInput(box: RectF, rot: Int): RectF {
        val w = 480
        val h = 640
        val px = RectF(box.left * w, box.top * h, box.right * w, box.bottom * h)
        uprightMatrix(w, h, rot).mapRect(px)
        val outW = if (rot == 90 || rot == 270) h else w
        val outH = if (rot == 90 || rot == 270) w else h
        return RectF(px.left / outW, px.top / outH, px.right / outW, px.bottom / outH)
    }

    private fun assertDetectorRoundTrip(rot: Int) {
        val display = RectF(0.10f, 0.20f, 0.30f, 0.50f)
        val seen = toDetectorInput(display, rot)
        val back = unmapRotation(seen.left, seen.top, seen.right, seen.bottom, rot)
        assertBoxEquals(display, back, "rot=$rot detector saw $seen, unmapped to $back:")
    }

    private fun assertBoxEquals(expected: RectF, actual: RectF, message: String, tolerance: Float = 0.001f) {
        assertEquals("$message left", expected.left, actual.left, tolerance)
        assertEquals("$message top", expected.top, actual.top, tolerance)
        assertEquals("$message right", expected.right, actual.right, tolerance)
        assertEquals("$message bottom", expected.bottom, actual.bottom, tolerance)
    }

    private fun assertBoxEquals(expected: RectF, actual: RectF, tolerance: Float = 0.001f) {
        assertEquals("left", expected.left, actual.left, tolerance)
        assertEquals("top", expected.top, actual.top, tolerance)
        assertEquals("right", expected.right, actual.right, tolerance)
        assertEquals("bottom", expected.bottom, actual.bottom, tolerance)
    }
}
