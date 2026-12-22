package com.haptictrack.tracking

import android.graphics.RectF
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

/** #186: when may the visual tracker be re-initialised on a smaller detector box. */
@RunWith(RobolectricTestRunner::class)
class VtReseatTest {

    private fun area(b: RectF) = b.width() * b.height()

    private fun candidate(vtBox: RectF, detBox: RectF, referenceArea: Float) =
        isReseatCandidate(vtBox, detBox, referenceArea, minGrowth = 1.3f, minDisagreement = 1.3f)

    @Test
    fun `runaway tracker box with the tight detection inside it is a reseat candidate`() {
        // #110: chair locked at area 0.04; VT inflated to 3x; detector still
        // reports the tight chair box inside the inflated one.
        val vt = RectF(0.30f, 0.30f, 0.70f, 0.60f)
        val chair = RectF(0.42f, 0.38f, 0.62f, 0.58f)
        assertTrue(candidate(vt, chair, referenceArea = 0.04f))
    }

    @Test
    fun `optical zoom alone is not tracker growth`() {
        // Adult locked at area 0.06 at 1.0x; auto-zoom went to 2.0x so the adult
        // now legitimately fills 0.24. A child box sits inside the adult box.
        val adultVt = RectF(0.30f, 0.20f, 0.70f, 0.80f)
        val child = RectF(0.42f, 0.50f, 0.58f, 0.80f)
        assertEquals(0.24f, area(adultVt), 1e-4f)

        val staleReference = 0.06f
        val rebased = zoomRebasedArea(staleReference, zoomAtReference = 1.0f, zoomNow = 2.0f)
        assertEquals(0.24f, rebased, 1e-4f)

        assertFalse(candidate(adultVt, child, referenceArea = rebased))
    }

    @Test
    fun `zooming out shrinks the reference so real runaway is still seen`() {
        val rebased = zoomRebasedArea(0.20f, zoomAtReference = 2.0f, zoomNow = 1.0f)
        assertEquals(0.05f, rebased, 1e-5f)
    }

    @Test
    fun `unknown zoom leaves the reference untouched`() {
        assertEquals(0.06f, zoomRebasedArea(0.06f, zoomAtReference = 0f, zoomNow = 2f), 0f)
        assertEquals(0.06f, zoomRebasedArea(0.06f, zoomAtReference = 1f, zoomNow = 0f), 0f)
    }

    @Test
    fun `smaller neighbour overlapping the edge of a grown box is not a reseat candidate`() {
        // VT grew 2x (real growth). A smaller same-category box overlaps its
        // right edge with IoU > 0.15, so it "confirms" VT and is the smallest
        // match, but neither box holds the other's centre.
        val vt = RectF(0.30f, 0.30f, 0.60f, 0.70f)
        val neighbour = RectF(0.50f, 0.36f, 0.72f, 0.70f)
        assertTrue(computeIou(vt, neighbour) > VT_CONFIRM_IOU_SAME_CATEGORY)
        assertTrue(area(vt) / area(neighbour) > 1.3f)
        assertFalse(candidate(vt, neighbour, referenceArea = 0.06f))
    }

    @Test
    fun `detector agreeing with the tracker on size is not a reseat candidate`() {
        // Subject walked closer: VT and detector grew together.
        val vt = RectF(0.30f, 0.20f, 0.70f, 0.80f)
        val det = RectF(0.31f, 0.22f, 0.69f, 0.80f)
        assertFalse(candidate(vt, det, referenceArea = 0.06f))
    }

    @Test
    fun `no reference area means no reseat`() {
        val vt = RectF(0.30f, 0.30f, 0.70f, 0.60f)
        val det = RectF(0.42f, 0.38f, 0.62f, 0.58f)
        assertFalse(candidate(vt, det, referenceArea = 0f))
    }
}
