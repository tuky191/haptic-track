package com.haptictrack.tracking

import android.graphics.RectF
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

/**
 * #187: scene-negative / roster collection must not pick up the locked subject's
 * own detection just because the frame-to-frame id chain broke.
 */
@RunWith(RobolectricTestRunner::class)
class LockExclusionTest {

    private val lockBox = RectF(0.40f, 0.30f, 0.60f, 0.80f)

    private fun det(id: Int, box: RectF, label: String = "person") =
        TrackedObject(id = id, boundingBox = box, label = label)

    private fun collected(dets: List<TrackedObject>, lockedId: Int?, lockedIsPerson: Boolean = true) =
        nonLockDetections(dets, lockedId, lockBox, lockedIsPerson).map { it.id }

    @Test
    fun `subject re-detected under a fresh id is not collected`() {
        // FTF id chain broke (empty detector frame): lock was id 7, the same
        // person now carries id 31. A second person stands well apart.
        val subject = det(31, RectF(0.41f, 0.31f, 0.61f, 0.79f))
        val bystander = det(32, RectF(0.05f, 0.30f, 0.25f, 0.80f))

        assertEquals(listOf(32), collected(listOf(subject, bystander), lockedId = 7))
    }

    @Test
    fun `detection carrying the locked id is excluded even when far from the box`() {
        val stale = det(7, RectF(0.80f, 0.10f, 0.95f, 0.40f))
        assertEquals(emptyList<Int>(), collected(listOf(stale), lockedId = 7))
    }

    @Test
    fun `partial detection of the subject under an inflated tracker box is not collected`() {
        // VT box has grown; the detector reports a tight box around the subject.
        // IoU is low (0.10) and the label flickered across the person gate, but
        // the box sits on the tracker's centre.
        val tight = det(40, RectF(0.46f, 0.50f, 0.54f, 0.62f), label = "teddy bear")
        assertTrue(computeIou(tight.boundingBox, lockBox) < 0.15f)
        assertEquals(emptyList<Int>(), collected(listOf(tight), lockedId = 7))
    }

    @Test
    fun `neighbour with slight overlap is still collected`() {
        // Person standing beside the subject: boxes overlap a little, IoU < 0.15,
        // and neither centre is on the tracker's centre.
        val neighbour = det(41, RectF(0.57f, 0.30f, 0.77f, 0.80f))
        assertTrue(computeIou(neighbour.boundingBox, lockBox) < 0.15f)
        assertEquals(listOf(41), collected(listOf(neighbour), lockedId = 7))
    }

    @Test
    fun `other-category object overlapping the edge of the subject is still collected`() {
        // A chair next to a locked person: IoU 0.19 would confirm a same-category
        // box but not a cross-category one.
        val chair = det(42, RectF(0.51f, 0.40f, 0.80f, 0.85f), label = "chair")
        val iou = computeIou(chair.boundingBox, lockBox)
        assertTrue(iou > 0.15f && iou < 0.4f)
        assertFalse(chair.boundingBox.contains(lockBox.centerX(), lockBox.centerY()))
        assertEquals(listOf(42), collected(listOf(chair), lockedId = 7))
    }

    @Test
    fun `same-category detection that confirms the tracker is treated as the subject`() {
        // IoU 0.19: this is the same test the tracker uses to accept a detection
        // as confirmation of the lock, so it cannot also be an impostor sample.
        val overlapping = det(43, RectF(0.51f, 0.40f, 0.80f, 0.85f))
        assertEquals(emptyList<Int>(), collected(listOf(overlapping), lockedId = 7))
    }
}
