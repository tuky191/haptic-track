package com.haptictrack.tracking

import android.graphics.RectF

/** Same-category IoU above which a detection counts as the visual tracker's object. */
internal const val VT_CONFIRM_IOU_SAME_CATEGORY = 0.15f
/** IoU above which a detection counts as the visual tracker's object regardless of label. */
internal const val VT_CONFIRM_IOU_ANY_CATEGORY = 0.4f

/** Whether a detection at [detBox] confirms a lock tracked at [lockBox]. */
internal fun confirmsLockBox(
    detBox: RectF, detIsPerson: Boolean, lockBox: RectF, lockedIsPerson: Boolean
): Boolean {
    val iou = computeIou(detBox, lockBox)
    return (detIsPerson == lockedIsPerson && iou > VT_CONFIRM_IOU_SAME_CATEGORY) ||
        iou > VT_CONFIRM_IOU_ANY_CATEGORY
}

/**
 * Detections that are safe to learn from as "not the lock" (scene negatives,
 * non-lock roster slots) — #187.
 *
 * The frame-to-frame id is not enough to exclude the subject: the id chain
 * breaks on any empty detector frame, after which the subject's own detection
 * carries a fresh id for the rest of the lock. So a detection is also excluded
 * when it sits on [lockBox]: it would confirm the tracker ([confirmsLockBox]),
 * or it covers the tracker's centre (a tight or mislabelled box of the subject
 * under an inflated tracker box). Losing a genuine neighbour's sample while it
 * overlaps the subject is cheap; storing the subject as its own impostor is not.
 */
internal fun nonLockDetections(
    detections: List<TrackedObject>, lockedId: Int?, lockBox: RectF, lockedIsPerson: Boolean
): List<TrackedObject> = detections.filter { det ->
    det.id != lockedId &&
        !confirmsLockBox(det.boundingBox, det.label == "person", lockBox, lockedIsPerson) &&
        !det.boundingBox.contains(lockBox.centerX(), lockBox.centerY())
}
