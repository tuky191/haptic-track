package com.haptictrack.tracking

import android.graphics.RectF

/**
 * [area] of a box measured at [zoomAtReference], expressed at [zoomNow]: a
 * subject's normalized area scales with the square of the zoom ratio. Lets
 * "the tracker box grew" mean growth of the tracker, not of the zoom (#186).
 * Returns [area] unchanged when either zoom is unknown.
 */
internal fun zoomRebasedArea(area: Float, zoomAtReference: Float, zoomNow: Float): Float {
    if (zoomAtReference <= 0f || zoomNow <= 0f) return area
    val scale = zoomNow / zoomAtReference
    return area * scale * scale
}

/**
 * Geometric half of the detector-anchor reseat decision (#110, #186): the
 * tracker box has grown past [referenceArea] by [minGrowth], the detection is
 * smaller than the tracker box by [minDisagreement], and one box holds the
 * other's centre — i.e. the detection is a tighter box on the same spot, not a
 * smaller neighbour clipping the edge. Identity still has to be checked by
 * embedding before the tracker is re-initialised.
 */
internal fun isReseatCandidate(
    vtBox: RectF, detBox: RectF, referenceArea: Float, minGrowth: Float, minDisagreement: Float
): Boolean {
    val vtArea = vtBox.width() * vtBox.height()
    val detArea = detBox.width() * detBox.height()
    if (referenceArea <= 0f || detArea <= 0f) return false
    if (vtArea / referenceArea <= minGrowth || vtArea / detArea <= minDisagreement) return false
    return vtBox.contains(detBox.centerX(), detBox.centerY()) ||
        detBox.contains(vtBox.centerX(), vtBox.centerY())
}
