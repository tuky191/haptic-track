package com.haptictrack.ui

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sign

// Subject light: the picture is the tracking indicator. The scene falls back slightly around the
// locked subject; nothing is drawn on the subject. Everything scales with one strength in [0,1],
// and strength 0 draws nothing. Pure maths only — drawing lives in CameraScreen's TrackingOverlay.

private const val MAX_SCRIM_ALPHA = 0.30f
private const val MAX_DESATURATION = 0.45f
private const val IDLE_LIFT_MIN_ALPHA = 0.04f
private const val IDLE_LIFT_MAX_ALPHA = 0.07f

/** Extra scrim depth (relative to the base scrim) on the side to pan away from, at full drift. */
const val DRIFT_EXTRA_DEPTH = 0.5f
/** Drift is ignored below this fraction of the frame, and saturates at [DRIFT_FULL]. */
private const val DRIFT_DEAD_ZONE = 0.04f
private const val DRIFT_FULL = 0.30f
/** Drift values (as sent to the haptics) span [-1,1] across the frame: 2 units per frame. */
private const val DRIFT_UNITS_PER_FRAME = 2f

/** Tracked box is grown by this before the light is fitted around it. */
private const val BOX_EXPAND = 1.08f
/** Feather band as a fraction of the box's smaller side. */
private const val FEATHER_FRACTION = 0.5f
/**
 * Fraction of the light's radius that is fully clear; the scrim eases in from here to radius 1.
 * The gradient shader in the overlay is built from this, so maths and drawing cannot disagree.
 */
const val LIGHT_CLEAR_CORE = 0.6f

/** Scrim alpha over the scene around a locked subject. */
fun scrimAlpha(strength: Float): Float = MAX_SCRIM_ALPHA * strength.coerceIn(0f, 1f)

/** Viewfinder colour saturation while the subject is lost (1 = untouched). */
fun lostSaturation(strength: Float): Float = 1f - MAX_DESATURATION * strength.coerceIn(0f, 1f)

/** Alpha of the white lift over a tappable detection when idle. Zero only at strength 0. */
fun idleLiftAlpha(strength: Float): Float {
    val s = strength.coerceIn(0f, 1f)
    return if (s <= 0f) 0f else IDLE_LIFT_MIN_ALPHA + (IDLE_LIFT_MAX_ALPHA - IDLE_LIFT_MIN_ALPHA) * s
}

/**
 * Signed shade for one axis from the drift the haptics receive (subject centre minus framing
 * target, [-1,1] across the frame, +x right / +y down in the displayed picture).
 *
 * The magnitude is 0 inside the dead zone and 1 at full drift. The sign names the side that gets
 * deeper: positive = the low-coordinate side (left / top), negative = the high side (right /
 * bottom). The subject is always on the opposite, lighter side, so the operator pans toward the
 * light.
 */
fun driftShade(drift: Float): Float {
    val fraction = abs(drift) / DRIFT_UNITS_PER_FRAME
    val amount = ((fraction - DRIFT_DEAD_ZONE) / (DRIFT_FULL - DRIFT_DEAD_ZONE)).coerceIn(0f, 1f)
    return amount * sign(drift)
}

/**
 * Radius of the light along one axis, in pixels, for a box of [boxExtent] along that axis whose
 * smaller side is [boxSmallerSide]. Sized so that the expanded box sits inside the fully clear
 * core and the eased band is at least the feather width — whichever needs the larger radius.
 */
fun lightRadius(boxExtent: Float, boxSmallerSide: Float, minFeatherPx: Float): Float {
    val half = boxExtent * BOX_EXPAND / 2f
    val feather = max(boxSmallerSide * FEATHER_FRACTION, minFeatherPx)
    return max(half / LIGHT_CLEAR_CORE, feather / (1f - LIGHT_CLEAR_CORE))
}
