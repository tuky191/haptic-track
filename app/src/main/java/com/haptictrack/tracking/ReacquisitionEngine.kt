package com.haptictrack.tracking

import android.graphics.RectF
import android.util.Log
import kotlin.math.exp

/**
 * Pure logic for re-acquiring a lost tracking target.
 *
 * When the locked object's tracking ID disappears, this engine scores visible
 * candidates against the last-known appearance to find the most likely match.
 *
 * Key design: position weight decays over time because a handheld camera moves.
 * After many lost frames, label + size dominate the score since the object will
 * reappear at a completely different screen position.
 *
 * All decisions are logged to Android logcat under tag "Reacq" for debugging.
 */
class ReacquisitionEngine(
    val maxFramesLost: Int = 450,
    val initialPositionThreshold: Float = 0.25f,
    val maxPositionThreshold: Float = 1.5f,
    val sizeRatioThreshold: Float = 2.0f,
    val minScoreThreshold: Float = 0.45f,
    val positionDecayFrames: Int = 30,
    /** Optional session logger — writes to both logcat and session log file. */
    var sessionLogger: ((String) -> Unit)? = null,
    /**
     * Pre-computed background-scene MobileNetV3 embeddings used at lock time
     * to (a) cold-start the [OnlineClassifier] and (b) derive a per-lock
     * adaptive embedding floor. Empty list = use static floors (#67 PR1).
     * Loaded by [FrozenNegatives] from `assets/frozen_negatives_mnv3.bin`.
     */
    private val frozenNegativesMobileNet: List<FloatArray> = emptyList(),
    /** Pre-computed background OSNet embeddings; same role for the person-reId path. */
    private val frozenNegativesOsnet: List<FloatArray> = emptyList()
) {

    companion object {
        private const val TAG = "Reacq"
        /** Raw-cosine fallback used by [overridePasses] when z-score is unavailable
         *  (no live or frozen cohort). In production the frozen offline pool
         *  (~1500 entries) is loaded via [create], so this fallback is only ever
         *  hit by unit tests with direct construction. The category gate is hard
         *  (#102 follow-up); this constant only feeds the geometric and
         *  tentative-confirmation override paths. See
         *  [Z_GEOMETRIC_OVERRIDE_THRESHOLD] / [Z_TENTATIVE_BYPASS_THRESHOLD] for
         *  the calibrated counterparts. */
        const val APPEARANCE_OVERRIDE_THRESHOLD = 0.7f
        /** Raw-cosine fallback for the position/size hard-filter bypass when z-score
         *  is unavailable. See [Z_GEOMETRIC_OVERRIDE_THRESHOLD] for the calibrated path. */
        const val GEOMETRIC_OVERRIDE_THRESHOLD = 0.55f
        /** Raw-cosine fallback for tentative-confirmation bypass when z-score is
         *  unavailable. See [Z_TENTATIVE_BYPASS_THRESHOLD] for the calibrated path. */
        const val TENTATIVE_BYPASS_THRESHOLD = 0.65f

        // Phase 3 (#102): calibrated z-score thresholds. Phase 2 measurements on
        // device showed same-person reacquires score z ≥ 1.5 reliably while
        // wrong-person reacquires cluster in [-0.5, +1.0]. Thresholds picked
        // from that distribution:
        /** Z-score above this bypasses position/size hard filters. Position rejection
         *  is about camera movement, not identity confusion — z ≥ 1 is enough to say
         *  "same object, just moved." */
        const val Z_GEOMETRIC_OVERRIDE_THRESHOLD = 1.0f
        /** Z-score above this bypasses tentative-confirmation. Skipping multi-frame
         *  consistency requires same-person-tier confidence (z ≥ 1.5). */
        const val Z_TENTATIVE_BYPASS_THRESHOLD = 1.5f
        /** Floor on impostor σ when computing z-scores. A homogeneous cohort can
         *  collapse σ → 0 which inflates z arbitrarily (man_desk hit z=9.34 in
         *  Phase 2). Cap σ at this floor so the override decision can't be
         *  driven by a degenerate cohort. */
        const val Z_SIGMA_FLOOR = 0.05f

        // --- Phase 4 (#102): scoring-level z-norm constants ---
        /** Sigmoid midpoint when mapping a z-score into [0,1] for the cascade
         *  scoring formula. Phase 2 calibration on real reacquires showed:
         *  same-person z ≥ +1.5, wrong-person z ≤ +0.85. The clean separator
         *  is z ≈ +1.0, so map z=1.0 → output 0.5 (the sigmoid midpoint). */
        const val Z_SCORE_MIDPOINT = 1.0f
        /** Sigmoid steepness. With scale=1, z=0 → 0.27, z=1 → 0.5, z=2 → 0.73,
         *  z=3 → 0.88. That keeps the calibration band (-1..+3) inside the
         *  steep middle of the sigmoid where the score actually moves with
         *  the z-score. Higher scale = sharper boundary; lower = more lenient. */
        const val Z_SCORE_SCALE = 1.0f
        /** Minimum embedding similarity to consider a candidate at all.
         *  If the primary embedder says the candidate is a different object (sim < this),
         *  no amount of re-ID, attributes, or color can rescue it. */
        const val MIN_EMBEDDING_SIMILARITY = 0.15f
        /** Floor for OSNet (person re-ID) cosine similarity when gating person candidates.
         *  OSNet on Market-1501 produces same-person sim typically in [0.5, 0.85] and
         *  different-person sim in [0.2, 0.4]. 0.45 sits in the gap. Tuned from a live
         *  capture where same-person reId hit 0.836 while MobileNetV3 sim was 0.558. */
        const val PERSON_REID_FLOOR = 0.45f
        /** Face embedding (MobileFaceNet, ArcFace-style) cosine floor for person identity.
         *  Same-person face sim typically >= 0.5; different-person face sim typically
         *  <= 0.3. 0.4 sits in the gap. When both lock and candidate have face
         *  embeddings, face VETOES OSNet — even a high reId sim gets rejected if face
         *  says different. Catches the case where OSNet's whole-body sim sits in
         *  the wrong-person 0.55-0.70 band but face cleanly separates identity.
         *  Filed as #83. */
        const val FACE_FLOOR = 0.40f
        /** Maximum embeddings to keep in gallery. */
        const val MAX_GALLERY_SIZE = 12
        /** Maximum negative examples to store. */
        const val MAX_NEGATIVE_EXAMPLES = 10
        /** Max paired (face, body) memory entries from non-lock persons observed
         *  during VT-confirmed tracking. Used asymmetrically for #83 phase 2. */
        const val MAX_SCENE_FACE_PAIRS = 16
        /** Floor for face cosine similarity to a stored scene-other to count as
         *  "I recognize this face from earlier — it's not the lock." Above this
         *  AND lock-face match below → veto. Same band as FACE_FLOOR but for
         *  the OTHER side of the comparison. */
        const val SCENE_FACE_MATCH_FLOOR = 0.40f
        /** Margin by which the scene-face match must beat the lock-face match
         *  before the face veto fires. Without a margin a candidate whose face
         *  scores 0.42 against the scene memory and 0.41 against the lock would
         *  be rejected — that's measurement noise, not a real identity signal.
         *  0.05f is roughly the stddev of MobileFaceNet scores on near-duplicate
         *  crops in our captures. */
        const val SCENE_FACE_VETO_MARGIN = 0.05f
        /** Margin by which a candidate's body must match a stored scene-other
         *  better than it matches the lock for the body-only veto path to fire.
         *  Without a margin we'd reject any candidate that's slightly closer to
         *  any stored other than to the lock — too aggressive on borderline
         *  same-person frames. */
        const val SCENE_BODY_VETO_MARGIN = 0.10f
        /** Roster open-set rejection floor (#108): non-lock match score must
         *  exceed this *and* beat lock score by [ROSTER_REJECT_MARGIN] to fire.
         *  Set to face-merge threshold so the non-lock match must at least
         *  pass the same evidence bar we use to fuse observations into a slot. */
        const val ROSTER_REJECT_FLOOR = 0.55f
        /** Margin by which the best non-lock roster match must exceed the lock
         *  match before the open-set rejection fires. Same band as the older
         *  SCENE_FACE/BODY_VETO_MARGINs but applied uniformly across modalities. */
        const val ROSTER_REJECT_MARGIN = 0.07f
        /**
         * Max frozen negatives used for OnlineClassifier cold-start at lock time.
         * The full frozen-negatives asset (~1500) is used for adaptive-floor
         * statistics (mean+0.5σ benefits from larger sample). For classifier
         * training we deliberately subsample — a 5-positive vs 1500-negative
         * imbalance (300:1) lets the gradient be dominated by negatives, and
         * with `gradB / n` normalization the positive class gets undertrained.
         * 100 negatives keeps the imbalance to 20:1, which the existing L2
         * regularization handles. Also bounds train time at lock to ~10ms.
         * (#183: the 20:1 imbalance still pinned the output at the class prior;
         * [OnlineClassifier.train] now uses a class-balanced loss.)
         * Reviewer flag #3 on PR #79.
         */
        const val CLASSIFIER_COLD_START_NEGATIVES = 100
        /**
         * Tentative bypass decision table:
         * | Condition                          | Bypass tentative? | Rationale                    |
         * |------------------------------------|-------------------|------------------------------|
         * | sim >= 0.7 (APPEARANCE_OVERRIDE)   | YES               | Clearly same object          |
         * | classifier P >= 0.8                | YES               | Learned boundary says yes    |
         * | classifier not trained, sim >= 0.55| YES               | Fallback to geometric level  |
         * | classifier trained, P < 0.8        | NO                | Uncertain — require 3 frames |
         * | sim < 0.55                         | NO                | Weak match — require 3 frames|
         *
         * `sim` is the similarity the cascade gated the candidate on: OSNet for a
         * person candidate with OSNet on both sides, MobileNetV3 otherwise. The
         * classifier rows apply to the MobileNetV3 path only (#205).
         */

        /** Consecutive frames the same detection must win before committing (DeepSORT-style). */
        const val TENTATIVE_MIN_FRAMES = 3
        /** IoU threshold to consider a detection "the same" across consecutive frames. */
        const val TENTATIVE_IOU_THRESHOLD = 0.3f
        /** Lowe's ratio test: reject when rivalSim / winnerSim exceeds this (SIFT-style).
         *  Both sims are on the same identity signal — see the test in [findBestCandidate]. */
        const val RATIO_TEST_THRESHOLD = 0.85f

        // --- Gallery accumulator floor (#110) ---
        /** Default accumulator floor when no lock-time augmentations are
         *  available (legacy single-embedding lock path). Matches the prior
         *  fixed 0.5 gate so behavior is unchanged for that case. */
        const val LOCK_SELF_FLOOR_DEFAULT = 0.5f
        /** Scale applied to the gallery's MIN pairwise self-recall before
         *  clamping. The MIN represents the gallery's "weakest internal pair"
         *  — for chair augmentations, upright-vs-rot180 (different MNV3
         *  feature space) lands here. A live crop sim above this threshold is
         *  at least as similar to the lock identity as the gallery's own
         *  most-divergent pair. 0.7 leaves a small margin below that band. */
        const val LOCK_SELF_FLOOR_SCALE = 0.7f
        /** Hard lower bound on the accumulator floor. Below this, the gate is
         *  no longer discriminating real same-object crops from random scene
         *  noise — generic MNV3 cross-class sim hits ~0.20 in our captures. */
        const val LOCK_SELF_FLOOR_MIN = 0.25f
        /** Hard upper bound on the accumulator floor. The prior fixed 0.5 was
         *  too tight for non-person classes (chair's live-vs-gallery band sits
         *  at 0.30-0.50). Person/OSNet live sim is 0.6+ so any cap in [0.40,
         *  0.50] is effectively a no-op for legitimate person tracking — both
         *  are well below the live band. We pick 0.40 (slightly looser than
         *  the prior 0.5) so generic classes whose self-recall lands just
         *  above 0.50 (~0.55-0.65) get a usable floor in [0.35, 0.40] rather
         *  than being clamped to the prior 0.5 again.
         *
         *  Practical impact for person path: a drifted person VT crop at
         *  lockSim=0.45 would now admit where it was rejected pre-PR. In
         *  practice this only happens when VT has substantially mistracked,
         *  and the same crop will trip the centroidSim<0.92 condition or
         *  the existing geometric/category gates downstream. */
        const val LOCK_SELF_FLOOR_MAX = 0.40f
        /** [TEMPLATE_SIM_LOW] (drift-suspicion threshold) is derived from the
         *  per-lock floor. Below this fraction of lockSelfFloor → counter
         *  increments → 3 in a row kills VT. Static 0.4 was killing legitimate
         *  chair tracking whose live band is 0.30-0.50. */
        const val TEMPLATE_SIM_LOW_RATIO = 0.75f

        /** MobileNetV3-Large embedding dimension for frozen-negatives asset validation. */
        const val MOBILENET_EMBED_DIM = 1280
        /** OSNet x1.0 embedding dimension for frozen-negatives asset validation. */
        const val OSNET_EMBED_DIM = 512

        /**
         * Production factory that loads the bundled frozen-negatives assets.
         * Tests should use the default constructor (no negatives → static floors).
         */
        fun create(context: android.content.Context): ReacquisitionEngine {
            val mnv3 = FrozenNegatives.load(context, "frozen_negatives_mnv3.bin", MOBILENET_EMBED_DIM)
            val osnet = FrozenNegatives.load(context, "frozen_negatives_osnet.bin", OSNET_EMBED_DIM)
            return ReacquisitionEngine(
                frozenNegativesMobileNet = mnv3,
                frozenNegativesOsnet = osnet
            )
        }
    }

    var lockedId: Int? = null
        private set
    var lockedLabel: String? = null
        private set
    /** Original COCO label before enrichment — kept for logging/display. */
    var lockedCocoLabel: String? = null
        private set
    /** Binary category gate: person vs not-person. Replaces per-label matching. */
    var lockedIsPerson: Boolean = false
        private set
    /** Gallery of reference embeddings — augmented at lock time, accumulated during tracking. */
    private var _embeddingGallery: MutableList<FloatArray> = mutableListOf()
    val embeddingGallery: List<FloatArray> get() = _embeddingGallery

    /** Convenience: true if we have any reference embeddings. */
    val hasEmbeddings: Boolean get() = _embeddingGallery.isNotEmpty()

    /** Adaptive floor for the gallery accumulator (#110). At lock time we
     *  measure how well the lock-time augmentations recall each other and
     *  scale that down for live-crop noise tolerance. The accumulator gate
     *  in ObjectTracker compares an incoming VT-confirmed crop's lockSim
     *  against this floor: above → admit to gallery, below → reject.
     *
     *  Why adaptive: a fixed 0.5 floor (the prior behavior, #103) cuts
     *  through the same-object cosine band of generic-MNV3 classes (chair,
     *  bowl, etc.) whose live-vs-gallery sim sits at 0.3-0.5 even on the
     *  same pose. The gallery never grew past the initial 5 augmentations,
     *  reacquire candidates scored below the embedding floor, tracking
     *  rate fell from 76% to 25-42%. Person/OSNet sits at 0.6-0.85 so the
     *  prior 0.5 floor was effectively a no-op there; the adaptive floor
     *  caps at [LOCK_SELF_FLOOR_MAX] = 0.40 which is also well below 0.6
     *  — practical behavior unchanged for legitimate person tracking. */
    var lockSelfFloor: Float = LOCK_SELF_FLOOR_DEFAULT
        private set
    /** Centroid (L2-normalized mean) of the gallery — stable identity representation. */
    private var _embeddingCentroid: FloatArray? = null
    private fun recomputeCentroid() {
        _embeddingCentroid = computeCentroid(_embeddingGallery)
        recomputeMinGallerySim()
    }

    /** Cosine similarity between a candidate and the gallery centroid. */
    fun centroidSimilarity(candidate: FloatArray): Float {
        val centroid = _embeddingCentroid ?: return 0f
        return cosineSimilarity(candidate, centroid)
    }

    /** Minimum pairwise sim within gallery — drives adaptive embedding floor. */
    private var _minGallerySim: Float = 1f
    private fun recomputeMinGallerySim() { _minGallerySim = minPairwiseSimilarity(_embeddingGallery) }

    /**
     * Per-lock adaptive embedding floors derived from the gallery → frozen-negatives
     * similarity distribution at lock time. Replaces the static [MIN_EMBEDDING_SIMILARITY]
     * and [PERSON_REID_FLOOR] when frozen negatives are loaded. Null when no asset is
     * available — the engine then falls back to the static floors.
     */
    private var _adaptiveMobileNetFloor: Float? = null
    private var _adaptiveOsnetFloor: Float? = null

    /**
     * Live impostor stats per modality (#102 Phase 1 + Phase 3).
     * Computed lazily from the *live* gallery × *live* scene-negative cohort.
     *
     * Phase 1: exposed z-scores in [scoreCandidate]'s log line for calibration.
     * Phase 3: drives embedding override gates via [overridePasses]
     * (label/geometric/tentative-bypass). Raw-cosine thresholds remain as the
     * fallback when stats are unavailable (cohort below [MIN_COHORT_FOR_ZNORM]).
     *
     * Invalidated (set to dirty) on lock, addEmbedding, addSceneNegative,
     * addScenePersonPair, addFaceEmbedding. Recomputed on next read.
     */
    private var _mnv3LiveStats: ImpostorStats? = null
    private var _osnetLiveStats: ImpostorStats? = null
    private var _faceLiveStats: ImpostorStats? = null
    private var _liveStatsDirty: Boolean = true

    /** Min cohort size for trustworthy z-norm stats. Below this, [znMnv3Sim] etc. return null. */
    private val MIN_COHORT_FOR_ZNORM = 5

    /** Online classifier trained from gallery (positives) + scene negatives. */
    private val _classifier = OnlineClassifier()
    val classifierTrained: Boolean get() {
        refreshClassifierIfStale()
        return _classifier.isTrained
    }

    /** Frozen negatives the classifier was cold-started with at lock. Kept so
     *  every retrain sees them next to the live scene negatives (#183). */
    private var _coldStartNegatives: List<FloatArray> = emptyList()

    /** Set whenever the gallery or the live negatives change; cleared by
     *  [refreshClassifierIfStale].
     *
     *  #183: the old trigger compared list SIZES against the sizes at the last
     *  train. Two ways that never fired: (1) the cold start recorded its 100
     *  frozen negatives as "last trained", so gallery (≤12) + live negatives
     *  (≤10) could never exceed it; (2) both lists are capped FIFOs, so once
     *  full their contents keep changing while their sizes don't. A dirty flag
     *  tracks content changes instead. */
    private var _classifierDirty = false

    /** Retrain on gallery vs (live scene negatives + cold-start frozen sample)
     *  if either changed since the last train. Lazy on purpose: the classifier
     *  is only read while searching, and gallery/negatives only change during
     *  confirmed tracking, so this costs one train per loss instead of one
     *  per accumulated example on the tracking hot path. */
    private fun refreshClassifierIfStale() {
        if (!_classifierDirty) return
        _classifierDirty = false
        val negatives = _negativeExamples + _coldStartNegatives
        _classifier.train(_embeddingGallery, negatives)
        if (_classifier.isTrained) {
            Log.d(TAG, "Classifier retrained: ${_embeddingGallery.size} positives, " +
                "${_negativeExamples.size} live + ${_coldStartNegatives.size} frozen negatives")
        }
    }

    /** Classifier prediction for a candidate embedding. Returns [0, 1]. */
    fun classifierScore(candidate: FloatArray): Float {
        refreshClassifierIfStale()
        return _classifier.predict(candidate)
    }

    /** Embeddings of rejected candidates — sharpens identity boundary. */
    private val _negativeExamples = mutableListOf<FloatArray>()
    /** Cached negative centroid — recomputed on change, same pattern as positive centroid. */
    private var _negativeCentroid: FloatArray? = null

    private fun addNegativeExample(embedding: FloatArray) {
        if (_negativeExamples.size >= MAX_NEGATIVE_EXAMPLES) _negativeExamples.removeAt(0)
        _negativeExamples.add(embedding.copyOf())
        _negativeCentroid = computeCentroid(_negativeExamples)
        _liveStatsDirty = true
        _classifierDirty = true
    }

    // ---------------------------------------------------------------------
    // Live impostor stats / Z-norm (#102 Phase 1)
    // ---------------------------------------------------------------------

    private fun recomputeLiveStatsIfNeeded() {
        if (!_liveStatsDirty) return
        // Z-norm requires the impostor cohort to match the test-time
        // distribution. Live scene negatives DO — they're embeddings of
        // other detections seen in the same scene/lighting/pose space as
        // the locked subject. The frozen offline pool (frozenNegativesMobileNet
        // / frozenNegativesOsnet) was tried as a cold-start backfill in
        // Phase 3, but on real scenarios the frozen pool's mean was so far
        // below the test-time impostor mean that z-scores inflated to
        // useless levels (clearly-wrong wife reacquires at znOsnet=3.06,
        // chair correct-reacq at znMnv3=8.5 — both off the calibration
        // we did in Phase 2 with live-only cohort).
        //
        // Keeping the cohort live-only means short-lock scenarios produce
        // no z-score, falling back to raw cosine in the override gate.
        // The cold-start gap (kid_to_wife_panning) is a separate problem
        // the override-only Phase 3 doesn't address — needs scoring-level
        // changes or a session-aware impostor pool, both deferred to Phase 4.
        _mnv3LiveStats = if (_negativeExamples.size >= MIN_COHORT_FOR_ZNORM) {
            computeImpostorStats(_embeddingGallery, _negativeExamples)?.withSigmaFloor()
        } else null

        val osnetCohort = _roster.allNonLockBodies()
        _osnetLiveStats = if (osnetCohort.size >= MIN_COHORT_FOR_ZNORM) {
            computeImpostorStats(lockedReIdEmbedding, osnetCohort)?.withSigmaFloor()
        } else null

        val faceCohort = _roster.allNonLockFaces()
        _faceLiveStats = if (faceCohort.size >= MIN_COHORT_FOR_ZNORM) {
            computeImpostorStats(lockedFaceEmbedding, faceCohort)?.withSigmaFloor()
        } else null
        _liveStatsDirty = false
    }

    /** Apply [Z_SIGMA_FLOOR] so a homogeneous cohort can't inflate z-scores
     *  arbitrarily — see man_desk z=9.34 in #102 Phase 2 measurements. */
    private fun ImpostorStats.withSigmaFloor(): ImpostorStats =
        if (std < Z_SIGMA_FLOOR) ImpostorStats(mean, Z_SIGMA_FLOOR, n) else this

    /**
     * Z-normalized MNV3 similarity for [candidate]: how many σ above the live
     * impostor distribution does this candidate's best-gallery match sit?
     * Returns null when the cohort is below [MIN_COHORT_FOR_ZNORM] or the
     * gallery is empty. Phase 3 (#102): the value drives the embedding
     * override gates via [overridePasses] when available; raw cosine is the
     * fallback path.
     */
    fun znMnv3Sim(candidate: FloatArray): Float? {
        recomputeLiveStatsIfNeeded()
        val stats = _mnv3LiveStats ?: return null
        if (_embeddingGallery.isEmpty()) return null
        // stats.std is already clamped to Z_SIGMA_FLOOR by withSigmaFloor()
        // in recomputeLiveStatsIfNeeded — no extra divide-by-zero guard needed.
        val raw = bestGallerySimilarity(candidate, _embeddingGallery)
        return (raw - stats.mean) / stats.std
    }

    /** Z-normalized OSNet similarity. Null when cohort < [MIN_COHORT_FOR_ZNORM]
     *  or no locked OSNet anchor. Used by [overridePasses] for the person path. */
    fun znOsnetSim(candidate: FloatArray): Float? {
        recomputeLiveStatsIfNeeded()
        val stats = _osnetLiveStats ?: return null
        val anchor = lockedReIdEmbedding ?: return null
        val raw = cosineSimilarity(anchor, candidate)
        return (raw - stats.mean) / stats.std
    }

    /** Z-normalized face similarity. Null when cohort < [MIN_COHORT_FOR_ZNORM]
     *  or no locked face anchor. Available to gate logic but not currently
     *  driving any production gate (face has its own [FACE_FLOOR] path). */
    fun znFaceSim(candidate: FloatArray): Float? {
        recomputeLiveStatsIfNeeded()
        val stats = _faceLiveStats ?: return null
        val anchor = lockedFaceEmbedding ?: return null
        val raw = cosineSimilarity(anchor, candidate)
        return (raw - stats.mean) / stats.std
    }

    /** Read-only access to the most recent live stats (for log/test inspection). */
    val mnv3LiveStats: ImpostorStats? get() { recomputeLiveStatsIfNeeded(); return _mnv3LiveStats }
    val osnetLiveStats: ImpostorStats? get() { recomputeLiveStatsIfNeeded(); return _osnetLiveStats }
    val faceLiveStats: ImpostorStats? get() { recomputeLiveStatsIfNeeded(); return _faceLiveStats }

    /**
     * Phase 4 (#102): map a z-score into [0,1] for the cascade scoring formula
     * via a sigmoid centered at [Z_SCORE_MIDPOINT]. The cascade ranks candidates
     * with a weighted sum of [0,1]-valued signals; raw cosine is in that range
     * naturally but isn't calibrated against the impostor distribution. A
     * z-score IS calibrated but unbounded — the sigmoid maps it into [0,1] so
     * "above the impostor distribution" pushes the contribution up while
     * "inside the impostor distribution" keeps it low.
     *
     * With midpoint=1, scale=1: z=-1 → 0.12, z=0 → 0.27, z=1 → 0.5, z=2 → 0.73,
     * z=3 → 0.88. Calibration band (-1..+3) sits inside the steep region.
     */
    private fun znormToScore(z: Float): Float =
        1f / (1f + exp(-(z - Z_SCORE_MIDPOINT) * Z_SCORE_SCALE))

    /**
     * Phase 4 (#102): scoring-level z-norm. Returns the calibrated score for
     * [rawCosine] — z-norm-mapped via [znormToScore] when [zScore] is available
     * (cohort ≥ [MIN_COHORT_FOR_ZNORM]), otherwise the raw cosine itself as a
     * cold-start fallback. Both paths return a [0,1] value so the cascade's
     * weighted sum is unaffected.
     */
    private fun calibratedFromZ(rawCosine: Float, zScore: Float?): Float =
        if (zScore != null) znormToScore(zScore) else rawCosine

    /**
     * Pick the appropriate z-score for [candidate] mirroring [effectiveAppearanceSim]'s
     * modality choice (OSNet for person-person; MNV3 otherwise). Returns null when
     * stats aren't available for the chosen modality — caller should fall back to
     * raw cosine in that case.
     */
    private fun effectiveAppearanceZ(candidate: TrackedObject): Float? {
        val candidateIsPerson = candidate.label == "person"
        val hasReId = lockedIsPerson && candidateIsPerson &&
            lockedReIdEmbedding != null && candidate.reIdEmbedding != null
        return when {
            hasReId -> znOsnetSim(candidate.reIdEmbedding!!)
            hasEmbeddings && candidate.embedding != null -> znMnv3Sim(candidate.embedding!!)
            else -> null
        }
    }

    /**
     * Override gate decision. Returns true when the embedding evidence is strong
     * enough to bypass the corresponding hard filter.
     *
     * OSNet path (person candidate, OSNet on both sides): prefer the calibrated
     * z-score; fall back to the raw-cosine threshold only when z-stats are
     * unavailable (cohort below [MIN_COHORT_FOR_ZNORM]).
     *
     * MobileNetV3 path (#203): the raw-cosine threshold is REQUIRED. The MNV3
     * cohort is whatever else the detector saw next to the lock — cross-category
     * furniture, lamps — so its mean sits far below any same-category candidate
     * and its σ sits at the floor; the ranking code refuses to use that z for
     * the same reason (see the `hasAppearance` branch in [scoreCandidate]).
     * Letting it stand in for the raw threshold re-locked a cup after 2 frames
     * at raw sim 0.42 because z was 7.47. On this path the z-score can still
     * withhold the override (raw is high, but no higher than the scene's own
     * impostors); it can no longer grant it.
     */
    private fun overridePasses(
        candidate: TrackedObject,
        rawSim: Float,
        zThresh: Float,
        rawThresh: Float,
    ): Boolean {
        val z = effectiveAppearanceZ(candidate)
        return if (isOnReIdPath(candidate)) {
            if (z != null) z >= zThresh else rawSim >= rawThresh
        } else {
            rawSim >= rawThresh && (z == null || z >= zThresh)
        }
    }

    /** Add a scene negative — an embedding from a non-locked detection seen during tracking.
     *  Builds the negative prototype for discriminative scoring. */
    fun addSceneNegative(embedding: FloatArray) {
        val centroid = _embeddingCentroid ?: return
        val sim = cosineSimilarity(embedding, centroid)
        // Filter: reject near-positives (sim >= 0.85) — these are likely the target itself
        // from overlapping detections or slightly different crops. Adding them as negatives
        // poisons the classifier boundary. Only genuine scene objects (sim < 0.85) qualify.
        if (sim < 0.85f) {
            addNegativeExample(embedding)
            Log.d(TAG, "Scene negative added (sim=${"%.3f".format(sim)}) — total=${_negativeExamples.size}")
        }
    }

    /** Per-session person roster (#108): clustered tracklets of every distinct
     *  person seen in the session. Slot 0 is the lock; slots 1..N are other
     *  persons. At score time, an identity is judged by RANK among all known
     *  identities + a margin to the second-best — not by an absolute threshold
     *  to the lock. Subsumes the older `_sceneFacePairs` flat list (#83 phase 2). */
    private val _roster = SessionRoster()

    /** Read-only roster view (test + diagnostic helper). */
    val roster: SessionRoster get() = _roster

    /** Count of non-lock tracklets — backwards-compat shim for tests that used
     *  the older `sceneFacePairCount` API. */
    val sceneFacePairCount: Int get() = _roster.nonLockCount

    /** Monotonically-increasing observation counter. Used as roster frame index
     *  when ObjectTracker doesn't pass one explicitly (e.g. legacy callers). */
    private var _observationFrame: Int = 0

    /**
     * Observe a non-lock person detection. Either fuses into an existing roster
     * tracklet or creates a new one; filters near-lock observations.
     *
     * Replaces [addScenePersonPair]'s old flat-pair behavior with clustered
     * identity tracking. Either modality can be null when the detector didn't
     * recover that signal for this candidate, but both null is a no-op.
     *
     * @return slot id assigned, or null if filtered (lock-near or empty input).
     */
    fun observePerson(face: FloatArray?, body: FloatArray?): Int? {
        _observationFrame++
        val slotId = _roster.observePerson(face, body, _observationFrame)
        if (slotId != null) _liveStatsDirty = true
        return slotId
    }

    /**
     * Backwards-compat alias for [observePerson] retained for the existing
     * ObjectTracker callsite that passes paired (face, body) collected during
     * VT-confirmed tracking. New code should call [observePerson] directly
     * with nullable arguments to support face-missing or body-missing
     * observations.
     */
    fun addScenePersonPair(face: FloatArray, body: FloatArray) {
        observePerson(face, body)
    }

    /** Best face-cosine of [candidateFace] against any non-lock roster slot. */
    internal fun bestSceneFaceMatch(candidateFace: FloatArray): Float {
        return _roster.bestNonLockMatch(candidateFace, null).first
    }

    /** Best body-cosine of [candidateBody] against any non-lock roster slot. */
    internal fun bestSceneBodyMatch(candidateBody: FloatArray): Float {
        return _roster.bestNonLockMatch(null, candidateBody).second
    }

    /** Prototype margin: sim(candidate, pos_centroid) - sim(candidate, neg_centroid).
     *  Returns margin in [-1, 1]. Positive = closer to locked object than to scene.
     *  Returns 0 when no negatives exist (no discrimination possible). */
    private fun prototypeMargin(candidateEmbedding: FloatArray): Float {
        val negCentroid = _negativeCentroid ?: return 0f
        val posCentroid = _embeddingCentroid ?: return 0f
        val posSim = cosineSimilarity(candidateEmbedding, posCentroid)
        val negSim = cosineSimilarity(candidateEmbedding, negCentroid)
        return posSim - negSim
    }
    /** Reference color histogram from lock time. */
    var lockedColorHistogram: FloatArray? = null
        private set
    /** OSNet person re-ID embedding from lock time. */
    var lockedReIdEmbedding: FloatArray? = null
        private set
    /** MobileFaceNet face embedding — added progressively when face first appears. */
    var lockedFaceEmbedding: FloatArray? = null
        private set
    var lastKnownBox: RectF? = null
        private set
    var lastKnownLabel: String? = null
        private set
    var lastKnownSize: Float = 0f
        private set
    /** Last known velocity (normalized units/frame) from VelocityEstimator. */
    var lastKnownVelocityX: Float = 0f
        private set
    var lastKnownVelocityY: Float = 0f
        private set
    var framesLost: Int = 0
        private set

    // --- Tentative confirmation state (DeepSORT-style) ---
    // A candidate must win scoring for TENTATIVE_MIN_FRAMES consecutive frames
    // before we commit to reacquisition. Eliminates single-frame flukes like
    // couch (sim=0.41) briefly appearing when tracking a chair.
    private var tentativeBox: RectF? = null
    private var tentativeCount: Int = 0

    val isLocked: Boolean get() = lockedId != null
    val isSearching: Boolean get() = lockedId != null && framesLost > 0 && framesLost <= maxFramesLost
    val hasTimedOut: Boolean get() = framesLost > maxFramesLost

    fun lock(trackingId: Int, boundingBox: RectF, label: String?, embedding: FloatArray? = null) {
        lock(trackingId, boundingBox, label, if (embedding != null) listOf(embedding) else emptyList())
    }

    fun lock(trackingId: Int, boundingBox: RectF, label: String?, embeddings: List<FloatArray>,
             colorHist: FloatArray? = null,
             cocoLabel: String? = null, reIdEmbedding: FloatArray? = null,
             faceEmbedding: FloatArray? = null) {
        lockedId = trackingId
        lockedLabel = label
        lockedCocoLabel = cocoLabel
        lockedIsPerson = (cocoLabel ?: label) == "person"
        _embeddingGallery = embeddings.map { it.copyOf() }.toMutableList()
        recomputeCentroid()
        lockSelfFloor = computeLockSelfFloor(_embeddingGallery)
        _negativeExamples.clear()
        _negativeCentroid = null
        _roster.clear()
        _roster.seedLock(face = faceEmbedding, body = reIdEmbedding, frameIdx = 0)
        _observationFrame = 0
        _classifier.clear()
        _coldStartNegatives = emptyList()
        _classifierDirty = false
        lockedColorHistogram = colorHist?.copyOf()
        lockedReIdEmbedding = reIdEmbedding?.copyOf()
        lockedFaceEmbedding = faceEmbedding?.copyOf()
        _mnv3LiveStats = null
        _osnetLiveStats = null
        _faceLiveStats = null
        _liveStatsDirty = true
        lastKnownBox = RectF(boundingBox)
        lastKnownLabel = label
        lastKnownSize = boundingBox.width() * boundingBox.height()
        lastKnownVelocityX = 0f
        lastKnownVelocityY = 0f
        framesLost = 0
        tentativeBox = null
        tentativeCount = 0

        // Derive per-lock adaptive floors from the gallery → frozen-negatives
        // similarity distribution. Floor sits at "mean + 0.5σ" of false-match
        // similarities — i.e. just above the typical random-scene noise level
        // for THIS lock's gallery. Clamped to a sane band.
        _adaptiveMobileNetFloor = if (frozenNegativesMobileNet.isNotEmpty() && _embeddingGallery.isNotEmpty()) {
            computeAdaptiveFloor(_embeddingGallery, frozenNegativesMobileNet)
                .coerceIn(0.20f, 0.55f)
        } else null
        _adaptiveOsnetFloor = if (frozenNegativesOsnet.isNotEmpty() && lockedReIdEmbedding != null) {
            computeAdaptiveFloor(listOf(lockedReIdEmbedding!!), frozenNegativesOsnet)
                .coerceIn(0.30f, 0.60f)
        } else null

        // Cold-start the OnlineClassifier with frozen negatives so it has a
        // decision boundary from frame 1 of search, not after waiting for
        // ≥3 confirmed scene negatives during VT tracking.
        // Subsample to CLASSIFIER_COLD_START_NEGATIVES to bound class imbalance
        // (5 pos : 1500 neg → 5 pos : 100 neg). Deterministic shuffle seeded
        // by trackingId so the same lock always picks the same subset (test
        // reproducibility). The full frozen pool is still used for the adaptive
        // floor — only classifier training is bounded.
        if (frozenNegativesMobileNet.isNotEmpty() && _embeddingGallery.size >= 3) {
            val negSample = if (frozenNegativesMobileNet.size > CLASSIFIER_COLD_START_NEGATIVES) {
                frozenNegativesMobileNet.shuffled(java.util.Random(trackingId.toLong()))
                    .take(CLASSIFIER_COLD_START_NEGATIVES)
            } else frozenNegativesMobileNet
            _coldStartNegatives = negSample
            _classifier.train(_embeddingGallery, negSample)
        }

        val floorStr = buildString {
            _adaptiveMobileNetFloor?.let { append(" mnv3Floor=${fmtF(it)}") }
            _adaptiveOsnetFloor?.let { append(" osnetFloor=${fmtF(it)}") }
            append(" lockSelfFloor=${fmtF(lockSelfFloor)}")
        }
        dualLog(Log.INFO, "LOCK id=$trackingId label=\"$label\" box=${fmtBox(boundingBox)} size=${fmtF(lastKnownSize)} gallery=${embeddingGallery.size} colorHist=${colorHist != null}$floorStr")
    }

    /** Add a face embedding progressively (e.g. when face first appears during tracking). */
    fun addFaceEmbedding(embedding: FloatArray) {
        if (lockedFaceEmbedding == null) {
            lockedFaceEmbedding = embedding.copyOf()
            _roster.augmentLock(face = embedding, body = null, frameIdx = ++_observationFrame)
            _liveStatsDirty = true
            dualLog(Log.INFO, "FACE_EMBED added (${embedding.size}-dim)")
        }
    }

    /** Augment the [SessionRoster]'s lock-slot body gallery with a fresh OSNet
     *  embedding observed during VT-confirmed tracking (#108). Without this,
     *  the lock body gallery stays at one entry from [seedLock] while non-lock
     *  slots accumulate per-frame observations — creating an asymmetric
     *  disadvantage at [ROSTER_REJECT] time. Doesn't touch [lockedReIdEmbedding]
     *  (anchor for raw-cosine paths) — only the roster's lock-slot gallery. */
    fun augmentLockReId(embedding: FloatArray) {
        if (_roster.lockSlot == null) return
        _roster.augmentLock(face = null, body = embedding, frameIdx = ++_observationFrame)
        _liveStatsDirty = true
    }

    /** Add a new embedding to the gallery (e.g. from a confirmed visual tracker frame). */
    fun addEmbedding(embedding: FloatArray) {
        if (_embeddingGallery.size >= MAX_GALLERY_SIZE) {
            // Keep first (lock-time augmented) and remove oldest accumulated
            if (_embeddingGallery.size > LOCK_AUGMENTATION_COUNT) {
                _embeddingGallery.removeAt(LOCK_AUGMENTATION_COUNT)
            } else {
                _embeddingGallery.removeAt(_embeddingGallery.size - 1)
            }
        }
        _embeddingGallery.add(embedding.copyOf())
        recomputeCentroid()
        _classifierDirty = true
        _liveStatsDirty = true
    }

    fun clear() {
        dualLog(Log.INFO, "CLEAR (was id=$lockedId label=\"$lockedLabel\" coco=\"$lockedCocoLabel\")")
        lockedId = null
        lockedLabel = null
        lockedCocoLabel = null
        lockedIsPerson = false
        _embeddingGallery.clear()
        _embeddingCentroid = null
        _minGallerySim = 1f
        lockSelfFloor = LOCK_SELF_FLOOR_DEFAULT
        _adaptiveMobileNetFloor = null
        _adaptiveOsnetFloor = null
        _mnv3LiveStats = null
        _osnetLiveStats = null
        _faceLiveStats = null
        _liveStatsDirty = true
        _negativeExamples.clear()
        _negativeCentroid = null
        _roster.clear()
        _observationFrame = 0
        _classifier.clear()
        _coldStartNegatives = emptyList()
        _classifierDirty = false
        lockedColorHistogram = null
        lockedReIdEmbedding = null
        lockedFaceEmbedding = null
        lastKnownBox = null
        lastKnownLabel = null
        lastKnownVelocityX = 0f
        lastKnownVelocityY = 0f
        lastKnownSize = 0f
        framesLost = 0
        tentativeBox = null
        tentativeCount = 0
    }

    fun processFrame(detections: List<TrackedObject>): TrackedObject? {
        val lockId = lockedId ?: return null

        // Direct match by tracking ID
        val directMatch = detections.find { it.id == lockId }
        if (directMatch != null) {
            if (framesLost > 0) {
                dualLog(Log.DEBUG, "DIRECT_MATCH id=$lockId recovered after $framesLost lost frames, label=\"${directMatch.label}\"")
            }
            updateFromMatch(directMatch)
            return directMatch
        }

        // Object lost
        framesLost++
        if (framesLost == 1) {
            dualLog(Log.WARN, "LOST id=$lockId (lockedLabel=\"$lockedLabel\") — starting search. ${detections.size} candidates in frame")
        }
        if (framesLost > maxFramesLost) {
            if (framesLost == maxFramesLost + 1) {
                dualLog(Log.WARN, "TIMEOUT after $maxFramesLost frames. Giving up on lockedLabel=\"$lockedLabel\"")
            }
            return null
        }

        // Log candidates periodically (every 10 frames to avoid spam)
        if (framesLost % 10 == 1) {
            dualLog(Log.DEBUG, "SEARCH frame=$framesLost posConf=${fmtF(positionConfidence())} posThresh=${fmtF(effectivePositionThreshold())} gallery=${embeddingGallery.size} candidates=${detections.size}")
            detections.forEach { d ->
                val simStr = if (hasEmbeddings && d.embedding != null) {
                    " sim=${fmtF(bestGallerySimilarity(d.embedding!!))}"
                } else ""
                dualLog(Log.DEBUG, "  candidate id=${d.id} label=\"${d.label}\" conf=${fmtF(d.confidence)}$simStr box=${fmtBox(d.boundingBox)}")
            }
        }

        val candidate = findBestCandidate(detections)
        if (candidate == null) {
            tentativeBox = null
            tentativeCount = 0
            return null
        }

        // MobileNetV3 gallery similarity — for the log lines below.
        val sim = if (hasEmbeddings && candidate.embedding != null) {
            bestGallerySimilarity(candidate.embedding!!)
        } else 0f
        // #205: the bypass must be decided on the signal the cascade gated and
        // ranked this candidate on. For a person candidate with OSNet on both
        // sides that is OSNet — the same value [scoreCandidate] hands to
        // [overridePasses]. Passing the MNV3 similarity here let a person skip
        // confirmation on "same kind of clothing, same background" (logged:
        // sim=0.767 reId=0.659, inside the different-person OSNet band).
        val onReIdPath = isOnReIdPath(candidate)
        val overrideSim = effectiveAppearanceSim(candidate)
        val strongMatch = overridePasses(
            candidate, overrideSim,
            zThresh = Z_TENTATIVE_BYPASS_THRESHOLD,
            rawThresh = APPEARANCE_OVERRIDE_THRESHOLD,
        )

        // --- Tentative confirmation (DeepSORT-style) ---
        // Don't commit on a single frame. Require the same detection to win
        // for TENTATIVE_MIN_FRAMES consecutive frames.
        //
        // Tentative bypass logic (Phase 3 #102 — z-score preferred, raw fallback):
        //   - Strong z-match (z ≥ 1.5) OR raw fallback sim ≥ 0.7: always bypass
        //   - Classifier trained + confident (P ≥ 0.8): bypass — learned boundary says yes
        //   - Classifier trained + uncertain (P < 0.8): require tentative
        //   - Classifier NOT trained: bypass if z ≥ 1.0 OR raw fallback sim ≥ 0.55
        //
        // The classifier rows apply to the MNV3 path only (#205). The classifier
        // is trained on MNV3 embeddings, which don't carry person-instance
        // identity, so on the OSNet path only a strong OSNet match bypasses.
        val skipTentative = if (onReIdPath) {
            strongMatch
        } else {
            val clsP = if (classifierTrained && candidate.embedding != null)
                _classifier.predict(candidate.embedding!!) else -1f
            val geometricOverrideForTentative = overridePasses(
                candidate, overrideSim,
                zThresh = Z_GEOMETRIC_OVERRIDE_THRESHOLD,
                rawThresh = GEOMETRIC_OVERRIDE_THRESHOLD,
            )
            strongMatch ||
                (clsP >= 0.8f) ||
                (clsP < 0f && hasEmbeddings && geometricOverrideForTentative)
        }
        if (!skipTentative) {
            val prevBox = tentativeBox
            val candBox = candidate.boundingBox
            if (prevBox != null && computeIou(prevBox, candBox) >= TENTATIVE_IOU_THRESHOLD) {
                tentativeCount++
            } else {
                tentativeCount = 1
            }
            tentativeBox = RectF(candBox)

            if (tentativeCount < TENTATIVE_MIN_FRAMES) {
                val logThis = framesLost % 10 == 1
                if (logThis) dualLog(Log.DEBUG, "TENTATIVE: id=${candidate.id} label=\"${candidate.label}\" sim=${fmtF(sim)} count=$tentativeCount/$TENTATIVE_MIN_FRAMES — waiting")
                return null
            }
            dualLog(Log.DEBUG, "CONFIRMED: id=${candidate.id} label=\"${candidate.label}\" sim=${fmtF(sim)} after $tentativeCount frames")
        }

        tentativeBox = null
        tentativeCount = 0

        val reIdSim = if (lockedReIdEmbedding != null && candidate.reIdEmbedding != null) {
            " reId=${fmtF(cosineSimilarity(lockedReIdEmbedding!!, candidate.reIdEmbedding!!))}"
        } else ""
        val faceSim = if (lockedFaceEmbedding != null && candidate.faceEmbedding != null) {
            " face=${fmtF(cosineSimilarity(lockedFaceEmbedding!!, candidate.faceEmbedding!!))}"
        } else ""
        // Z-norm diagnostics (#102 Phase 1) — null when cohort below MIN_COHORT_FOR_ZNORM.
        val znStr = buildString {
            candidate.embedding?.let { znMnv3Sim(it) }?.let { append(" znMnv3=${fmtF(it)}") }
            candidate.reIdEmbedding?.let { znOsnetSim(it) }?.let { append(" znOsnet=${fmtF(it)}") }
            candidate.faceEmbedding?.let { znFaceSim(it) }?.let { append(" znFace=${fmtF(it)}") }
        }
        dualLog(Log.INFO, "REACQUIRE id=${candidate.id} label=\"${candidate.label}\" after $framesLost frames (lockedLabel=\"$lockedLabel\") sim=${fmtF(sim)}$reIdSim$faceSim$znStr box=${fmtBox(candidate.boundingBox)}")
        lockedId = candidate.id
        updateFromMatch(candidate)
        return candidate
    }

    private fun updateFromMatch(obj: TrackedObject) {
        lastKnownBox = RectF(obj.boundingBox)
        if (obj.label != null) lastKnownLabel = obj.label
        lastKnownSize = obj.boundingBox.width() * obj.boundingBox.height()
        framesLost = 0
    }

    /** Called by VisualTracker to keep last-known box in sync without full processFrame. */
    fun updateFromVisualTracker(boundingBox: RectF) {
        lastKnownBox = RectF(boundingBox)
        lastKnownSize = boundingBox.width() * boundingBox.height()
        framesLost = 0
    }

    /** Update last-known velocity from VelocityEstimator (normalized units/frame). */
    fun updateVelocity(vx: Float, vy: Float) {
        lastKnownVelocityX = vx
        lastKnownVelocityY = vy
    }

    internal fun positionConfidence(): Float {
        if (framesLost <= 0) return 1f
        return (1f - framesLost.toFloat() / positionDecayFrames).coerceIn(0f, 1f)
    }

    internal fun effectivePositionThreshold(): Float {
        val t = (framesLost.toFloat() / positionDecayFrames).coerceIn(0f, 1f)
        return initialPositionThreshold + t * (maxPositionThreshold - initialPositionThreshold)
    }

    internal fun findBestCandidate(candidates: List<TrackedObject>): TrackedObject? {
        val refBox = lastKnownBox ?: return null
        if (candidates.isEmpty()) return null

        val posConf = positionConfidence()
        val posThreshold = effectivePositionThreshold()

        // Person/not-person gate is inside scoreCandidate(). Pre-filter only removes invalid IDs.
        val validCandidates = candidates.filter { it.id >= 0 }

        val logThis = framesLost % 10 == 1 || validCandidates.isNotEmpty()

        val scored = validCandidates.mapNotNull { candidate ->
            val score = scoreCandidate(candidate, refBox, posConf, posThreshold)
            val sim = if (hasEmbeddings && candidate.embedding != null) {
                bestGallerySimilarity(candidate.embedding!!)
            } else null
            val colorSim = if (lockedColorHistogram != null && candidate.colorHistogram != null) {
                histogramCorrelation(lockedColorHistogram!!, candidate.colorHistogram!!)
            } else null
            if (score != null) {
                if (logThis) {
                    val reIdStr = if (lockedReIdEmbedding != null && candidate.reIdEmbedding != null) {
                        " reId=${fmtF(cosineSimilarity(lockedReIdEmbedding!!, candidate.reIdEmbedding!!))}"
                    } else ""
                    val faceStr = if (lockedFaceEmbedding != null && candidate.faceEmbedding != null) {
                        " face=${fmtF(cosineSimilarity(lockedFaceEmbedding!!, candidate.faceEmbedding!!))}"
                    } else ""
                    val marginStr = if (candidate.embedding != null && _negativeExamples.isNotEmpty()) {
                        " margin=${fmtF(prototypeMargin(candidate.embedding!!))}"
                    } else ""
                    val clsStr = if (classifierTrained && candidate.embedding != null) {
                        " cls=${fmtF(_classifier.predict(candidate.embedding!!))}"
                    } else ""
                    // Z-norm diagnostics (#102 Phase 1) — null when cohort < MIN_COHORT_FOR_ZNORM.
                    val znMnv3 = candidate.embedding?.let { znMnv3Sim(it) }
                    val znOsnet = candidate.reIdEmbedding?.let { znOsnetSim(it) }
                    val znFace = candidate.faceEmbedding?.let { znFaceSim(it) }
                    val znStr = buildString {
                        znMnv3?.let { append(" znMnv3=${fmtF(it)}") }
                        znOsnet?.let { append(" znOsnet=${fmtF(it)}") }
                        znFace?.let { append(" znFace=${fmtF(it)}") }
                    }
                    dualLog(Log.DEBUG, "  scored id=${candidate.id} label=\"${candidate.label}\" score=${fmtF(score)} sim=${sim?.let { fmtF(it) } ?: "n/a"} color=${colorSim?.let { fmtF(it) } ?: "n/a"}$reIdStr$faceStr$marginStr$clsStr$znStr (min=${fmtF(minScoreThreshold)})")
                }
                Pair(candidate, score)
            } else {
                if (logThis) {
                    dualLog(Log.DEBUG, "  rejected id=${candidate.id} label=\"${candidate.label}\" sim=${sim?.let { fmtF(it) } ?: "n/a"} (hard threshold)")
                }
                null
            }
        }

        if (scored.isEmpty()) return null

        val sortedScored = scored.sortedByDescending { it.second }
        val best = sortedScored[0]

        // --- Lowe's ratio test (SIFT-style) ---
        // Compares identity similarity (not final score) intentionally: the ratio test
        // asks "can the embedder tell these apart?" not "do other signals differ?"
        // Two candidates with similar embedding but different color/position are still
        // ambiguous from an identity standpoint — other signals are noisy tiebreakers.
        //
        // #206: the comparison must be like with like. The score winner is compared
        // with EVERY other survivor (not just the score runner-up — the closest
        // identity rival can rank third on score), signal by signal, using only
        // signals both of them have (see [sharedIdentitySims]). The old code took
        // one similarity per candidate (OSNet if it had one, MNV3 otherwise), so
        // it could divide an MNV3 cosine by an OSNet cosine, and it never looked
        // at face, so two people the face embedder separates cleanly were still
        // "ambiguous" whenever their body sims were within 15% — the normal case
        // on device.
        //
        // A rival is a near-tie when, on every signal the pair shares, its
        // similarity is within RATIO_TEST_THRESHOLD of the winner's. That
        // includes the rival having the HIGHER similarity: then the identity
        // signal contradicts the score order and we wait rather than commit to
        // the lower-similarity candidate. One signal that separates the pair in
        // the winner's favour is enough to clear it.
        if (sortedScored.size >= 2) {
            var worst: Triple<String, Float, Float>? = null  // signal, winnerSim, rivalSim
            for (i in 1 until sortedScored.size) {
                // The signal that separates this rival best (lowest rival/winner).
                val pair = sharedIdentitySims(best.first, sortedScored[i].first)
                    .filter { it.second > 0f && it.third > 0f }
                    .minByOrNull { it.third / it.second } ?: continue
                val w = worst
                if (w == null || pair.third / pair.second > w.third / w.second) worst = pair
            }
            val w = worst
            if (w != null) {
                val (signal, winnerSim, rivalSim) = w
                val ratio = rivalSim / winnerSim
                if (ratio > RATIO_TEST_THRESHOLD) {
                    if (logThis) dualLog(Log.DEBUG, "  RATIO_REJECT: best=${fmtF(winnerSim)} second=${fmtF(rivalSim)} ratio=${fmtF(ratio)} > ${fmtF(RATIO_TEST_THRESHOLD)} signal=$signal — ambiguous, waiting")
                    return null
                }
            }
        }

        return best.takeIf { it.second >= minScoreThreshold }?.first
    }

    /**
     * Effective size ratio threshold expands as frames are lost (camera moving closer/farther).
     */
    internal fun effectiveSizeRatioThreshold(): Float {
        val t = (framesLost.toFloat() / positionDecayFrames).coerceIn(0f, 1f)
        return sizeRatioThreshold + t * (sizeRatioThreshold * 2f)
    }

    internal fun scoreCandidate(
        candidate: TrackedObject,
        refBox: RectF,
        positionConfidence: Float = positionConfidence(),
        posThreshold: Float = effectivePositionThreshold()
    ): Float? {
        val candBox = candidate.boundingBox

        // --- Appearance signal (computed early for override checks) ---
        // For person candidates with OSNet on both sides, gate on OSNet (a real
        // re-ID model) instead of MobileNetV3 (a generic ImageNet classifier
        // that's blind to person-instance identity). MobileNetV3 still drives
        // the ranking signals for non-person candidates and for persons that
        // didn't get OSNet computed.
        val candidateIsPerson = candidate.label == "person"
        val hasReId = lockedIsPerson && candidateIsPerson &&
            lockedReIdEmbedding != null && candidate.reIdEmbedding != null
        val reIdScore = if (hasReId) {
            cosineSimilarity(lockedReIdEmbedding!!, candidate.reIdEmbedding!!).coerceIn(0f, 1f)
        } else 0f

        val hasAppearance = hasEmbeddings && candidate.embedding != null
        val mobileNetScore = if (hasAppearance) {
            bestGallerySimilarity(candidate.embedding!!).coerceIn(0f, 1f)
        } else 0f

        val appearanceScore = if (hasReId) reIdScore else mobileNetScore
        val gateActive = hasReId || hasAppearance

        // --- GATE: Require embedding when gallery exists ---
        // If we have reference embeddings but the candidate has none (async not ready),
        // reject it — accepting without identity verification causes wrong-object locks.
        // Exception: if hasReId, OSNet alone is sufficient for the gate (the
        // candidate has been identified by a real re-ID model).
        if (hasEmbeddings && candidate.embedding == null && !hasReId) {
            return null
        }
        val galleryMature = _embeddingGallery.size >= 8

        // --- GATE: Embedding floor ---
        // Prefer the per-lock adaptive floor derived from gallery → frozen-negatives
        // distribution at lock time (#68). Falls back to static floors when no
        // frozen-negatives asset is loaded.
        val embeddingFloor = if (hasReId) {
            _adaptiveOsnetFloor ?: PERSON_REID_FLOOR
        } else {
            _adaptiveMobileNetFloor ?: run {
                val adaptiveFloor = (_minGallerySim * 0.75f).coerceIn(0.3f, 0.5f)
                if (galleryMature) maxOf(adaptiveFloor, 0.4f) else adaptiveFloor
            }
        }
        // Don't poison the negative pool with rejections during search — when
        // the floor is misconfigured (failure case), the locked person gets
        // repeatedly rejected and added as a negative, training the prototype
        // margin/classifier to actively reject the right answer next time.
        // Negatives are still collected during confirmed VT tracking (addSceneNegative
        // with its 0.85 filter handles that).
        if (gateActive && appearanceScore < embeddingFloor) {
            return null
        }

        // --- GATE: Face identity (#83) ---
        // When both lock and candidate have face embeddings (person-person only),
        // face vetoes OSNet. MobileFaceNet has cleaner same/different-person
        // separation than OSNet's whole-body re-ID — a face sim < FACE_FLOOR is
        // strong evidence of a different person, regardless of body match.
        // Doesn't affect candidates without face data (rejection path goes
        // through OSNet alone in those cases).
        val hasFaceGate = lockedIsPerson && candidateIsPerson &&
            lockedFaceEmbedding != null && candidate.faceEmbedding != null
        val lockFaceSim = if (hasFaceGate) {
            cosineSimilarity(lockedFaceEmbedding!!, candidate.faceEmbedding!!).coerceIn(0f, 1f)
        } else 0f
        if (hasFaceGate) {
            if (lockFaceSim < FACE_FLOOR) {
                dualLog(Log.DEBUG, "  FACE_GATE_REJECT: faceSim=${fmtF(lockFaceSim)} < ${fmtF(FACE_FLOOR)} (reIdSim=${fmtF(reIdScore)})")
                return null
            }
        }

        // --- GATE: Roster open-set rejection (#108) ---
        // Identity is judged by RANK among all known persons in the session.
        // The roster holds slot 0 = lock and slots 1..N = other persons seen
        // during the session. If a SINGLE non-lock slot's match score exceeds
        // the lock by [ROSTER_REJECT_MARGIN], the candidate is more likely
        // that specific person than the lock — reject.
        //
        // We use [bestNonLockSlotMatch] (per-slot) rather than per-modality
        // maxima across slots so the comparison reasons about ONE specific
        // distractor, not "max-of-maxima" which can inflate when face/body
        // maxima come from different slots.
        //
        // Subsumes the older SCENE_FACE_VETO + SCENE_BODY_VETO (#83 phase 2)
        // by treating face and body uniformly within a slot: a single strong
        // modality is sufficient evidence.
        if (lockedIsPerson && candidateIsPerson && _roster.nonLockCount > 0) {
            val candFace = candidate.faceEmbedding
            val candBody = candidate.reIdEmbedding
            if (candFace != null || candBody != null) {
                val nonLock = _roster.bestNonLockSlotMatch(candFace, candBody)
                if (nonLock != null) {
                    val (lockFace, lockBody) = _roster.lockMatch(candFace, candBody)
                    val lockScore = maxOf(lockFace, lockBody)
                    val otherScore = maxOf(nonLock.faceSim, nonLock.bodySim)
                    if (otherScore >= ROSTER_REJECT_FLOOR &&
                        otherScore > lockScore + ROSTER_REJECT_MARGIN) {
                        dualLog(Log.DEBUG, "  ROSTER_REJECT: slot=${nonLock.slotId} nonLock=${fmtF(otherScore)} (face=${fmtF(nonLock.faceSim)} body=${fmtF(nonLock.bodySim)}) > lock=${fmtF(lockScore)} (face=${fmtF(lockFace)} body=${fmtF(lockBody)}) +${fmtF(ROSTER_REJECT_MARGIN)}")
                        return null
                    }
                }
            }
        }

        // Geometric override (Phase 3 #102): z-score preferred, raw cosine as
        // fallback. Position/size hard filters can be bypassed when the
        // embedding evidence is strong — this is about camera movement, not
        // identity. [overridePasses] picks the OSNet z for person-person and
        // the MNV3 z otherwise, mirroring [effectiveAppearanceSim]. There is
        // no label override: GATE B below is hard (#102 follow-up).
        val geometricOverride = gateActive && overridePasses(
            candidate, appearanceScore,
            zThresh = Z_GEOMETRIC_OVERRIDE_THRESHOLD,
            rawThresh = GEOMETRIC_OVERRIDE_THRESHOLD,
        )

        // --- GATE A: Position hard filter (with time decay) ---
        // Use velocity-predicted position when available. If the subject was moving
        // right at 3%/frame and we lost it 5 frames ago, look 15% to the right
        // of the last known position instead of at the last known position itself.
        val velocitySpeed = kotlin.math.sqrt(lastKnownVelocityX * lastKnownVelocityX + lastKnownVelocityY * lastKnownVelocityY)
        // Cap prediction to 10 frames — beyond that, velocity is unreliable and prediction
        // pins to screen edge. Revert to last-known position as uncertainty grows.
        val predictionFrames = minOf(framesLost, 10)
        val predictedCenterX = if (velocitySpeed > 0.01f) {
            (refBox.centerX() + lastKnownVelocityX * predictionFrames).coerceIn(0f, 1f)
        } else refBox.centerX()
        val predictedCenterY = if (velocitySpeed > 0.01f) {
            (refBox.centerY() + lastKnownVelocityY * predictionFrames).coerceIn(0f, 1f)
        } else refBox.centerY()
        val dx = candBox.centerX() - predictedCenterX
        val dy = candBox.centerY() - predictedCenterY
        val distance = kotlin.math.sqrt(dx * dx + dy * dy)

        if (distance > posThreshold && !geometricOverride) return null
        if (distance > posThreshold && geometricOverride) {
            dualLog(Log.DEBUG, "  OVERRIDE position: dist=${fmtF(distance)} > thresh=${fmtF(posThreshold)}, but sim=${fmtF(appearanceScore)}")
        }

        // --- GATE A: Size hard filter (with time decay) ---
        val candSize = candBox.width() * candBox.height()
        val sizeRatio = if (lastKnownSize > 0f && candSize > 0f) {
            if (candSize > lastKnownSize) candSize / lastKnownSize else lastKnownSize / candSize
        } else 1f
        val effectiveSizeThreshold = effectiveSizeRatioThreshold()
        // Without embeddings, use a stricter size limit to avoid locking on partial bodies
        // (e.g. a hand when we locked on a full person). Max 3x size ratio without identity.
        val sizeThreshold = if (!hasAppearance && _embeddingGallery.size >= 8) {
            minOf(effectiveSizeThreshold, 3.0f)
        } else effectiveSizeThreshold
        if (sizeRatio > sizeThreshold && !geometricOverride) return null
        if (sizeRatio > sizeThreshold && geometricOverride) {
            dualLog(Log.DEBUG, "  OVERRIDE size: ratio=${fmtF(sizeRatio)} > thresh=${fmtF(effectiveSizeThreshold)}, but sim=${fmtF(appearanceScore)}")
        }

        // --- GATE B: Person/not-person category gate (HARD) ---
        // Binary gate: a locked person only accepts person candidates, and
        // vice versa. Specific labels don't matter — embedding handles
        // identity within each bucket. This eliminates label flicker
        // problems (bowl/potted plant, deer/sheep/dog).
        //
        // No embedding override here (#102 follow-up): a person-locked +
        // dog/remote candidate produced wrong-person reacquires through the
        // old override path (`overridePasses` was firing on z ≥ 1.5 because
        // a totally-different category visual is "far from impostor mean"
        // by definition — high z, but for the wrong reason). The category
        // gate's purpose is to prevent person↔non-person identity confusion;
        // letting any embedding signal bypass it defeats that purpose.
        // Label *flicker* (bowl ↔ potted plant) is a within-category
        // problem and is handled by the embedding gate above + the
        // ranking step below — not by overriding the category gate.
        if (lockedIsPerson != candidateIsPerson) {
            return null  // REJECT: person/non-person mismatch — hard, no override.
        }

        // --- RANKING: score survivors for selection ---
        val positionScore = if (posThreshold > 0f) (1f - (distance / posThreshold)).coerceIn(0f, 1f) else 1f
        val sizeScore = (1f - ((sizeRatio - 1f) / (effectiveSizeThreshold - 1f).coerceAtLeast(0.01f))).coerceIn(0f, 1f)

        val hasColor = lockedColorHistogram != null && candidate.colorHistogram != null
        val colorScore = if (hasColor) {
            histogramCorrelation(lockedColorHistogram!!, candidate.colorHistogram!!).coerceIn(0f, 1f)
        } else 0f

        // Face embedding: strongest identity signal for persons (when available)
        val hasFace = lockedFaceEmbedding != null && candidate.faceEmbedding != null
        val faceScore = if (hasFace) {
            cosineSimilarity(lockedFaceEmbedding!!, candidate.faceEmbedding!!).coerceIn(0f, 1f)
        } else 0f

        // Phase 4 (#102): calibrate the identity signals via z-norm when the
        // impostor cohort is mature. Raw cosine is what the model produces;
        // z-norm tells us where the candidate sits in the impostor distribution
        // — same-person reacquires consistently land at z ≥ +1.5 in Phase 2
        // calibration, wrong-person ≤ +0.85. Cascade-scoring previously summed
        // raw cosine, which let an impostor at reId=0.65 contribute ~0.39 to a
        // 0.45-threshold sum (almost a pass on its own). With z-norm-mapping,
        // an impostor at z=0 contributes ~0.16 and a same-person at z=2
        // contributes ~0.44 — same-person dominates structurally rather than
        // through a happen-to-be-high raw cosine.
        val reIdCalibrated = if (hasReId) {
            calibratedFromZ(reIdScore, znOsnetSim(candidate.reIdEmbedding!!))
        } else 0f
        val mnv3Calibrated = if (hasAppearance) {
            calibratedFromZ(mobileNetScore, znMnv3Sim(candidate.embedding!!))
        } else 0f
        val faceCalibrated = if (hasFace) {
            calibratedFromZ(faceScore, znFaceSim(candidate.faceEmbedding!!))
        } else 0f

        // No label bonus — person/not-person gate handles category, embedding handles identity

        if (hasFace) {
            // Face available: strongest identity signal, dominates ranking.
            // Re-ID and generic embedding are secondary.
            val baseFaceW = 0.45f
            val baseReIdW = if (hasReId) 0.20f else 0f
            val baseEmbW = if (hasAppearance) 0.10f else 0f
            val basePosW = 0.05f * positionConfidence
            val baseColorW = if (hasColor) 0.10f else 0f
            val unused = (1f - baseFaceW - baseReIdW - baseEmbW - basePosW - baseColorW).coerceAtLeast(0f)
            val effFaceW = baseFaceW + unused

            return (faceCalibrated * effFaceW) +
                   (reIdCalibrated * baseReIdW) +
                   (mnv3Calibrated * baseEmbW) +
                   (positionScore * basePosW) +
                   (colorScore * baseColorW)
        } else if (hasReId) {
            // Re-ID available but no face: re-ID is primary, generic embedding secondary.
            // Bug fix bundled here (was double-counting OSNet): the secondary
            // embedding term now uses MNV3 (mnv3Calibrated), not OSNet again
            // via the old `appearanceScore` alias which equalled `reIdScore`
            // when hasReId. When hasAppearance is false (no MNV3 vector for
            // the candidate), baseEmbW is 0 anyway so the term drops out.
            val baseReIdW = 0.40f
            val baseEmbW = if (hasAppearance) 0.20f else 0f
            val basePosW = 0.10f * positionConfidence
            val baseSizeW = 0.05f
            val baseColorW = if (hasColor) 0.15f else 0f
            val unused = (1f - baseReIdW - baseEmbW - basePosW - baseSizeW - baseColorW).coerceAtLeast(0f)
            val effReIdW = baseReIdW + unused

            return (reIdCalibrated * effReIdW) +
                   (mnv3Calibrated * baseEmbW) +
                   (positionScore * basePosW) +
                   (sizeScore * baseSizeW) +
                   (colorScore * baseColorW)
        } else if (hasAppearance) {
            // Generic embedding only (non-person, or person without re-ID).
            // Phase 4 (#102) z-norm intentionally NOT applied here: the
            // Phase 2 calibration band (z=1.0 boundary, sigmoid centered
            // there) was derived from person-vs-person reacquires. Non-person
            // scenes populate _negativeExamples from cross-category
            // detections (furniture, lamps next to a locked chair) so the
            // z-distribution is uncalibrated and a sigmoid mapping
            // over-suppresses real same-object reacquires. Stay on raw cosine
            // here; the centroid average and the classifier/margin terms
            // below already provide their own discrimination.
            val centroidScore = centroidSimilarity(candidate.embedding!!).coerceIn(0f, 1f)
            val embScore = (mobileNetScore + centroidScore) / 2f

            // Discriminative scoring: classifier > prototype margin > raw cosine.
            // The classifier learns a decision boundary from positives+negatives.
            // Falls back to prototype margin when classifier isn't trained yet.
            val clsScore = if (classifierTrained) _classifier.predict(candidate.embedding!!) else -1f
            val margin = prototypeMargin(candidate.embedding!!)
            val hasDiscriminator = clsScore >= 0f || margin != 0f

            val baseEmbW = if (hasDiscriminator) 0.30f else 0.50f
            val baseClsW = if (clsScore >= 0f) 0.25f else 0f
            val baseMarginW = if (clsScore < 0f && margin != 0f) 0.20f else 0f
            val basePosW = 0.10f * positionConfidence
            val baseSizeW = 0.10f
            val baseColorW = if (hasColor) 0.10f else 0f
            val unused = (1f - baseEmbW - baseClsW - baseMarginW - basePosW - baseSizeW - baseColorW).coerceAtLeast(0f)
            val effEmbW = baseEmbW + unused

            val marginScore = ((margin + 1f) / 2f).coerceIn(0f, 1f)
            return (embScore * effEmbW) +
                   (clsScore.coerceAtLeast(0f) * baseClsW) +
                   (marginScore * baseMarginW) +
                   (positionScore * basePosW) +
                   (sizeScore * baseSizeW) +
                   (colorScore * baseColorW)
        } else {
            // No identity signal at all (no face, OSNet or gallery embedding to
            // compare): the only evidence that this is the locked object is
            // continuity — same category, near where it was, about the same
            // size, shortly after it was lost. That evidence expires with
            // [positionConfidence]: once the camera has had time to move, a
            // same-category detection somewhere in frame says nothing.
            //
            // #202: the old formula moved the decayed position weight into the
            // size term and a constant, so at positionConfidence = 0 the score
            // was 0.45 + 0.55 * sizeScore — never below minScoreThreshold — while
            // the position and size gates had expanded to 1.5 and 6x. Any
            // same-category candidate was re-locked ~1s after the loss. The
            // branches above redistribute decayed position weight to an identity
            // signal; here there is none to receive it, so the whole continuity
            // score decays instead. At positionConfidence = 1 this is the old
            // formula unchanged.
            val continuity = (positionScore * 0.50f) + (sizeScore * 0.25f) + 0.25f
            return continuity * positionConfidence
        }
    }

    /** Best cosine similarity between a candidate and any embedding in the gallery. */
    internal fun bestGallerySimilarity(candidateEmbedding: FloatArray): Float {
        return bestGallerySimilarity(candidateEmbedding, _embeddingGallery)
    }

    /**
     * Best cosine similarity against the **lock-time** portion of the gallery only
     * (the first `LOCK_AUGMENTATION_COUNT` entries — original + rotations + flip).
     * Used by template self-verification (#80): if drift detection used the full
     * gallery, accumulated-during-tracking entries can include drifted VT crops,
     * which then match the (also drifted) VT crop perfectly and mask drift.
     * The lock-time portion is fixed and trustworthy.
     */
    internal fun bestLockGallerySimilarity(candidateEmbedding: FloatArray): Float {
        if (_embeddingGallery.isEmpty()) return 0f
        val lockEntries = _embeddingGallery.take(LOCK_AUGMENTATION_COUNT)
        return bestGallerySimilarity(candidateEmbedding, lockEntries)
    }

    /**
     * Compute the per-lock accumulator floor (#110) from the gallery's own
     * augmentations. We use the MINIMUM pairwise cosine within the lock
     * gallery — the "weakest internal pair." A live VT crop should be at
     * least this similar to the lock identity to count as the same object;
     * anything lower is more divergent from the lock than the gallery's own
     * most-different augmentation pair, which is the natural "below-noise"
     * band. Scale down for live-crop tolerance and clamp to
     * [LOCK_SELF_FLOOR_MIN, LOCK_SELF_FLOOR_MAX].
     *
     * Why MIN, not MAX: MAX (best-self-recall) for chair lands ~0.7+
     * (upright vs flipped, mirror-symmetric), which clamps the floor at the
     * upper bound and gives no help to the actual problem class. The MIN
     * captures the structural diversity introduced by 90/180/270 rotations
     * of asymmetric objects — for chair, MIN ≈ 0.05; for person, MIN ≈
     * 0.4-0.5. The clamp range pushes both into the same admit band, which
     * is appropriate: drift entries (sim ~0.05-0.20) are below 0.25, real
     * same-object entries (chair 0.30-0.50, person 0.6+) are above.
     */
    private fun computeLockSelfFloor(gallery: List<FloatArray>): Float {
        if (gallery.size < 2) return LOCK_SELF_FLOOR_DEFAULT
        val lockEntries = gallery.take(LOCK_AUGMENTATION_COUNT)
        if (lockEntries.size < 2) return LOCK_SELF_FLOOR_DEFAULT
        val minSelfRecall = minPairwiseSimilarity(lockEntries)
        return (minSelfRecall * LOCK_SELF_FLOOR_SCALE)
            .coerceIn(LOCK_SELF_FLOOR_MIN, LOCK_SELF_FLOOR_MAX)
    }

    /**
     * Adaptive floor: for each negative, find its closest match in the positive
     * gallery (same operation the gate runs on real candidates). Return
     * `mean + 0.5σ` of that distribution — the floor that typical random-scene
     * stuff would clear by chance. Anything above this is meaningfully more
     * similar than scene noise.
     */
    private fun computeAdaptiveFloor(positives: List<FloatArray>, negatives: List<FloatArray>): Float {
        val s = computeImpostorStats(positives, negatives) ?: return Float.NaN
        return s.mean + 0.5f * s.std
    }

    /**
     * Single-template variant: compares each negative directly to one anchor
     * embedding (no gallery). Used for OSNet / face where the lock side is a
     * single embedding rather than an augmented gallery.
     */
    private fun computeAdaptiveFloor(anchor: FloatArray, negatives: List<FloatArray>): Float {
        val s = computeImpostorStats(anchor, negatives) ?: return Float.NaN
        return s.mean + 0.5f * s.std
    }

    /**
     * Per-modality impostor distribution used both for the adaptive floor
     * (mean + 0.5σ → gate threshold) and for live z-score normalization
     * (#102). The stats describe the empirical noise floor between the
     * locked identity and known-impostor embeddings, so z = (rawSim − mean) / std
     * tells us how many σ above the noise floor a given candidate's match sits.
     */
    data class ImpostorStats(val mean: Float, val std: Float, val n: Int)

    /** Gallery variant: for each negative, scores `bestGallerySimilarity(neg, gallery)`. */
    private fun computeImpostorStats(
        gallery: List<FloatArray>,
        negatives: List<FloatArray>,
    ): ImpostorStats? {
        if (gallery.isEmpty() || negatives.isEmpty()) return null
        val sims = FloatArray(negatives.size) { i ->
            bestGallerySimilarity(negatives[i], gallery)
        }
        return finishStats(sims)
    }

    /** Single-anchor variant: for each negative, scores `cosineSimilarity(anchor, neg)`. */
    private fun computeImpostorStats(
        anchor: FloatArray?,
        negatives: List<FloatArray>,
    ): ImpostorStats? {
        if (anchor == null || negatives.isEmpty()) return null
        val sims = FloatArray(negatives.size) { i ->
            cosineSimilarity(anchor, negatives[i])
        }
        return finishStats(sims)
    }

    private fun finishStats(sims: FloatArray): ImpostorStats? {
        if (sims.isEmpty()) return null
        var sum = 0f
        for (s in sims) sum += s
        val mean = sum / sims.size
        var sqSum = 0f
        for (s in sims) sqSum += (s - mean) * (s - mean)
        val std = kotlin.math.sqrt(sqSum / sims.size)
        return ImpostorStats(mean, std, sims.size)
    }

    /** True when [candidate] is gated and ranked on OSNet: a person lock and a
     *  person candidate with OSNet embeddings on both sides. Same condition as
     *  `hasReId` in [scoreCandidate]. */
    private fun isOnReIdPath(candidate: TrackedObject): Boolean =
        lockedIsPerson && candidate.label == "person" &&
            lockedReIdEmbedding != null && candidate.reIdEmbedding != null

    /**
     * Effective appearance similarity for the override decisions in [processFrame]
     * — the raw value handed to [overridePasses]. Matches the OSNet-vs-MobileNetV3
     * split in [scoreCandidate] (`appearanceScore`): person-person comparisons
     * (both sides have OSNet) use OSNet cosine; everything else uses MobileNetV3
     * against the gallery.
     */
    private fun effectiveAppearanceSim(candidate: TrackedObject): Float {
        val hasReId = isOnReIdPath(candidate)
        return when {
            hasReId -> cosineSimilarity(lockedReIdEmbedding!!, candidate.reIdEmbedding!!).coerceIn(0f, 1f)
            hasEmbeddings && candidate.embedding != null ->
                bestGallerySimilarity(candidate.embedding!!).coerceIn(0f, 1f)
            else -> 0f
        }
    }

    /**
     * Similarities to the lock for [a] and [b] on each identity signal that BOTH
     * candidates have, as (signal name, sim of a, sim of b). Person-identity
     * signals first: face and OSNet re-ID, whichever the pair shares. MobileNetV3
     * is returned only when they share neither — it is blind to person-instance
     * identity, so it must not clear a pair that face/OSNet call a tie.
     * Used by the ratio test so it never compares across signals (#206).
     */
    private fun sharedIdentitySims(a: TrackedObject, b: TrackedObject): List<Triple<String, Float, Float>> {
        val out = ArrayList<Triple<String, Float, Float>>(2)
        val lockFace = lockedFaceEmbedding
        val aFace = a.faceEmbedding
        val bFace = b.faceEmbedding
        if (lockFace != null && aFace != null && bFace != null) {
            out.add(Triple("face",
                cosineSimilarity(lockFace, aFace).coerceIn(0f, 1f),
                cosineSimilarity(lockFace, bFace).coerceIn(0f, 1f)))
        }
        val lockReId = lockedReIdEmbedding
        val aReId = a.reIdEmbedding
        val bReId = b.reIdEmbedding
        if (lockedIsPerson && a.label == "person" && b.label == "person" &&
            lockReId != null && aReId != null && bReId != null) {
            out.add(Triple("reId",
                cosineSimilarity(lockReId, aReId).coerceIn(0f, 1f),
                cosineSimilarity(lockReId, bReId).coerceIn(0f, 1f)))
        }
        if (out.isNotEmpty()) return out
        val aEmb = a.embedding
        val bEmb = b.embedding
        if (hasEmbeddings && aEmb != null && bEmb != null) {
            out.add(Triple("mnv3",
                bestGallerySimilarity(aEmb).coerceIn(0f, 1f),
                bestGallerySimilarity(bEmb).coerceIn(0f, 1f)))
        }
        return out
    }

    /** Log to both logcat and session file. */
    private fun dualLog(level: Int, msg: String) {
        Log.println(level, TAG, msg)
        sessionLogger?.invoke(msg)
    }

    private fun fmtF(f: Float) = "%.3f".format(f)
    private fun fmtBox(b: RectF) = "[%.2f,%.2f,%.2f,%.2f]".format(b.left, b.top, b.right, b.bottom)
}
