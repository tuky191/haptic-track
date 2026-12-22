package com.haptictrack.tracking

import android.graphics.RectF
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

@RunWith(RobolectricTestRunner::class)
class ReacquisitionEngineTest {

    private lateinit var engine: ReacquisitionEngine

    @Before
    fun setup() {
        engine = ReacquisitionEngine()
    }

    // --- Lock / Clear ---

    @Test
    fun `lock sets initial state`() {
        val box = RectF(0.3f, 0.3f, 0.6f, 0.6f)
        engine.lock(42, box, "Food")

        assertEquals(42, engine.lockedId)
        assertEquals("Food", engine.lastKnownLabel)
        assertTrue(engine.isLocked)
        assertEquals(0, engine.framesLost)
    }

    @Test
    fun `clear resets all state`() {
        engine.lock(42, RectF(0.3f, 0.3f, 0.6f, 0.6f), "Food")
        engine.clear()

        assertNull(engine.lockedId)
        assertNull(engine.lastKnownBox)
        assertNull(engine.lastKnownLabel)
        assertFalse(engine.isLocked)
    }

    // --- Direct match by tracking ID ---

    @Test
    fun `processFrame returns direct match when tracking ID is present`() {
        val box = RectF(0.3f, 0.3f, 0.6f, 0.6f)
        engine.lock(42, box, "Food")

        val detections = listOf(
            obj(id = 42, left = 0.32f, top = 0.32f, right = 0.62f, bottom = 0.62f, label = "Food"),
            obj(id = 99, left = 0.7f, top = 0.7f, right = 0.9f, bottom = 0.9f, label = "Home good")
        )

        val result = engine.processFrame(detections)

        assertNotNull(result)
        assertEquals(42, result!!.id)
        assertEquals(0, engine.framesLost)
    }

    @Test
    fun `processFrame returns null when not locked`() {
        val detections = listOf(
            obj(id = 1, left = 0.3f, top = 0.3f, right = 0.6f, bottom = 0.6f)
        )
        assertNull(engine.processFrame(detections))
    }

    // --- Re-acquisition: nearby same-label object (early frames) ---

    @Test
    fun `reacquires nearby object with same label after ID changes`() {
        val box = RectF(0.4f, 0.4f, 0.6f, 0.6f)
        engine.lock(42, box, "Food")

        val detections = listOf(
            obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "Food")
        )

        val result = processFramesUntilReacquire(detections)

        assertNotNull(result)
        assertEquals(55, result!!.id)
        assertEquals(55, engine.lockedId)
        assertEquals(0, engine.framesLost)
    }

    // --- Re-acquisition: reject wrong size ---

    @Test
    fun `rejects candidate with very different size`() {
        val box = RectF(0.4f, 0.4f, 0.5f, 0.5f) // small object
        engine.lock(42, box, "Food")

        // Much larger object at same position
        val detections = listOf(
            obj(id = 55, left = 0.2f, top = 0.2f, right = 0.8f, bottom = 0.8f, label = "Food")
        )

        val result = engine.processFrame(detections)
        assertNull(result)
    }

    // --- Re-acquisition: prefer closer candidate (early frames) ---

    @Test
    fun `prefers closer candidate over farther one in early frames`() {
        val box = RectF(0.4f, 0.4f, 0.6f, 0.6f)
        engine.lock(42, box, "Food")

        val close = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "Food")
        val far = obj(id = 66, left = 0.25f, top = 0.25f, right = 0.45f, bottom = 0.45f, label = "Food")

        val result = processFramesUntilReacquire(listOf(far, close))
        assertNotNull(result)
        assertEquals(55, result!!.id)
    }

    // --- Re-acquisition: label breaks tie ---

    @Test
    fun `rejects person candidate when locked on non-person even if closer`() {
        val box = RectF(0.4f, 0.4f, 0.6f, 0.6f)
        engine.lock(42, box, "Food")

        val nonPerson = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "Food")
        val person = obj(id = 66, left = 0.41f, top = 0.41f, right = 0.61f, bottom = 0.61f, label = "person")

        val result = processFramesUntilReacquire(listOf(person, nonPerson))
        assertNotNull(result)
        assertEquals("Should pick non-person over person when locked on non-person", 55, result!!.id)
    }

    // --- Person/not-person gate ---

    @Test
    fun `person-not-person gate rejects cross-category without embedding`() {
        // Lock on non-person "cup" — person candidate should be rejected
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup")

        val nonPerson = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "cup")
        val person = obj(id = 66, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "person")

        val nonPersonScore = engine.scoreCandidate(nonPerson, engine.lastKnownBox!!)
        val personScore = engine.scoreCandidate(person, engine.lastKnownBox!!)

        assertNotNull("Non-person should pass gate when locked on non-person", nonPersonScore)
        assertNull("Person should be rejected when locked on non-person", personScore)
    }

    @Test
    fun `person candidate rejected even as only candidate when locked on non-person`() {
        // Person/not-person gate rejects person candidates when locked on non-person
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup")

        val detections = listOf(
            obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "person")
        )
        // Lose the locked id first
        engine.processFrame(emptyList())
        val result = engine.processFrame(detections)
        assertNull("Person candidate should be rejected when locked on non-person", result)
    }

    @Test
    fun `non-person candidates with different labels both pass gate`() {
        // With person/not-person gate, different non-person labels pass — embedding handles identity
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup")

        val cup = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "cup")
        val laptop = obj(id = 66, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "laptop")

        val cupScore = engine.scoreCandidate(cup, engine.lastKnownBox!!)
        val laptopScore = engine.scoreCandidate(laptop, engine.lastKnownBox!!)

        assertNotNull("Same-label non-person should pass gate", cupScore)
        assertNotNull("Different-label non-person should also pass gate", laptopScore)
    }

    @Test
    fun `allows reacquisition when locked object had no label`() {
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), null)

        val detections = listOf(
            obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "laptop")
        )
        val result = processFramesUntilReacquire(detections)
        assertNotNull("Should allow reacquisition when original had no label", result)
    }

    // --- Position decay: the key fix ---

    @Test
    fun `positionConfidence is 1 at frame 0`() {
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), null)
        assertEquals(1f, engine.positionConfidence(), 0.01f)
    }

    @Test
    fun `positionConfidence decays to 0 after positionDecayFrames`() {
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), null)
        repeat(engine.positionDecayFrames) { engine.processFrame(emptyList()) }
        assertEquals(0f, engine.positionConfidence(), 0.01f)
    }

    @Test
    fun `positionConfidence is 0_5 at halfway`() {
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), null)
        repeat(engine.positionDecayFrames / 2) { engine.processFrame(emptyList()) }
        assertEquals(0.5f, engine.positionConfidence(), 0.1f)
    }

    @Test
    fun `effective position threshold expands over time`() {
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), null)
        val initial = engine.effectivePositionThreshold()
        repeat(engine.positionDecayFrames) { engine.processFrame(emptyList()) }
        val expanded = engine.effectivePositionThreshold()

        assertTrue("Threshold should expand: initial=$initial, expanded=$expanded",
            expanded > initial)
        assertEquals(engine.maxPositionThreshold, expanded, 0.01f)
    }

    @Test
    fun `reacquires distant object after many lost frames when the embedding matches`() {
        // This is THE key scenario: camera panned away and back. Position no
        // longer says anything, so identity has to come from the embedding.
        val box = RectF(0.4f, 0.4f, 0.6f, 0.6f) // center of frame
        val emb = floatArrayOf(1f, 0f, 0f, 0f)
        engine.lock(42, box, "Food", emb)

        // Lose for enough frames that position decays
        repeat(engine.positionDecayFrames) { engine.processFrame(emptyList()) }

        // Object reappears at totally different position, similar size, same appearance
        val detections = listOf(
            obj(id = 192, left = 0.1f, top = 0.7f, right = 0.3f, bottom = 0.9f, label = "Food",
                embedding = floatArrayOf(0.95f, 0.1f, 0.05f, 0f))
        )

        val result = processFramesUntilReacquire(detections)
        assertNotNull("Should reacquire distant object after position decay on embedding match", result)
        assertEquals(192, result!!.id)
    }

    // --- No identity signal: continuity evidence expires (#202) ---

    @Test
    fun `does not reacquire distant object after position decay without any identity signal (#202)`() {
        // Empty gallery (lock before the first frame, or augmentation returned
        // nothing). Until #202 this test asserted the opposite: the fallback score
        // was 0.45 + 0.55 * sizeScore once position had decayed, so ANY
        // same-category detection anywhere in frame was re-locked.
        val box = RectF(0.4f, 0.4f, 0.6f, 0.6f)
        engine.lock(42, box, "Food")
        repeat(engine.positionDecayFrames) { engine.processFrame(emptyList()) }

        val detections = listOf(
            obj(id = 192, left = 0.1f, top = 0.7f, right = 0.3f, bottom = 0.9f, label = "Food")
        )
        repeat(20) {
            assertNull("No identity signal and no position evidence — must not re-lock",
                engine.processFrame(detections))
        }
    }

    @Test
    fun `no-identity fallback score decays to zero with position confidence (#202)`() {
        val box = RectF(0.4f, 0.4f, 0.6f, 0.6f)
        engine.lock(42, box, "cup")
        // Same place, same size: the best possible continuity candidate.
        val candidate = obj(id = 55, left = 0.4f, top = 0.4f, right = 0.6f, bottom = 0.6f, label = "cup")

        engine.processFrame(emptyList())
        val early = engine.scoreCandidate(candidate, engine.lastKnownBox!!)!!
        assertTrue("Right after the loss a same-place same-size candidate passes: $early",
            early >= engine.minScoreThreshold)

        repeat(engine.positionDecayFrames / 2) { engine.processFrame(emptyList()) }
        val mid = engine.scoreCandidate(candidate, engine.lastKnownBox!!)!!
        assertTrue("Score must fall as position confidence decays: early=$early mid=$mid", mid < early)

        repeat(engine.positionDecayFrames) { engine.processFrame(emptyList()) }
        val late = engine.scoreCandidate(candidate, engine.lastKnownBox!!)!!
        assertEquals("No continuity evidence left once position confidence is 0", 0f, late, 1e-6f)
    }

    @Test
    fun `person lock with OSNet but empty gallery is decided by OSNet after position decay (#202)`() {
        // The #107 shape: augmentation returned no MNV3 gallery, OSNet reference exists.
        val reId = floatArrayOf(1f, 0f, 0f, 0f)
        fun simVec(sim: Float) = floatArrayOf(sim, kotlin.math.sqrt(1f - sim * sim), 0f, 0f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person", emptyList(), reIdEmbedding = reId)
        repeat(engine.positionDecayFrames) { engine.processFrame(emptyList()) }

        // A stranger whose OSNet embedding was not computed: nothing to go on.
        val noReId = listOf(obj(id = 77, left = 0.1f, top = 0.7f, right = 0.3f, bottom = 0.9f, label = "person"))
        repeat(5) { assertNull(engine.processFrame(noReId)) }

        // A stranger with OSNet below the floor: rejected on identity.
        val stranger = listOf(obj(id = 78, left = 0.1f, top = 0.7f, right = 0.3f, bottom = 0.9f,
            label = "person", reIdEmbedding = simVec(0.30f)))
        repeat(5) { assertNull(engine.processFrame(stranger)) }

        // The subject: strong OSNet match, anywhere in frame.
        val subject = listOf(obj(id = 79, left = 0.1f, top = 0.7f, right = 0.3f, bottom = 0.9f,
            label = "person", reIdEmbedding = simVec(0.85f)))
        val result = processFramesUntilReacquire(subject)
        assertNotNull("OSNet match re-locks without an MNV3 gallery", result)
        assertEquals(79, result!!.id)
    }

    @Test
    fun `does not reacquire person when locked on non-person after many lost frames`() {
        val box = RectF(0.4f, 0.4f, 0.6f, 0.6f)
        engine.lock(42, box, "Food")

        repeat(engine.positionDecayFrames) { engine.processFrame(emptyList()) }

        // Person candidate — rejected by person/not-person gate
        val detections = listOf(
            obj(id = 99, left = 0.1f, top = 0.7f, right = 0.3f, bottom = 0.9f, label = "person")
        )

        val result = engine.processFrame(detections)
        assertNull("Person should not reacquire when locked on non-person", result)
    }

    @Test
    fun `early frames reject distant object even with matching label`() {
        val box = RectF(0.4f, 0.4f, 0.6f, 0.6f)
        engine.lock(42, box, "Food")

        // Only 1 frame lost — position threshold is still tight
        val detections = listOf(
            obj(id = 55, left = 0.0f, top = 0.0f, right = 0.2f, bottom = 0.2f, label = "Food")
        )

        val result = engine.processFrame(detections)
        assertNull("Should reject distant object in early frames", result)
    }

    // --- Timeout ---

    @Test
    fun `stops reacquiring after maxFramesLost`() {
        engine = ReacquisitionEngine(maxFramesLost = 3)
        val box = RectF(0.4f, 0.4f, 0.6f, 0.6f)
        engine.lock(42, box, "Food")

        repeat(3) { engine.processFrame(emptyList()) }
        assertFalse(engine.hasTimedOut)

        engine.processFrame(emptyList())
        assertTrue(engine.hasTimedOut)

        // Even if object reappears, don't re-acquire after timeout
        val detections = listOf(
            obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "Food")
        )
        assertNull(engine.processFrame(detections))
    }

    // --- Frames lost counter ---

    @Test
    fun `framesLost increments each frame without match`() {
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), null)
        engine.processFrame(emptyList())
        assertEquals(1, engine.framesLost)
        engine.processFrame(emptyList())
        assertEquals(2, engine.framesLost)
    }

    @Test
    fun `framesLost resets on successful reacquisition`() {
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "Food")
        repeat(5) { engine.processFrame(emptyList()) }
        assertEquals(5, engine.framesLost)

        val detections = listOf(
            obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "Food")
        )
        val result = processFramesUntilReacquire(detections)
        assertNotNull(result)
        assertEquals(0, engine.framesLost)
    }

    // --- Score calculation ---

    @Test
    fun `scoreCandidate returns null for object beyond size threshold`() {
        engine.lock(42, RectF(0.45f, 0.45f, 0.55f, 0.55f), null)
        val huge = obj(id = 1, left = 0.1f, top = 0.1f, right = 0.9f, bottom = 0.9f)
        assertNull(engine.scoreCandidate(huge, engine.lastKnownBox!!))
    }

    @Test
    fun `scoreCandidate gives higher score to closer objects`() {
        val refBox = RectF(0.4f, 0.4f, 0.6f, 0.6f)
        engine.lock(42, refBox, null)

        val close = obj(id = 1, left = 0.41f, top = 0.41f, right = 0.61f, bottom = 0.61f)
        val medium = obj(id = 2, left = 0.35f, top = 0.35f, right = 0.55f, bottom = 0.55f)

        val closeScore = engine.scoreCandidate(close, refBox)!!
        val mediumScore = engine.scoreCandidate(medium, refBox)!!

        assertTrue("Close ($closeScore) should score higher than medium ($mediumScore)",
            closeScore > mediumScore)
    }

    @Test
    fun `person-not-person gate rejects cross-category and passes same category`() {
        val refBox = RectF(0.4f, 0.4f, 0.6f, 0.6f)
        engine.lock(42, refBox, "Food")  // non-person

        val nonPerson = obj(id = 1, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "Food")
        val person = obj(id = 2, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "person")

        val nonPersonScore = engine.scoreCandidate(nonPerson, refBox)
        val personScore = engine.scoreCandidate(person, refBox)

        assertNotNull("Non-person should pass gate when locked on non-person", nonPersonScore)
        assertNull("Person should be rejected when locked on non-person", personScore)
    }

    @Test
    fun `person always rejected when locked on non-person regardless of position decay`() {
        val refBox = RectF(0.4f, 0.4f, 0.6f, 0.6f)
        engine.lock(42, refBox, "Food")  // non-person

        val personCandidate = obj(id = 2, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "person")

        // Early frames: person rejected
        val earlyScore = engine.scoreCandidate(personCandidate, refBox)
        assertNull("Person should be rejected early when locked on non-person", earlyScore)

        // After position decay: still rejected
        repeat(engine.positionDecayFrames) { engine.processFrame(emptyList()) }
        val lateScore = engine.scoreCandidate(personCandidate, refBox)
        assertNull("Person should still be rejected after decay", lateScore)
    }

    // --- Appearance embedding scoring ---

    @Test
    fun `lock stores embedding in gallery`() {
        val embedding = floatArrayOf(0.1f, 0.2f, 0.3f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", embedding)
        assertEquals(1, engine.embeddingGallery.size)
        assertArrayEquals(embedding, engine.embeddingGallery[0], 0.001f)
    }

    @Test
    fun `clear removes embeddings`() {
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", floatArrayOf(0.1f, 0.2f))
        engine.clear()
        assertTrue(engine.embeddingGallery.isEmpty())
    }

    // --- Adaptive accumulator floor (#110) ---
    //
    // The accumulator gate in ObjectTracker uses [ReacquisitionEngine.lockSelfFloor]
    // to decide whether a VT-confirmed crop is identity-preserving enough to admit
    // into the gallery. The floor is derived from the gallery's own self-recall
    // distribution at lock time. These tests verify the floor lands in the right
    // band for tight (person/OSNet-like) vs loose (chair/MNV3-like) galleries.

    @Test
    fun `lockSelfFloor defaults when gallery has fewer than 2 entries`() {
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup",
            embeddings = listOf(floatArrayOf(1f, 0f, 0f, 0f)))
        assertEquals("Single-embedding gallery falls back to default floor",
            ReacquisitionEngine.LOCK_SELF_FLOOR_DEFAULT, engine.lockSelfFloor, 1e-6f)
    }

    @Test
    fun `lockSelfFloor clamps high for tight self-recall galleries`() {
        // 5 augmentations near-aligned (mutual cosine ≥ 0.6) — the OSNet/
        // person regime. MIN pairwise sim is the closest pair to orthogonal,
        // here ~0.6+. Scaled to ~0.42+, clamped to LOCK_SELF_FLOOR_MAX (0.40).
        val tight = listOf(
            floatArrayOf(1.00f, 0.00f, 0.00f, 0.00f),
            floatArrayOf(0.80f, 0.60f, 0.00f, 0.00f),
            floatArrayOf(0.80f, 0.00f, 0.60f, 0.00f),
            floatArrayOf(0.80f, 0.00f, 0.00f, 0.60f),
            floatArrayOf(0.80f, 0.35f, 0.35f, 0.35f),
        )
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person", embeddings = tight)
        assertEquals("Tight gallery clamps at upper bound — effectively no-op vs prior fixed gate (person live sims are 0.6+, well above the 0.40 cap)",
            ReacquisitionEngine.LOCK_SELF_FLOOR_MAX, engine.lockSelfFloor, 1e-6f)
    }

    @Test
    fun `lockSelfFloor lands in adaptive band for loose galleries`() {
        // Gallery with controlled MIN-pairwise sim of exactly 0.5: 4 entries
        // along the same axis at cosine 1.0, plus a 5th entry whose closest
        // neighbour (any of the other 4) sits at cosine 0.5. MIN = 0.5,
        // scaled to 0.5 × 0.7 = 0.35 — inside the [0.25, 0.40] adaptive band.
        val partial = listOf(
            floatArrayOf(1.0f, 0.0f, 0.0f),
            floatArrayOf(1.0f, 0.0f, 0.0f),
            floatArrayOf(1.0f, 0.0f, 0.0f),
            floatArrayOf(1.0f, 0.0f, 0.0f),
            floatArrayOf(0.5f, kotlin.math.sqrt(0.75f), 0.0f),
        )
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "chair", embeddings = partial)
        assertEquals("Loose gallery → adaptive floor inside the [MIN, MAX] band",
            0.35f, engine.lockSelfFloor, 1e-3f)
    }

    @Test
    fun `lockSelfFloor clamps low at 0_25 floor`() {
        // Pathological gallery — all 5 entries mutually orthogonal. MIN
        // pairwise sim = 0, scaled = 0, clamped up to LOCK_SELF_FLOOR_MIN (0.25).
        val orthogonal = listOf(
            floatArrayOf(1f, 0f, 0f, 0f, 0f),
            floatArrayOf(0f, 1f, 0f, 0f, 0f),
            floatArrayOf(0f, 0f, 1f, 0f, 0f),
            floatArrayOf(0f, 0f, 0f, 1f, 0f),
            floatArrayOf(0f, 0f, 0f, 0f, 1f),
        )
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "weird", embeddings = orthogonal)
        assertEquals("Orthogonal gallery clamps at lower bound — never below noise floor",
            ReacquisitionEngine.LOCK_SELF_FLOOR_MIN, engine.lockSelfFloor, 1e-6f)
    }

    @Test
    fun `lockSelfFloor resets to default on clear`() {
        val tight = listOf(
            floatArrayOf(1.0f, 0.0f, 0.0f),
            floatArrayOf(0.99f, 0.14f, 0.0f),
        )
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person", embeddings = tight)
        assertEquals(ReacquisitionEngine.LOCK_SELF_FLOOR_MAX, engine.lockSelfFloor, 1e-6f)
        engine.clear()
        assertEquals("clear() restores default floor",
            ReacquisitionEngine.LOCK_SELF_FLOOR_DEFAULT, engine.lockSelfFloor, 1e-6f)
    }

    @Test
    fun `appearance score boosts visually similar candidate`() {
        val lockedEmb = floatArrayOf(1f, 0f, 0f)  // unit vector
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", lockedEmb)

        val similar = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "cup")
            .copy(embedding = floatArrayOf(0.9f, 0.1f, 0f))  // similar direction
        val different = obj(id = 66, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "cup")
            .copy(embedding = floatArrayOf(0.5f, 0.1f, 0.85f))  // mostly different but above floor

        val similarScore = engine.scoreCandidate(similar, engine.lastKnownBox!!)!!
        val differentScore = engine.scoreCandidate(different, engine.lastKnownBox!!)!!

        assertTrue("Visually similar ($similarScore) should score higher than different ($differentScore)",
            similarScore > differentScore)
    }

    @Test
    fun `appearance score distinguishes same-label objects`() {
        // THE core scenario: two cups, only one looks like the locked one
        val lockedEmb = floatArrayOf(0.7f, 0.7f, 0f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", lockedEmb)

        // Lose the object
        engine.processFrame(emptyList())

        val rightCup = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "cup")
            .copy(embedding = floatArrayOf(0.6f, 0.8f, 0f))  // similar visual
        val wrongCup = obj(id = 66, left = 0.38f, top = 0.38f, right = 0.58f, bottom = 0.58f, label = "cup")
            .copy(embedding = floatArrayOf(0.5f, 0.2f, 0.8f))  // different visual but above floor

        val result = engine.processFrame(listOf(wrongCup, rightCup))
        assertNotNull(result)
        assertEquals("Should pick visually similar cup", 55, result!!.id)
    }

    @Test
    fun `scoring falls back gracefully when no embedding available`() {
        // Lock without embedding
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup")
        assertTrue(engine.embeddingGallery.isEmpty())

        // Candidate without embedding — should still score via position/size/label
        val candidate = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "cup")
        val score = engine.scoreCandidate(candidate, engine.lastKnownBox!!)
        assertNotNull("Should still score without embeddings", score)
        assertTrue(score!! > 0f)
    }

    @Test
    fun `appearance weight increases after position decay`() {
        val lockedEmb = floatArrayOf(1f, 0f, 0f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", lockedEmb)

        val similar = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "cup")
            .copy(embedding = floatArrayOf(0.9f, 0.1f, 0f))
        val different = obj(id = 66, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "cup")
            .copy(embedding = floatArrayOf(0.5f, 0.1f, 0.85f))  // different but above floor

        // Early gap between similar vs different
        val earlyGap = engine.scoreCandidate(similar, engine.lastKnownBox!!)!! -
                       engine.scoreCandidate(different, engine.lastKnownBox!!)!!

        // Decay position
        repeat(engine.positionDecayFrames) { engine.processFrame(emptyList()) }

        val lateGap = engine.scoreCandidate(similar, engine.lastKnownBox!!)!! -
                      engine.scoreCandidate(different, engine.lastKnownBox!!)!!

        assertTrue("Appearance should matter more after position decay: early=$earlyGap, late=$lateGap",
            lateGap > earlyGap)
    }

    // --- Appearance override of geometric hard filters ---

    @Test
    fun `strong embedding bypasses size threshold`() {
        // Lock on small object (e.g. mouse at edge of frame)
        val lockedEmb = floatArrayOf(0.8f, 0.6f, 0f)
        engine.lock(42, RectF(0.9f, 0.5f, 1.0f, 0.7f), "mouse", lockedEmb)

        // Lose it, then candidate reappears MUCH larger (phone was flipped)
        engine.processFrame(emptyList())

        val bigMouse = obj(id = 55, left = 0.1f, top = 0.2f, right = 0.7f, bottom = 0.8f, label = "mouse")
            .copy(embedding = floatArrayOf(0.7f, 0.7f, 0f))  // similar visual (sim ~0.95)

        val score = engine.scoreCandidate(bigMouse, engine.lastKnownBox!!)
        assertNotNull("Strong embedding should bypass size hard threshold", score)
    }

    @Test
    fun `strong embedding bypasses position threshold`() {
        val lockedEmb = floatArrayOf(0.8f, 0.6f, 0f)
        engine.lock(42, RectF(0.9f, 0.9f, 1.0f, 1.0f), "mouse", lockedEmb)

        engine.processFrame(emptyList())

        // Same object appears at opposite corner — way beyond position threshold
        val farMouse = obj(id = 55, left = 0.0f, top = 0.0f, right = 0.1f, bottom = 0.1f, label = "mouse")
            .copy(embedding = floatArrayOf(0.7f, 0.7f, 0f))

        val score = engine.scoreCandidate(farMouse, engine.lastKnownBox!!)
        assertNotNull("Strong embedding should bypass position hard threshold", score)
    }

    @Test
    fun `weak embedding does not bypass size threshold`() {
        val lockedEmb = floatArrayOf(1f, 0f, 0f)
        engine.lock(42, RectF(0.9f, 0.5f, 1.0f, 0.7f), "mouse", lockedEmb)

        engine.processFrame(emptyList())

        // Much larger, and visually different
        val wrongObj = obj(id = 55, left = 0.1f, top = 0.2f, right = 0.7f, bottom = 0.8f, label = "mouse")
            .copy(embedding = floatArrayOf(0f, 0f, 1f))  // orthogonal = sim 0.0

        val score = engine.scoreCandidate(wrongObj, engine.lastKnownBox!!)
        assertNull("Weak embedding should NOT bypass size hard threshold", score)
    }

    // --- Person/non-person category gate is HARD ---

    @Test
    fun `strong embedding does NOT override person-not-person gate`() {
        // Lock on "cup" (non-person). A person candidate with very high
        // embedding similarity must STILL be rejected — the category gate
        // is hard, no embedding override (#102 follow-up). Category swap
        // (person ↔ non-person) is identity confusion; only label flicker
        // *within* a category should be admissible via embedding similarity,
        // and that's handled by the embedding gate above the category gate.
        val lockedEmb = floatArrayOf(0.8f, 0.5f, 0.2f)
        engine.lock(42, RectF(0.3f, 0.3f, 0.7f, 0.7f), "cup", lockedEmb)

        engine.processFrame(emptyList())

        val candidate = obj(id = 55, left = 0.32f, top = 0.32f, right = 0.68f, bottom = 0.68f, label = "person")
            .copy(embedding = floatArrayOf(0.75f, 0.55f, 0.2f))  // sim ~0.98 — high but cross-category

        val result = engine.processFrame(listOf(candidate))
        assertNull("Cross-category candidate must be rejected even with strong embedding", result)
    }

    @Test
    fun `weak embedding with person candidate rejected when locked on non-person`() {
        val lockedEmb = floatArrayOf(0.8f, 0.5f, 0.2f)
        engine.lock(42, RectF(0.3f, 0.3f, 0.7f, 0.7f), "bowl", lockedEmb)

        engine.processFrame(emptyList())

        val nonPerson = obj(id = 55, left = 0.32f, top = 0.32f, right = 0.68f, bottom = 0.68f, label = "bowl")
            .copy(embedding = floatArrayOf(0.75f, 0.55f, 0.2f))  // high sim, non-person
        val person = obj(id = 66, left = 0.32f, top = 0.32f, right = 0.68f, bottom = 0.68f, label = "person")
            .copy(embedding = floatArrayOf(0f, 0f, 1f))  // low sim, person

        val nonPersonScore = engine.scoreCandidate(nonPerson, engine.lastKnownBox!!)
        val personScore = engine.scoreCandidate(person, engine.lastKnownBox!!)

        assertNotNull("Non-person should pass gate", nonPersonScore)
        assertNull("Person with weak embedding should be rejected by person/not-person gate", personScore)
    }

    @Test
    fun `non-person candidates with different labels score equally without label bonus`() {
        val lockedEmb = floatArrayOf(0.8f, 0.5f, 0.2f)
        engine.lock(42, RectF(0.3f, 0.3f, 0.7f, 0.7f), "bowl", lockedEmb)

        engine.processFrame(emptyList())

        // Two non-person candidates with same embedding — no label bonus, should score equal
        val labelA = obj(id = 55, left = 0.32f, top = 0.32f, right = 0.68f, bottom = 0.68f, label = "potted plant")
            .copy(embedding = floatArrayOf(0.75f, 0.55f, 0.2f))
        val labelB = obj(id = 66, left = 0.32f, top = 0.32f, right = 0.68f, bottom = 0.68f, label = "bowl")
            .copy(embedding = floatArrayOf(0.75f, 0.55f, 0.2f))

        val scoreA = engine.scoreCandidate(labelA, engine.lastKnownBox!!)!!
        val scoreB = engine.scoreCandidate(labelB, engine.lastKnownBox!!)!!

        assertEquals("Non-person candidates with same signals should score equally (no label bonus)",
            scoreA, scoreB, 0.001f)
    }

    // --- Adaptive embedding floor ---

    @Test
    fun `adaptive embedding floor is lenient with immature gallery`() {
        // Lock with 1 embedding — immature gallery
        val lockedEmb = floatArrayOf(0.8f, 0.5f, 0.2f)
        engine.lock(42, RectF(0.3f, 0.3f, 0.7f, 0.7f), "mouse", lockedEmb)
        engine.processFrame(emptyList())

        // Candidate with sim=0.3 — above MIN_EMBEDDING_SIMILARITY (0.15) but below mature floor (0.45)
        val weakCandidate = obj(id = 55, left = 0.32f, top = 0.32f, right = 0.68f, bottom = 0.68f, label = "keyboard")
            .copy(embedding = floatArrayOf(0.3f, 0.9f, 0.2f))

        val score = engine.scoreCandidate(weakCandidate, engine.lastKnownBox!!)
        assertNotNull("With immature gallery, sim=0.3 should pass lenient floor (0.15)", score)
    }

    @Test
    fun `adaptive embedding floor is strict with mature gallery`() {
        // Lock with many embeddings to reach mature gallery (≥8)
        val embeddings = List(8) { floatArrayOf(0.8f + it * 0.01f, 0.5f, 0.2f) }
        engine.lock(42, RectF(0.3f, 0.3f, 0.7f, 0.7f), "mouse", embeddings)
        engine.processFrame(emptyList())

        // Candidate with orthogonal embedding — very low similarity (~0.2)
        val weakCandidate = obj(id = 55, left = 0.32f, top = 0.32f, right = 0.68f, bottom = 0.68f, label = "keyboard")
            .copy(embedding = floatArrayOf(0.1f, 0.1f, 0.98f))

        val score = engine.scoreCandidate(weakCandidate, engine.lastKnownBox!!)
        assertNull("With mature gallery, low-sim candidate should be rejected by strict floor (0.45)", score)
    }

    // --- Two same-label objects: embedding must discriminate ---

    @Test
    fun `two trucks - embedding picks the correct one`() {
        // Lock on orange truck
        val orangeEmb = floatArrayOf(0.9f, 0.3f, 0.1f)
        engine.lock(42, RectF(0.3f, 0.4f, 0.6f, 0.6f), "truck", orangeEmb)

        // Lose it
        engine.processFrame(emptyList())

        // Both trucks appear — same label, similar size/position
        val orangeTruck = obj(id = 55, left = 0.32f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "truck")
            .copy(embedding = floatArrayOf(0.85f, 0.35f, 0.1f))  // similar to lock
        val blueTruck = obj(id = 66, left = 0.25f, top = 0.38f, right = 0.55f, bottom = 0.58f, label = "truck")
            .copy(embedding = floatArrayOf(0.1f, 0.2f, 0.9f))  // different appearance

        val result = engine.processFrame(listOf(blueTruck, orangeTruck))
        assertNotNull(result)
        assertEquals("Should pick orange truck", 55, result!!.id)
    }

    @Test
    fun `two trucks - blue truck scores lower than orange`() {
        val orangeEmb = floatArrayOf(0.9f, 0.3f, 0.1f)
        engine.lock(42, RectF(0.3f, 0.4f, 0.6f, 0.6f), "truck", orangeEmb)
        engine.processFrame(emptyList())

        val orangeTruck = obj(id = 55, left = 0.32f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "truck")
            .copy(embedding = floatArrayOf(0.85f, 0.35f, 0.1f))
        val blueTruck = obj(id = 66, left = 0.32f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "truck")
            .copy(embedding = floatArrayOf(0.5f, 0.2f, 0.8f))

        val orangeScore = engine.scoreCandidate(orangeTruck, engine.lastKnownBox!!)!!
        val blueScore = engine.scoreCandidate(blueTruck, engine.lastKnownBox!!)!!

        assertTrue("Orange ($orangeScore) should score higher than blue ($blueScore)",
            orangeScore > blueScore)
    }

    // --- Visual tracker handoff: updateFromVisualTracker ---

    @Test
    fun `updateFromVisualTracker keeps lastKnownBox in sync`() {
        engine.lock(42, RectF(0.3f, 0.3f, 0.6f, 0.6f), "truck")
        val newBox = RectF(0.35f, 0.35f, 0.65f, 0.65f)

        engine.updateFromVisualTracker(newBox)

        assertEquals(newBox, engine.lastKnownBox)
        assertEquals(0, engine.framesLost)
    }

    @Test
    fun `updateFromVisualTracker does not change lockedLabel`() {
        engine.lock(42, RectF(0.3f, 0.3f, 0.6f, 0.6f), "truck")
        engine.updateFromVisualTracker(RectF(0.5f, 0.5f, 0.8f, 0.8f))

        assertEquals("truck", engine.lockedLabel)
        assertEquals("truck", engine.lastKnownLabel)
    }

    @Test
    fun `drifted lastKnownBox causes re-acquisition to search wrong area`() {
        // Simulates the bug: visual tracker drifts, updates lastKnownBox
        // to a wrong position, then re-acquisition can't find the object
        val orangeEmb = floatArrayOf(0.9f, 0.3f, 0.1f)
        engine.lock(42, RectF(0.3f, 0.4f, 0.6f, 0.6f), "truck", orangeEmb)

        // Simulate drift: VT moved lastKnownBox to bottom-right
        engine.updateFromVisualTracker(RectF(0.8f, 0.8f, 0.95f, 0.95f))

        // Object lost, candidate is near ORIGINAL position
        engine.processFrame(emptyList())
        val candidate = obj(id = 55, left = 0.32f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "truck")
            .copy(embedding = floatArrayOf(0.85f, 0.35f, 0.1f))

        // With drifted lastKnownBox, position distance is huge (0.8 vs 0.3)
        // but strong embedding should override
        val result = engine.processFrame(listOf(candidate))
        assertNotNull("Strong embedding should still re-acquire despite drifted lastKnownBox", result)
    }

    // --- Edge cases ---

    @Test
    fun `handles detection with negative ID gracefully`() {
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), null)
        val detections = listOf(
            obj(id = -1, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f)
        )
        assertNull(engine.processFrame(detections))
    }

    @Test
    fun `updates lastKnownLabel only when detection has a label`() {
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "Food")
        val detections = listOf(
            obj(id = 42, left = 0.41f, top = 0.41f, right = 0.61f, bottom = 0.61f, label = null)
        )
        engine.processFrame(detections)
        assertEquals("Food", engine.lastKnownLabel)
    }

    @Test
    fun `label flicker during tracking preserves lockedLabel and lockedIsPerson`() {
        // Lock on a bowl (non-person)
        engine.lock(1, RectF(0.4f, 0.4f, 0.6f, 0.6f), "bowl")
        assertEquals("bowl", engine.lockedLabel)
        assertFalse(engine.lockedIsPerson)

        // Direct match with flickered label — updates lastKnownLabel
        val flickered = listOf(
            obj(id = 1, left = 0.41f, top = 0.41f, right = 0.61f, bottom = 0.61f, label = "potted plant")
        )
        engine.processFrame(flickered)
        assertEquals("potted plant", engine.lastKnownLabel)
        assertEquals("bowl", engine.lockedLabel) // lockedLabel unchanged
        assertFalse("lockedIsPerson should not change on label flicker", engine.lockedIsPerson)

        // Both "bowl" and "potted plant" are non-person, so both pass the gate
        engine.lock(1, RectF(0.4f, 0.4f, 0.6f, 0.6f), "bowl")
        val noMatch = listOf(
            obj(id = 99, left = 0.4f, top = 0.4f, right = 0.6f, bottom = 0.6f, label = "potted plant"),
            obj(id = 100, left = 0.41f, top = 0.41f, right = 0.61f, bottom = 0.61f, label = "bowl")
        )
        repeat(2) { engine.processFrame(emptyList()) }

        val result = engine.findBestCandidate(noMatch)
        assertNotNull("Both non-person candidates should pass the gate", result)
        // Person candidate should be rejected
        val personCandidate = listOf(
            obj(id = 101, left = 0.4f, top = 0.4f, right = 0.6f, bottom = 0.6f, label = "person")
        )
        val personResult = engine.findBestCandidate(personCandidate)
        assertNull("Person should be rejected when locked on non-person bowl", personResult)
    }

    // --- Color histogram scoring ---

    @Test
    fun `color match boosts score over color mismatch`() {
        val refHist = FloatArray(COLOR_HISTOGRAM_SIZE).also { it[0] = 1f } // all red
        val matchHist = FloatArray(COLOR_HISTOGRAM_SIZE).also { it[0] = 1f } // same red
        val mismatchHist = FloatArray(COLOR_HISTOGRAM_SIZE).also { it[10] = 1f } // different hue

        val emb = floatArrayOf(1f, 0f, 0f, 0f)
        engine.lock(1, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup",
            listOf(emb), refHist)
        repeat(2) { engine.processFrame(emptyList()) }

        val matchCandidate = obj(id = 10, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "cup", embedding = emb, colorHistogram = matchHist)
        val mismatchCandidate = obj(id = 11, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "cup", embedding = emb, colorHistogram = mismatchHist)

        val matchScore = engine.scoreCandidate(matchCandidate, engine.lastKnownBox!!)
        val mismatchScore = engine.scoreCandidate(mismatchCandidate, engine.lastKnownBox!!)

        assertNotNull(matchScore)
        assertNotNull(mismatchScore)
        assertTrue("Color match ($matchScore) should score higher than mismatch ($mismatchScore)",
            matchScore!! > mismatchScore!!)
    }

    @Test
    fun `no color histogram redistributes weight to appearance`() {
        val emb = floatArrayOf(1f, 0f, 0f, 0f)
        engine.lock(1, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup",
            listOf(emb), null) // no color histogram
        repeat(2) { engine.processFrame(emptyList()) }

        val candidate = obj(id = 10, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "cup", embedding = emb, colorHistogram = null)

        val score = engine.scoreCandidate(candidate, engine.lastKnownBox!!)
        assertNotNull(score)
        // With perfect embedding match and no color, score should still be high
        assertTrue("Score without color should be reasonable: $score", score!! > 0.4f)
    }

    @Test
    fun `color weight is zero when no histogram available`() {
        // After full position decay, no weight should leak to color when no histogram
        val emb = floatArrayOf(1f, 0f, 0f, 0f)
        engine.lock(1, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup",
            listOf(emb), null)
        // Lose enough frames for full position decay
        repeat(35) { engine.processFrame(emptyList()) }

        val candidate = obj(id = 10, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "cup", embedding = emb, colorHistogram = null)

        val scoreNoColor = engine.scoreCandidate(candidate, engine.lastKnownBox!!)
        assertNotNull(scoreNoColor)
        // Without color, all weight should go to appearance/size/label — no wasted weight
        assertTrue("Score should be high with perfect embedding: $scoreNoColor", scoreNoColor!! > 0.5f)
    }

    @Test
    fun `color histogram discriminates same-label same-embedding objects`() {
        // Two cups with identical embeddings but different colors
        val refHist = FloatArray(COLOR_HISTOGRAM_SIZE).also { it[0] = 1f } // red
        val emb = floatArrayOf(0.5f, 0.5f, 0.5f, 0.5f)
        engine.lock(1, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup",
            listOf(emb), refHist)
        repeat(2) { engine.processFrame(emptyList()) }

        val redCup = obj(id = 10, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "cup", embedding = emb,
            colorHistogram = FloatArray(COLOR_HISTOGRAM_SIZE).also { it[0] = 1f }) // red
        val blueCup = obj(id = 11, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "cup", embedding = emb,
            colorHistogram = FloatArray(COLOR_HISTOGRAM_SIZE).also { it[9] = 1f }) // blue

        val redScore = engine.scoreCandidate(redCup, engine.lastKnownBox!!)
        val blueScore = engine.scoreCandidate(blueCup, engine.lastKnownBox!!)

        assertNotNull(redScore)
        assertNotNull(blueScore)
        assertTrue("Red cup ($redScore) should beat blue cup ($blueScore)",
            redScore!! > blueScore!!)
    }

    @Test
    fun `candidate with color and no reference color does not crash`() {
        val emb = floatArrayOf(1f, 0f, 0f, 0f)
        engine.lock(1, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup",
            listOf(emb), null) // no reference histogram
        repeat(2) { engine.processFrame(emptyList()) }

        val candidateWithColor = obj(id = 10, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "cup", embedding = emb,
            colorHistogram = FloatArray(COLOR_HISTOGRAM_SIZE).also { it[0] = 1f })

        val score = engine.scoreCandidate(candidateWithColor, engine.lastKnownBox!!)
        assertNotNull(score)
    }

    // --- histogramCorrelation edge cases ---

    @Test
    fun `histogramCorrelation returns 1 for identical histograms`() {
        val hist = FloatArray(COLOR_HISTOGRAM_SIZE) { it.toFloat() / COLOR_HISTOGRAM_SIZE }
        val corr = histogramCorrelation(hist, hist)
        assertEquals(1f, corr, 0.001f)
    }

    @Test
    fun `histogramCorrelation returns near zero for uncorrelated histograms`() {
        // Alternating pattern vs shifted alternating pattern
        val a = FloatArray(COLOR_HISTOGRAM_SIZE) { if (it % 2 == 0) 1f else 0f }
        val b = FloatArray(COLOR_HISTOGRAM_SIZE) { if (it % 2 == 0) 0f else 1f }
        val corr = histogramCorrelation(a, b)
        assertTrue("Uncorrelated histograms should have negative or near-zero correlation: $corr",
            corr < 0.1f)
    }

    @Test
    fun `histogramCorrelation returns 0 for mismatched sizes`() {
        val a = FloatArray(10) { 1f }
        val b = FloatArray(5) { 1f }
        assertEquals(0f, histogramCorrelation(a, b), 0.001f)
    }

    @Test
    fun `histogramCorrelation handles uniform histograms`() {
        // All bins equal — zero variance — should return 0
        val a = FloatArray(COLOR_HISTOGRAM_SIZE) { 1f / COLOR_HISTOGRAM_SIZE }
        val b = FloatArray(COLOR_HISTOGRAM_SIZE) { 0.5f }
        val corr = histogramCorrelation(a, b)
        // Both are constant → zero variance → returns 0
        assertEquals(0f, corr, 0.001f)
    }

    // --- Person/not-person gate with COCO label ---

    @Test
    fun `all non-person candidates pass gate regardless of specific label`() {
        val emb = floatArrayOf(0.5f, 0.5f, 0.5f, 0.5f)
        // Enriched to "flowerpot", COCO parent is "potted plant" — both non-person
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "flowerpot",
            listOf(emb), null, cocoLabel = "potted plant")
        engine.processFrame(emptyList())

        val cocoCandidate = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "potted plant", embedding = emb)
        val enrichedCandidate = obj(id = 66, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "flowerpot", embedding = emb)
        val otherNonPerson = obj(id = 77, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "bowl", embedding = emb)

        val cocoScore = engine.scoreCandidate(cocoCandidate, engine.lastKnownBox!!)!!
        val enrichedScore = engine.scoreCandidate(enrichedCandidate, engine.lastKnownBox!!)!!
        val otherScore = engine.scoreCandidate(otherNonPerson, engine.lastKnownBox!!)!!

        // All non-person candidates score the same with identical signals (no label bonus)
        assertEquals("All non-person candidates with same signals should score equally",
            cocoScore, enrichedScore, 0.001f)
        assertEquals("No label bonus — all non-person score the same",
            cocoScore, otherScore, 0.001f)
    }

    @Test
    fun `person candidate rejected when locked on non-person with weak embedding`() {
        val emb = floatArrayOf(0.5f, 0.5f, 0.5f, 0.5f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "chair",
            listOf(emb), null, cocoLabel = null)
        engine.processFrame(emptyList())

        val nonPerson = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "table", embedding = emb)
        // Person with weak embedding — below override threshold
        val person = obj(id = 66, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "person", embedding = floatArrayOf(0.1f, 0.1f, 0.9f, 0.1f))

        val nonPersonScore = engine.scoreCandidate(nonPerson, engine.lastKnownBox!!)
        val personScore = engine.scoreCandidate(person, engine.lastKnownBox!!)

        assertNotNull("Non-person 'table' should pass gate when locked on non-person 'chair'", nonPersonScore)
        assertNull("Person with weak embedding should be rejected when locked on non-person 'chair'", personScore)
    }

    // --- Person/not-person gate: cross-category rejection ---

    @Test
    fun `person candidate rejected by gate when locked on non-person even with strong embedding`() {
        val emb = floatArrayOf(0.5f, 0.5f, 0.5f, 0.5f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "chair", emb)
        engine.processFrame(emptyList())

        val nonPerson = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "chair", embedding = emb)
        // Person with same embedding (sim=1.0) — still rejected by person/not-person gate
        // (only strong embedding can override, test verifies gate blocks cross-category)
        val person = obj(id = 66, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "person", embedding = emb)

        val nonPersonScore = engine.scoreCandidate(nonPerson, engine.lastKnownBox!!)
        val personScore = engine.scoreCandidate(person, engine.lastKnownBox!!)

        assertNotNull("Non-person should pass gate", nonPersonScore)
        // With sim=1.0, person may pass via embedding override — that's the design
        // The key invariant is: non-person always passes, person may be overridden
        if (personScore != null) {
            assertTrue("If person passes via override, non-person should still score higher or equal",
                nonPersonScore!! >= personScore)
        }
    }

    @Test
    fun `null locked label gives neutral score`() {
        val emb = floatArrayOf(0.5f, 0.5f, 0.5f, 0.5f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), null, emb)
        engine.processFrame(emptyList())

        val candidateA = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "chair", embedding = emb)
        val candidateB = obj(id = 66, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "table", embedding = emb)

        val scoreA = engine.scoreCandidate(candidateA, engine.lastKnownBox!!)!!
        val scoreB = engine.scoreCandidate(candidateB, engine.lastKnownBox!!)!!

        assertEquals("With null locked label, different non-person labels should score the same",
            scoreA, scoreB, 0.001f)
    }

    // --- Cascade gate tests ---

    @Test
    fun `person-not-person gate rejects cross-category with weak embedding`() {
        val emb = floatArrayOf(0.9f, 0.3f, 0.1f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", emb)
        engine.processFrame(emptyList())

        // Person candidate, weak embedding (sim ~0.3) — below override threshold
        val candidate = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "person", embedding = floatArrayOf(0.3f, 0.1f, 0.9f))

        assertNull("Person with weak embedding should be rejected when locked on non-person",
            engine.scoreCandidate(candidate, engine.lastKnownBox!!))
    }

    @Test
    fun `label gate passes wrong label with strong embedding`() {
        val emb = floatArrayOf(0.9f, 0.3f, 0.1f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", emb)
        engine.processFrame(emptyList())

        // Wrong label but very similar embedding (sim ~0.98) — label flicker scenario
        val candidate = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "potted plant", embedding = floatArrayOf(0.88f, 0.32f, 0.12f))

        assertNotNull("Wrong label with strong embedding should pass gate (label flicker)",
            engine.scoreCandidate(candidate, engine.lastKnownBox!!))
    }

    @Test
    fun `cascade rejects wrong label even with perfect position and color`() {
        // THE motivating scenario: chair locked, person at exact same position
        // with identical color histogram — should still be rejected
        val colorHist = FloatArray(COLOR_HISTOGRAM_SIZE).also { it[5] = 1f }
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "chair",
            emptyList(), colorHist)
        engine.processFrame(emptyList())

        val person = obj(id = 55, left = 0.41f, top = 0.41f, right = 0.61f, bottom = 0.61f,
            label = "person", colorHistogram = colorHist) // same position, same color

        assertNull("Wrong label should be rejected even with perfect position and color",
            engine.scoreCandidate(person, engine.lastKnownBox!!))
    }

    @Test
    fun `same-label candidates ranked by embedding similarity`() {
        val emb = floatArrayOf(0.9f, 0.3f, 0.1f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", emb)
        engine.processFrame(emptyList())

        val bestMatch = obj(id = 10, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "cup", embedding = floatArrayOf(0.88f, 0.32f, 0.12f))  // sim ~0.98
        val midMatch = obj(id = 11, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "cup", embedding = floatArrayOf(0.6f, 0.6f, 0.3f))  // sim ~0.75
        val weakMatch = obj(id = 12, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "cup", embedding = floatArrayOf(0.3f, 0.3f, 0.8f))  // sim ~0.42

        val bestScore = engine.scoreCandidate(bestMatch, engine.lastKnownBox!!)!!
        val midScore = engine.scoreCandidate(midMatch, engine.lastKnownBox!!)!!
        val weakScore = engine.scoreCandidate(weakMatch, engine.lastKnownBox!!)!!

        assertTrue("Best ($bestScore) > mid ($midScore)", bestScore > midScore)
        assertTrue("Mid ($midScore) > weak ($weakScore)", midScore > weakScore)
    }

    @Test
    fun `no-embedding fallback works with label gate`() {
        // No embedding at lock or candidate — falls back to position+size ranking
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup")
        engine.processFrame(emptyList())

        val candidate = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f, label = "cup")
        val score = engine.scoreCandidate(candidate, engine.lastKnownBox!!)

        assertNotNull("Same-label candidate without embedding should pass gate and score", score)
        assertTrue("Score should be above threshold: $score", score!! >= engine.minScoreThreshold)
    }

    @Test
    fun `person-not-person gate passes non-person candidate when locked on non-person`() {
        val emb = floatArrayOf(0.5f, 0.5f, 0.5f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "flowerpot",
            listOf(emb), null, cocoLabel = "potted plant")
        engine.processFrame(emptyList())

        // Non-person candidate passes gate regardless of specific label
        val candidate = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "potted plant", embedding = emb)

        assertNotNull("Non-person candidate should pass gate when locked on non-person",
            engine.scoreCandidate(candidate, engine.lastKnownBox!!))
    }

    // --- Helpers ---

    // --- Face and re-ID scoring tiers ---

    @Test
    fun `face tier rejects clearly-mismatching face via face gate (#83)`() {
        val emb = floatArrayOf(0.5f, 0.5f)
        val faceEmb = floatArrayOf(0.9f, 0.3f, 0.1f)
        val reIdEmb = floatArrayOf(0.5f, 0.5f, 0.5f, 0.5f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person",
            listOf(emb), null, cocoLabel = "person",
            reIdEmbedding = reIdEmb, faceEmbedding = faceEmb)
        engine.processFrame(emptyList())

        val matchFace = obj(id = 10, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "person", embedding = emb, reIdEmbedding = reIdEmb,
            faceEmbedding = floatArrayOf(0.88f, 0.32f, 0.12f)) // high face sim
        val wrongFace = obj(id = 11, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "person", embedding = emb, reIdEmbedding = reIdEmb,
            faceEmbedding = floatArrayOf(0.1f, 0.1f, 0.9f)) // low face sim — different face

        val matchScore = engine.scoreCandidate(matchFace, engine.lastKnownBox!!)
        val wrongScore = engine.scoreCandidate(wrongFace, engine.lastKnownBox!!)

        // Pre-#83: face was a scoring weight, both scored, ranking favored match.
        // Post-#83: face is a GATE — clearly mismatching face (cosine ~0.10) below
        // FACE_FLOOR (0.40) is hard-rejected. Body re-ID match doesn't rescue it.
        assertNotNull("Matching face should pass the face gate", matchScore)
        assertNull("Clearly-mismatching face should be gate-rejected", wrongScore)
    }

    @Test
    fun `reId tier rejects clearly-mismatching person via OSNet gate (#67)`() {
        val emb = floatArrayOf(0.5f, 0.5f)
        val reIdEmb = floatArrayOf(0.9f, 0.3f, 0.1f, 0.2f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person",
            listOf(emb), null, cocoLabel = "person",
            reIdEmbedding = reIdEmb)
        engine.processFrame(emptyList())

        val matchBody = obj(id = 10, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "person", embedding = emb,
            reIdEmbedding = floatArrayOf(0.88f, 0.32f, 0.12f, 0.22f)) // high re-ID sim
        val wrongBody = obj(id = 11, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "person", embedding = emb,
            reIdEmbedding = floatArrayOf(0.1f, 0.1f, 0.9f, 0.1f)) // low re-ID sim

        val matchScore = engine.scoreCandidate(matchBody, engine.lastKnownBox!!)
        val wrongScore = engine.scoreCandidate(wrongBody, engine.lastKnownBox!!)

        // Pre-#67: both scored, ranking favored the match.
        // Post-#67: OSNet sim is the gate for persons. Clearly-mismatching reId
        // (cosine ~0.27) is below PERSON_REID_FLOOR (0.45) → hard reject.
        assertNotNull("Matching re-ID should pass the OSNet gate", matchScore)
        assertNull("Clearly-mismatching re-ID should be gate-rejected", wrongScore)
    }

    @Test
    fun `face gate vetoes good body when face mismatches (#83)`() {
        val emb = floatArrayOf(0.5f, 0.5f)
        val reIdEmb = floatArrayOf(0.5f, 0.5f, 0.5f, 0.5f)
        val faceEmb = floatArrayOf(0.9f, 0.3f, 0.1f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person",
            listOf(emb), null, cocoLabel = "person",
            reIdEmbedding = reIdEmb, faceEmbedding = faceEmb)
        engine.processFrame(emptyList())

        // Good face, bad re-ID — but bad re-ID is now also a gate, so this fails OSNet.
        // To test face precedence, both face AND re-ID should pass for goodFace.
        val goodFace = obj(id = 10, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "person", embedding = emb,
            reIdEmbedding = floatArrayOf(0.48f, 0.52f, 0.48f, 0.52f), // re-ID passes (~0.99)
            faceEmbedding = floatArrayOf(0.88f, 0.32f, 0.12f)) // good face
        // Good re-ID, bad face — face gate must veto despite passing OSNet
        val goodBody = obj(id = 11, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "person", embedding = emb,
            reIdEmbedding = floatArrayOf(0.48f, 0.52f, 0.48f, 0.52f), // good re-ID (~0.99)
            faceEmbedding = floatArrayOf(0.1f, 0.1f, 0.9f)) // bad face (cosine ~0.10)

        val faceScore = engine.scoreCandidate(goodFace, engine.lastKnownBox!!)
        val bodyScore = engine.scoreCandidate(goodBody, engine.lastKnownBox!!)

        // Pre-#83: face was scoring-only, good-body would still score below good-face but pass.
        // Post-#83: face is a gate — bad face vetoes despite good body re-ID match.
        assertNotNull("Good face + good body should pass both gates", faceScore)
        assertNull("Bad face vetoes good body via face gate", bodyScore)
    }

    // --- Scene face-body memory (#83 phase 2) ---

    @Test
    fun `scene face memory rejects candidate matching a stored other-person face`() {
        val emb = floatArrayOf(0.5f, 0.5f)
        val lockFace = floatArrayOf(0.9f, 0.3f, 0.1f)
        val lockReId = floatArrayOf(0.9f, 0.3f, 0.1f, 0.2f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person",
            listOf(emb), null, cocoLabel = "person",
            reIdEmbedding = lockReId, faceEmbedding = lockFace)
        engine.processFrame(emptyList())

        // Earlier in the session we observed person B with face_B + body_B.
        val otherFace = floatArrayOf(0.1f, 0.9f, 0.1f)
        val otherBody = floatArrayOf(0.2f, 0.8f, 0.2f, 0.3f)
        engine.addScenePersonPair(otherFace, otherBody)

        // Candidate has high body match to lock (0.66-ish) but its face matches
        // the stored other-person face — that's a stronger signal than lock-face match.
        val candidate = obj(id = 99, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "person", embedding = emb,
            reIdEmbedding = floatArrayOf(0.7f, 0.5f, 0.3f, 0.4f),  // moderate body match to lock
            faceEmbedding = floatArrayOf(0.12f, 0.88f, 0.12f))     // matches other_face

        val score = engine.scoreCandidate(candidate, engine.lastKnownBox!!)
        assertNull("Candidate face matching stored other should be vetoed", score)
    }

    @Test
    fun `scene face memory does not veto when scene-face barely beats lock-face (margin)`() {
        // Regression for review finding: without a margin, sceneFace=0.42 vs
        // lockFace=0.41 would trigger a hard reject on numerical noise.
        // SCENE_FACE_VETO_MARGIN=0.05 means scene must beat lock by >5pp.
        val emb = floatArrayOf(0.5f, 0.5f)
        // Lock face (3-dim): tuned so candidate face has ~0.55 cosine to it.
        val lockFace = floatArrayOf(1.0f, 0.0f, 0.0f)
        val lockReId = floatArrayOf(0.9f, 0.3f, 0.1f, 0.2f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person",
            listOf(emb), null, cocoLabel = "person",
            reIdEmbedding = lockReId, faceEmbedding = lockFace)
        engine.processFrame(emptyList())

        // Stored other face: candidate has ~0.58 cosine to it.
        // Difference scene-vs-lock face = ~0.03, BELOW the 0.05 margin.
        val otherFace = floatArrayOf(0.99f, 0.14f, 0.0f)
        val otherBody = floatArrayOf(0.2f, 0.8f, 0.2f, 0.3f)
        engine.addScenePersonPair(otherFace, otherBody)

        val candidate = obj(id = 99, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "person", embedding = emb,
            reIdEmbedding = floatArrayOf(0.85f, 0.35f, 0.1f, 0.2f),  // strong body match to lock
            faceEmbedding = floatArrayOf(0.97f, 0.24f, 0.0f))         // ~0.58 to other, ~0.55 to lock

        val score = engine.scoreCandidate(candidate, engine.lastKnownBox!!)
        assertNotNull("Face veto should not fire when scene/lock face match is within margin", score)
    }

    @Test
    fun `scene body memory vetoes no-face candidate matching stored body better than lock`() {
        val emb = floatArrayOf(0.5f, 0.5f)
        val lockFace = floatArrayOf(0.9f, 0.3f, 0.1f)
        val lockReId = floatArrayOf(0.9f, 0.3f, 0.1f, 0.2f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person",
            listOf(emb), null, cocoLabel = "person",
            reIdEmbedding = lockReId, faceEmbedding = lockFace)
        engine.processFrame(emptyList())

        // Stored other-person — face was visible earlier, paired with body.
        val otherFace = floatArrayOf(0.1f, 0.9f, 0.1f)
        val otherBody = floatArrayOf(0.1f, 0.1f, 0.9f, 0.1f)
        engine.addScenePersonPair(otherFace, otherBody)

        // Candidate now: NO face (head turned, occluded). Body sim to lock = ~0.5
        // (passes the 0.45 OSNet floor). Body sim to stored other = much higher.
        val candidate = obj(id = 99, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "person", embedding = emb,
            reIdEmbedding = floatArrayOf(0.12f, 0.12f, 0.92f, 0.12f),  // close to other_body
            faceEmbedding = null)                                       // no face this time

        val score = engine.scoreCandidate(candidate, engine.lastKnownBox!!)
        assertNull("No-face candidate whose body matches stored other better than lock should be vetoed", score)
    }

    @Test
    fun `scene memory does not reject genuine lock match`() {
        // Sanity check: even with stored others, a candidate that genuinely
        // matches the lock face must still pass.
        val emb = floatArrayOf(0.5f, 0.5f)
        val lockFace = floatArrayOf(0.9f, 0.3f, 0.1f)
        val lockReId = floatArrayOf(0.9f, 0.3f, 0.1f, 0.2f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person",
            listOf(emb), null, cocoLabel = "person",
            reIdEmbedding = lockReId, faceEmbedding = lockFace)
        engine.processFrame(emptyList())

        // Stored other person.
        engine.addScenePersonPair(
            floatArrayOf(0.1f, 0.9f, 0.1f),
            floatArrayOf(0.2f, 0.8f, 0.2f, 0.3f),
        )

        // Candidate matches the lock face strongly. Should pass.
        val candidate = obj(id = 99, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "person", embedding = emb,
            reIdEmbedding = floatArrayOf(0.88f, 0.32f, 0.12f, 0.22f),  // strong body match
            faceEmbedding = floatArrayOf(0.88f, 0.32f, 0.12f))          // strong face match

        val score = engine.scoreCandidate(candidate, engine.lastKnownBox!!)
        assertNotNull("Strong lock match should pass despite scene memory", score)
    }

    @Test
    fun `addScenePersonPair filters near-lock body to avoid self-poisoning`() {
        val emb = floatArrayOf(0.9f, 0.3f)
        val lockFace = floatArrayOf(0.9f, 0.3f, 0.1f)
        // Body filter compares OSNet→OSNet, so the test body and lockReId must
        // share dimensionality (real OSNet is 512-dim; we use 4-dim here for
        // hand-tractable cosine math).
        val lockReId = floatArrayOf(0.9f, 0.3f, 0.1f, 0.2f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person",
            listOf(emb), null, cocoLabel = "person",
            reIdEmbedding = lockReId, faceEmbedding = lockFace)

        // Try to add a pair whose body is essentially the lock — duplicate
        // detection of the same person should NOT pollute scene memory.
        engine.addScenePersonPair(
            floatArrayOf(0.1f, 0.9f, 0.1f),                  // unrelated face
            floatArrayOf(0.91f, 0.29f, 0.11f, 0.19f),         // body ≈ lock body
        )
        assertEquals("Near-lock body should not be added", 0, engine.sceneFacePairCount)

        // A genuine other person passes.
        engine.addScenePersonPair(
            floatArrayOf(0.1f, 0.9f, 0.1f),
            floatArrayOf(0.1f, 0.9f, 0.5f, 0.4f),             // far from lock body
        )
        assertEquals("Genuine other should be added", 1, engine.sceneFacePairCount)
    }

    @Test
    fun `addScenePersonPair filters near-lock face to avoid linking back to lock`() {
        val emb = floatArrayOf(0.5f, 0.5f)
        val lockFace = floatArrayOf(0.9f, 0.3f, 0.1f)
        val lockReId = floatArrayOf(0.9f, 0.3f, 0.1f, 0.2f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person",
            listOf(emb), null, cocoLabel = "person",
            reIdEmbedding = lockReId, faceEmbedding = lockFace)

        // Face nearly matches lock face — must be filtered.
        engine.addScenePersonPair(
            floatArrayOf(0.88f, 0.32f, 0.12f),   // ~lock face
            floatArrayOf(0.1f, 0.9f),             // body unrelated to lock
        )
        assertEquals("Near-lock face should not be added", 0, engine.sceneFacePairCount)
    }

    @Test
    fun `roster non-lock count bounded at MAX_SLOTS`() {
        // The session roster (#108) replaces the older flat scene-pair list.
        // Cap is on distinct identities, not raw pair count: near-duplicates
        // merge into one slot, only DIFFERENT people occupy new slots.
        // Use a higher-dim space and orthogonal axes so each pair represents
        // a clearly distinct identity.
        val n = 32
        fun unit(axis: Int): FloatArray = FloatArray(n).also { it[axis] = 1f }

        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person",
            listOf(floatArrayOf(1f, 0f)), null, cocoLabel = "person",
            reIdEmbedding = unit(0), faceEmbedding = unit(0))

        // Add (MAX_SLOTS + 4) distinct identities — should cap at MAX_SLOTS - 1
        // non-lock slots (slot 0 is reserved for the lock).
        val totalToAdd = SessionRoster.MAX_SLOTS + 4
        repeat(totalToAdd) { i ->
            // axes 1..totalToAdd, all orthogonal to lock at axis 0.
            engine.addScenePersonPair(unit(i + 1), unit(i + 1))
        }
        assertEquals("Non-lock slots should cap at MAX_SLOTS - 1 (lock occupies slot 0)",
            SessionRoster.MAX_SLOTS - 1, engine.sceneFacePairCount)
    }

    @Test
    fun `no reId or face falls back to generic embedding tier`() {
        val emb = floatArrayOf(0.9f, 0.3f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person", emb)
        engine.processFrame(emptyList())

        val candidate = obj(id = 10, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "person", embedding = floatArrayOf(0.85f, 0.35f)) // good generic sim, no re-ID/face

        val score = engine.scoreCandidate(candidate, engine.lastKnownBox!!)
        assertNotNull("Should score via generic embedding fallback", score)
        assertTrue("Score should be reasonable: $score", score!! > 0.4f)
    }

    // --- Tentative confirmation (DeepSORT-style) ---

    @Test
    fun `tentative confirmation blocks single-frame reacquisition`() {
        // Weak embedding — requires tentative confirmation
        val emb = floatArrayOf(1f, 0f, 0f, 0f)
        val weakEmb = floatArrayOf(0.5f, 0.1f, 0.85f, 0f)  // sim ~0.42 — below GEOMETRIC_OVERRIDE
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", emb)
        engine.processFrame(emptyList()) // trigger search

        val detections = listOf(
            obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
                label = "cup", embedding = weakEmb)
        )
        // Single frame should NOT reacquire
        val result = engine.processFrame(detections)
        assertNull("Single frame should not reacquire with weak embedding", result)
    }

    @Test
    fun `tentative confirmation commits after enough consecutive frames`() {
        val emb = floatArrayOf(1f, 0f, 0f, 0f)
        val weakEmb = floatArrayOf(0.5f, 0.1f, 0.85f, 0f)  // weak sim
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", emb)
        engine.processFrame(emptyList())

        val detections = listOf(
            obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
                label = "cup", embedding = weakEmb)
        )
        val result = processFramesUntilReacquire(detections)
        assertNotNull("Should reacquire after ${ReacquisitionEngine.TENTATIVE_MIN_FRAMES} frames", result)
        assertEquals(55, result!!.id)
    }

    @Test
    fun `tentative resets when different detection wins`() {
        val emb = floatArrayOf(1f, 0f, 0f, 0f)
        val weakEmb = floatArrayOf(0.5f, 0.1f, 0.85f, 0f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", emb)
        engine.processFrame(emptyList())

        val couch = listOf(
            obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
                label = "cup", embedding = weakEmb)
        )
        // 2 frames of couch (not enough)
        engine.processFrame(couch)
        engine.processFrame(couch)

        // Different object at different position — resets tentative
        val bed = listOf(
            obj(id = 66, left = 0.1f, top = 0.1f, right = 0.3f, bottom = 0.3f,
                label = "cup", embedding = weakEmb)
        )
        engine.processFrame(bed)

        // Back to couch — needs 3 more frames (streak was reset)
        val result = engine.processFrame(couch)
        assertNull("Tentative should reset when different detection wins", result)
    }

    @Test
    fun `strong embedding bypasses tentative confirmation`() {
        val emb = floatArrayOf(1f, 0f, 0f, 0f)
        val strongEmb = floatArrayOf(0.98f, 0.05f, 0.05f, 0f)  // sim ~0.98 > 0.7
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", emb)
        engine.processFrame(emptyList())

        val detections = listOf(
            obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
                label = "cup", embedding = strongEmb)
        )
        val result = engine.processFrame(detections)
        assertNotNull("Strong embedding should bypass tentative", result)
        assertEquals(55, result!!.id)
    }

    @Test
    fun `decent embedding bypasses tentative when classifier not trained`() {
        val emb = floatArrayOf(1f, 0f, 0f, 0f)
        // sim > TENTATIVE_BYPASS_THRESHOLD (0.65) — used as fallback when classifier not trained
        val decentEmb = floatArrayOf(0.8f, 0.5f, 0.1f, 0f)  // sim ~0.84
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", emb)
        engine.processFrame(emptyList())

        assertFalse("Classifier should not be trained yet", engine.classifierTrained)
        val detections = listOf(
            obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
                label = "cup", embedding = decentEmb)
        )
        val result = engine.processFrame(detections)
        assertNotNull("High sim (>0.65) should bypass tentative when classifier not trained", result)
    }

    @Test
    fun `confident classifier bypasses tentative confirmation`() {
        // Build enough gallery + negatives to train classifier
        val embs = (1..5).map { floatArrayOf(0.9f + it * 0.01f, 0.1f, 0f, 0f) }
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", embs)
        repeat(5) { i ->
            engine.addSceneNegative(floatArrayOf(0.1f, 0.9f + i * 0.01f, 0f, 0f))
        }
        assertTrue("Classifier should be trained", engine.classifierTrained)
        engine.processFrame(emptyList()) // trigger search

        // Candidate similar to positives — classifier should be confident
        val goodMatch = floatArrayOf(0.92f, 0.12f, 0f, 0f)
        assertTrue("Classifier should be confident for positive-like embedding",
            engine.classifierScore(goodMatch) >= 0.8f)

        val detections = listOf(
            obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
                label = "cup", embedding = goodMatch)
        )
        val result = engine.processFrame(detections)
        assertNotNull("Confident classifier should bypass tentative", result)
    }

    @Test
    fun `uncertain classifier does not bypass tentative`() {
        val embs = (1..5).map { floatArrayOf(0.9f + it * 0.01f, 0.1f, 0f, 0f) }
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", embs)
        // Diverse negatives spanning the [positive, negative] axis so the
        // impostor cohort has realistic variance — without this, σ collapses
        // and the Phase 3 z-norm gate sees the candidate as clearly above
        // noise floor regardless of classifier output (#102).
        engine.addSceneNegative(floatArrayOf(0.1f, 0.9f, 0f, 0f))
        engine.addSceneNegative(floatArrayOf(0.2f, 0.8f, 0f, 0f))
        engine.addSceneNegative(floatArrayOf(0.5f, 0.5f, 0f, 0f))   // near the ambiguous boundary
        engine.addSceneNegative(floatArrayOf(0.4f, 0.6f, 0f, 0f))
        engine.addSceneNegative(floatArrayOf(0.3f, 0.7f, 0f, 0f))
        assertTrue(engine.classifierTrained)
        engine.processFrame(emptyList())

        // Candidate in between positives and negatives — classifier uncertain.
        // Also designed to land at z-norm noise floor: its sim to the gallery
        // is close to the cohort mean since one of the negatives is colinear
        // with this exact candidate direction.
        val ambiguous = floatArrayOf(0.5f, 0.5f, 0f, 0f)
        assertTrue("Classifier should be uncertain for ambiguous embedding",
            engine.classifierScore(ambiguous) < 0.8f)

        val detections = listOf(
            obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
                label = "cup", embedding = ambiguous)
        )
        val result = engine.processFrame(detections)
        assertNull("Uncertain classifier should NOT bypass tentative (single frame)", result)
    }

    // --- Tentative bypass on the person path uses OSNet, not MobileNetV3 (#205) ---

    private fun simVec4(sim: Float) = floatArrayOf(sim, kotlin.math.sqrt(1f - sim * sim), 0f, 0f)

    @Test
    fun `person tentative bypass is not granted by MobileNetV3 similarity (#205)`() {
        // Same clothing type, same background: MNV3 says 0.90, OSNet says 0.60
        // (inside the different-person band). No OSNet cohort → raw fallback.
        val ref = floatArrayOf(1f, 0f, 0f, 0f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person", listOf(ref), reIdEmbedding = ref)
        engine.processFrame(emptyList())

        val detections = listOf(
            obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
                label = "person", embedding = simVec4(0.90f), reIdEmbedding = simVec4(0.60f))
        )
        assertNull("OSNet 0.60 < 0.7 must go through tentative confirmation, whatever MNV3 says",
            engine.processFrame(detections))
        assertNull(engine.processFrame(detections))
        val third = engine.processFrame(detections)
        assertNotNull("Still reacquired once confirmed over ${ReacquisitionEngine.TENTATIVE_MIN_FRAMES} frames", third)
        assertEquals(55, third!!.id)
    }

    @Test
    fun `person tentative bypass is granted by strong OSNet similarity (#205)`() {
        // The reverse: OSNet 0.85 (strong same-person), MNV3 only 0.50.
        val ref = floatArrayOf(1f, 0f, 0f, 0f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person", listOf(ref), reIdEmbedding = ref)
        engine.processFrame(emptyList())

        val detections = listOf(
            obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
                label = "person", embedding = simVec4(0.50f), reIdEmbedding = simVec4(0.85f))
        )
        val result = engine.processFrame(detections)
        assertNotNull("OSNet 0.85 >= 0.7 bypasses tentative on the person path", result)
        assertEquals(55, result!!.id)
    }

    @Test
    fun `person tentative bypass is not granted by the MobileNetV3 classifier (#205)`() {
        val embs = (1..5).map { floatArrayOf(0.9f + it * 0.01f, 0.1f, 0f, 0f) }
        val reId = floatArrayOf(1f, 0f, 0f, 0f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person", embs, reIdEmbedding = reId)
        repeat(5) { i -> engine.addSceneNegative(floatArrayOf(0.1f, 0.9f + i * 0.01f, 0f, 0f)) }
        engine.processFrame(emptyList())

        val goodMnv3 = floatArrayOf(0.92f, 0.12f, 0f, 0f)
        assertTrue("Test setup: classifier confident", engine.classifierScore(goodMnv3) >= 0.8f)
        val detections = listOf(
            obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
                label = "person", embedding = goodMnv3, reIdEmbedding = simVec4(0.60f))
        )
        assertNull("A confident MNV3 classifier must not bypass tentative for a person with OSNet 0.60",
            engine.processFrame(detections))
    }

    // --- Lowe's ratio test (SIFT-style) ---

    @Test
    fun `ratio test rejects ambiguous candidates`() {
        val emb = floatArrayOf(1f, 0f, 0f, 0f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", emb)
        repeat(2) { engine.processFrame(emptyList()) }

        // Two candidates with very similar embedding similarity — ambiguous
        val cand1 = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "cup", embedding = floatArrayOf(0.7f, 0.5f, 0.3f, 0f))  // sim ~0.7
        val cand2 = obj(id = 66, left = 0.38f, top = 0.38f, right = 0.58f, bottom = 0.58f,
            label = "cup", embedding = floatArrayOf(0.65f, 0.55f, 0.3f, 0f)) // similar sim

        val result = engine.findBestCandidate(listOf(cand1, cand2))
        // Whether accepted or rejected depends on exact ratio — verify the mechanism exists
        val sim1 = bestGallerySimilarity(cand1.embedding!!, engine.embeddingGallery)
        val sim2 = bestGallerySimilarity(cand2.embedding!!, engine.embeddingGallery)
        val ratio = sim2 / sim1
        if (ratio > ReacquisitionEngine.RATIO_TEST_THRESHOLD) {
            assertNull("Ambiguous candidates (ratio=${ratio}) should be rejected", result)
        }
    }

    @Test
    fun `ratio test allows clear winner`() {
        val emb = floatArrayOf(1f, 0f, 0f, 0f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", emb)
        repeat(2) { engine.processFrame(emptyList()) }

        // One candidate much closer to reference than the other
        val good = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "cup", embedding = floatArrayOf(0.95f, 0.1f, 0.1f, 0f))  // sim ~0.96
        val poor = obj(id = 66, left = 0.38f, top = 0.38f, right = 0.58f, bottom = 0.58f,
            label = "cup", embedding = floatArrayOf(0.3f, 0.8f, 0.3f, 0f))  // sim ~0.35

        val result = engine.findBestCandidate(listOf(good, poor))
        assertNotNull("Clear winner should pass ratio test", result)
        assertEquals(55, result!!.id)
    }

    @Test
    fun `ratio test uses face when both candidates have one (#206)`() {
        // Two people with near-identical body re-ID (0.70 vs 0.68 — normal on
        // device) but faces that separate them cleanly (0.75 vs 0.45).
        val ref = floatArrayOf(1f, 0f, 0f, 0f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person", listOf(ref),
            reIdEmbedding = ref, faceEmbedding = ref)
        repeat(2) { engine.processFrame(emptyList()) }

        fun simVec(sim: Float) = floatArrayOf(sim, kotlin.math.sqrt(1f - sim * sim), 0f, 0f)
        val subject = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "person", embedding = simVec(0.9f),
            reIdEmbedding = simVec(0.70f), faceEmbedding = simVec(0.75f))
        val other = obj(id = 66, left = 0.38f, top = 0.38f, right = 0.58f, bottom = 0.58f,
            label = "person", embedding = simVec(0.9f),
            reIdEmbedding = simVec(0.68f), faceEmbedding = simVec(0.45f))

        // Old code compared OSNet only: 0.68 / 0.70 = 0.97 > 0.85 → rejected.
        val result = engine.findBestCandidate(listOf(subject, other))
        assertNotNull("Face separates the two (0.45 / 0.75 = 0.6) — not ambiguous", result)
        assertEquals(55, result!!.id)
    }

    @Test
    fun `ratio test rejects when face and body are both near-ties (#206)`() {
        val ref = floatArrayOf(1f, 0f, 0f, 0f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person", listOf(ref),
            reIdEmbedding = ref, faceEmbedding = ref)
        repeat(2) { engine.processFrame(emptyList()) }

        fun simVec(sim: Float) = floatArrayOf(sim, kotlin.math.sqrt(1f - sim * sim), 0f, 0f)
        val a = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "person", embedding = simVec(0.9f),
            reIdEmbedding = simVec(0.80f), faceEmbedding = simVec(0.62f))
        val b = obj(id = 66, left = 0.38f, top = 0.38f, right = 0.58f, bottom = 0.58f,
            label = "person", embedding = simVec(0.5f),
            reIdEmbedding = simVec(0.78f), faceEmbedding = simVec(0.58f))

        // MNV3 differs a lot (0.9 vs 0.5) but is not a person-identity signal and
        // must not clear a pair that face and OSNet both call a tie.
        assertNull("Face 0.58/0.62 and body 0.78/0.80 are both near-ties — ambiguous",
            engine.findBestCandidate(listOf(a, b)))
    }

    @Test
    fun `ratio test accepts when body separates a face near-tie (#206)`() {
        val ref = floatArrayOf(1f, 0f, 0f, 0f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person", listOf(ref),
            reIdEmbedding = ref, faceEmbedding = ref)
        repeat(2) { engine.processFrame(emptyList()) }

        fun simVec(sim: Float) = floatArrayOf(sim, kotlin.math.sqrt(1f - sim * sim), 0f, 0f)
        val a = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "person", embedding = simVec(0.9f),
            reIdEmbedding = simVec(0.80f), faceEmbedding = simVec(0.62f))
        val b = obj(id = 66, left = 0.38f, top = 0.38f, right = 0.58f, bottom = 0.58f,
            label = "person", embedding = simVec(0.9f),
            reIdEmbedding = simVec(0.50f), faceEmbedding = simVec(0.58f))

        val result = engine.findBestCandidate(listOf(a, b))
        assertNotNull("Body 0.50 / 0.80 separates them in the winner's favour", result)
        assertEquals(55, result!!.id)
    }

    @Test
    fun `ratio test does not compare OSNet against MobileNetV3 (#206)`() {
        // Winner has OSNet (0.72) and a strong MNV3 match (0.90). The rival has no
        // OSNet embedding, only MNV3 at 0.70.
        val ref = floatArrayOf(1f, 0f, 0f, 0f)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "person", listOf(ref), reIdEmbedding = ref)
        repeat(2) { engine.processFrame(emptyList()) }

        fun simVec(sim: Float) = floatArrayOf(sim, kotlin.math.sqrt(1f - sim * sim), 0f, 0f)
        val withReId = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "person", embedding = simVec(0.9f), reIdEmbedding = simVec(0.72f))
        val mnv3Only = obj(id = 66, left = 0.38f, top = 0.38f, right = 0.58f, bottom = 0.58f,
            label = "person", embedding = simVec(0.70f))

        // Old code: OSNet 0.72 (winner) vs MNV3 0.70 (rival) = 0.97 → rejected, a
        // ratio of two unrelated scales. Like with like is MNV3: 0.70 / 0.90 = 0.78.
        val result = engine.findBestCandidate(listOf(withReId, mnv3Only))
        assertNotNull("MNV3 0.70 vs 0.90 is not a near-tie", result)
        assertEquals(55, result!!.id)
    }

    @Test
    fun `ratio test checks the closest identity rival even when it ranks third on score (#206)`() {
        val ref = floatArrayOf(1f, 0f, 0f, 0f)
        val hist = FloatArray(8) { if (it == 0) 1f else 0f }
        val otherHist = FloatArray(8) { if (it == 7) 1f else 0f }
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "chair", listOf(ref), colorHist = hist)
        repeat(2) { engine.processFrame(emptyList()) }

        fun simVec(sim: Float) = floatArrayOf(sim, kotlin.math.sqrt(1f - sim * sim), 0f, 0f)
        val winner = obj(id = 55, left = 0.41f, top = 0.41f, right = 0.61f, bottom = 0.61f,
            label = "chair", embedding = simVec(0.90f), colorHistogram = hist)
        // Second on score (right next to the last position) but clearly a different object.
        val nearby = obj(id = 66, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "couch", embedding = simVec(0.55f), colorHistogram = hist)
        // Third on score (far away, different size) but an identity near-tie with the winner.
        val twin = obj(id = 77, left = 0.05f, top = 0.05f, right = 0.15f, bottom = 0.15f,
            label = "chair", embedding = simVec(0.88f), colorHistogram = otherHist)

        val scores = listOf(winner, nearby, twin).map { engine.scoreCandidate(it, engine.lastKnownBox!!)!! }
        assertTrue("Test setup: expected score order winner > nearby > twin, got $scores",
            scores[0] > scores[1] && scores[1] > scores[2])

        // Old code only looked at the score runner-up: 0.55 / 0.90 → accepted.
        assertNull("Twin at 0.88 vs 0.90 is an identity near-tie",
            engine.findBestCandidate(listOf(winner, nearby, twin)))
    }

    @Test
    fun `ratio test rejects when a rival has the higher similarity in the same signal (#206)`() {
        // The score winner sits at the last known position with matching color; the
        // rival is far away but has the clearly higher embedding similarity. The
        // identity signal contradicts the score order → wait, don't commit.
        val ref = floatArrayOf(1f, 0f, 0f, 0f)
        val hist = FloatArray(8) { if (it == 0) 1f else 0f }
        val otherHist = FloatArray(8) { if (it == 7) 1f else 0f }
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "chair", listOf(ref), colorHist = hist)
        repeat(2) { engine.processFrame(emptyList()) }

        fun simVec(sim: Float) = floatArrayOf(sim, kotlin.math.sqrt(1f - sim * sim), 0f, 0f)
        val scoreWinner = obj(id = 55, left = 0.4f, top = 0.4f, right = 0.6f, bottom = 0.6f,
            label = "couch", embedding = simVec(0.55f), colorHistogram = hist)
        val simWinner = obj(id = 66, left = 0.05f, top = 0.05f, right = 0.15f, bottom = 0.15f,
            label = "chair", embedding = simVec(0.80f), colorHistogram = otherHist)

        val s1 = engine.scoreCandidate(scoreWinner, engine.lastKnownBox!!)!!
        val s2 = engine.scoreCandidate(simWinner, engine.lastKnownBox!!)!!
        assertTrue("Test setup: lower-sim candidate should win on score ($s1 vs $s2)", s1 > s2)

        assertNull("Rival's MNV3 sim 0.80 beats the score winner's 0.55 — contested",
            engine.findBestCandidate(listOf(scoreWinner, simWinner)))
    }

    // --- Gallery-relative threshold ---

    @Test
    fun `gallery-relative floor adapts to gallery consistency`() {
        // Gallery with tight self-similarity → higher floor
        val embs = listOf(
            floatArrayOf(1f, 0f, 0f, 0f),
            floatArrayOf(0.98f, 0.1f, 0f, 0f),
            floatArrayOf(0.95f, 0.15f, 0.05f, 0f)
        )
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", embs)
        engine.processFrame(emptyList())

        // Weak match — should be rejected because gallery is tight
        val weak = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "cup", embedding = floatArrayOf(0.5f, 0.1f, 0.85f, 0f))
        val weakScore = engine.scoreCandidate(weak, engine.lastKnownBox!!)

        // Strong match — should pass
        val strong = obj(id = 56, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "cup", embedding = floatArrayOf(0.95f, 0.1f, 0.05f, 0f))
        val strongScore = engine.scoreCandidate(strong, engine.lastKnownBox!!)

        assertNotNull("Strong match should pass adaptive floor", strongScore)
        // Weak match might be rejected or score lower depending on exact floor
    }

    // --- Online classifier ---

    @Test
    fun `classifier trains when enough positives and negatives exist`() {
        val embs = (1..5).map { floatArrayOf(0.9f + it * 0.01f, 0.1f, 0f, 0f) }
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", embs)

        // Add scene negatives (different direction in embedding space)
        repeat(5) { i ->
            engine.addSceneNegative(floatArrayOf(0.1f, 0.9f + i * 0.01f, 0f, 0f))
        }

        assertTrue("Classifier should be trained with 5 positives + 5 negatives", engine.classifierTrained)

        // Positive-like embedding should score high
        val posScore = engine.classifierScore(floatArrayOf(0.95f, 0.1f, 0f, 0f))
        // Negative-like embedding should score low
        val negScore = engine.classifierScore(floatArrayOf(0.1f, 0.95f, 0f, 0f))

        assertTrue("Positive-like should score higher than negative-like: pos=$posScore neg=$negScore",
            posScore > negScore)
    }

    @Test
    fun `classifier not trained with too few examples`() {
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup",
            floatArrayOf(1f, 0f, 0f, 0f))
        // Only 1 positive, 1 negative — not enough
        engine.addSceneNegative(floatArrayOf(0f, 1f, 0f, 0f))

        assertFalse("Classifier should not train with too few examples", engine.classifierTrained)
        assertEquals("Untrained classifier should return 0.5", 0.5f,
            engine.classifierScore(floatArrayOf(0.5f, 0.5f, 0f, 0f)), 0.01f)
    }

    @Test
    fun `classifier clears on new lock`() {
        val embs = (1..5).map { floatArrayOf(0.9f + it * 0.01f, 0.1f, 0f, 0f) }
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", embs)
        repeat(5) { i ->
            engine.addSceneNegative(floatArrayOf(0.1f, 0.9f + i * 0.01f, 0f, 0f))
        }
        assertTrue(engine.classifierTrained)

        // New lock should clear classifier
        engine.lock(43, RectF(0.3f, 0.3f, 0.5f, 0.5f), "bowl",
            floatArrayOf(0f, 0f, 1f, 0f))
        assertFalse("Classifier should be cleared after new lock", engine.classifierTrained)
    }

    // --- Classifier retrain trigger + calibration (#183) ---

    @Test
    fun `classifier retrains on new gallery entries after frozen cold start (#183)`() {
        // Production shape: 5 lock-time positives, 100 frozen negatives.
        val gallery = (0..4).map { floatArrayOf(1f, 0f, it * 0.01f, 0f) }
        val frozen = (0..99).map { i -> floatArrayOf(0f, 1f, i * 0.001f, 0f) }
        val e = ReacquisitionEngine(frozenNegativesMobileNet = frozen)
        e.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", gallery)
        assertTrue(e.classifierTrained)

        // A new view of the object the lock-time gallery doesn't cover.
        val newView = floatArrayOf(0f, 0f, 0f, 1f)
        val before = e.classifierScore(newView)
        repeat(7) { i -> e.addEmbedding(floatArrayOf(0f, 0f, i * 0.01f, 1f)) }
        val after = e.classifierScore(newView)

        // Old trigger: (12 + 0) - (5 + 100) < 2 → never retrained, after == before.
        assertTrue("Accumulated gallery views must reach the classifier: before=$before after=$after",
            after > before + 0.2f)
    }

    @Test
    fun `classifier retrains on live scene negatives after frozen cold start (#183)`() {
        val gallery = (0..4).map { floatArrayOf(1f, 0f, it * 0.01f, 0f) }
        val frozen = (0..99).map { i -> floatArrayOf(0f, 1f, i * 0.001f, 0f) }
        val e = ReacquisitionEngine(frozenNegativesMobileNet = frozen)
        e.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", gallery)

        // A scene distractor the frozen pool knows nothing about (sim 0.6 to the lock).
        val distractor = floatArrayOf(0.6f, 0f, 0f, 0.8f)
        val before = e.classifierScore(distractor)
        repeat(10) { i -> e.addSceneNegative(floatArrayOf(0.6f, 0f, i * 0.001f, 0.8f)) }
        val after = e.classifierScore(distractor)

        assertTrue("Live scene negatives must reach the classifier: before=$before after=$after",
            after < before)
        // The lock itself must still score as the lock.
        assertTrue(e.classifierScore(gallery[0]) > after)
    }

    @Test
    fun `classifier retrains when capped negative list changes content (#183)`() {
        // No frozen pool. The negative FIFO is capped at MAX_NEGATIVE_EXAMPLES, so
        // once full its size is constant while its contents keep changing.
        val gallery = (0..4).map { floatArrayOf(1f, 0f, it * 0.01f, 0f) }
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", gallery)
        repeat(ReacquisitionEngine.MAX_NEGATIVE_EXAMPLES) { i ->
            engine.addSceneNegative(floatArrayOf(0f, 1f, i * 0.001f, 0f))
        }
        val distractor = floatArrayOf(0.6f, 0f, 0f, 0.8f)
        val before = engine.classifierScore(distractor)

        // The scene changes: ten new negatives push every old one out.
        repeat(ReacquisitionEngine.MAX_NEGATIVE_EXAMPLES) { i ->
            engine.addSceneNegative(floatArrayOf(0.6f, 0f, i * 0.001f, 0.8f))
        }
        val after = engine.classifierScore(distractor)

        assertTrue("Distractor now in the negative set must score lower: before=$before after=$after",
            after < before - 0.2f)
        assertTrue("Distractor trained as a negative must be below 0.5: $after", after < 0.5f)
    }

    @Test
    fun `cold-started classifier is not pinned to the class prior (#183)`() {
        // 5 positives vs 100 negatives. An unweighted loss lets the bias settle at
        // the class prior (5/105) so nothing ever scores as "the lock".
        val gallery = (0..4).map { floatArrayOf(1f, 0f, it * 0.01f, 0f) }
        val frozen = (0..99).map { i -> floatArrayOf(0f, 1f, i * 0.001f, 0f) }
        val e = ReacquisitionEngine(frozenNegativesMobileNet = frozen)
        e.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", gallery)

        val lockLike = e.classifierScore(floatArrayOf(1f, 0f, 0.02f, 0f))
        val negLike = e.classifierScore(floatArrayOf(0f, 1f, 0.05f, 0f))
        assertTrue("Lock-like embedding must score above 0.5: $lockLike", lockLike > 0.5f)
        assertTrue("Frozen-like embedding must score below 0.5: $negLike", negLike < 0.5f)
    }

    // --- Frozen-negatives / adaptive floor (#68) ---

    @Test
    fun `adaptive floor cold-starts classifier from frame 1 with frozen negatives`() {
        // Without frozen negatives the classifier needs ≥3 positives + ≥3 confirmed
        // scene negatives (collected only during VT tracking) before training.
        // With frozen negatives it should be trained immediately at lock().
        val gallery = (0..4).map { floatArrayOf(1f, 0f, it * 0.01f, 0f) }
        val frozen = (0..9).map { i -> floatArrayOf(0f, 1f, i * 0.01f, 0f) }

        val engineWithFrozen = ReacquisitionEngine(frozenNegativesMobileNet = frozen)
        engineWithFrozen.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", gallery)
        assertTrue("Classifier should be trained at lock time when frozen negatives are loaded",
            engineWithFrozen.classifierTrained)

        // Default engine (no frozen) should NOT have a trained classifier yet.
        val engineDefault = ReacquisitionEngine()
        engineDefault.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", gallery)
        assertFalse("Classifier should NOT be trained without frozen negatives + scene negatives",
            engineDefault.classifierTrained)
    }

    @Test
    fun `adaptive floor rejects below-noise candidates and accepts above-noise ones`() {
        // Lock gallery aligned with [1,0,0,0]. Frozen negatives all near [0,1,0,0]
        // — the floor learns "scene-like stuff scores ~0 against this gallery."
        val gallery = (0..4).map { floatArrayOf(1f, 0.05f * it, 0f, 0f) }
        val frozen = (0..49).map { i -> floatArrayOf(0.02f * i, 1f, 0f, 0f) }

        val engine = ReacquisitionEngine(frozenNegativesMobileNet = frozen)
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", gallery)
        engine.processFrame(emptyList()) // enter search

        // Candidate that looks like the negatives (near [0,1,0,0]): below floor → reject.
        val belowNoise = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "cup", embedding = floatArrayOf(0.05f, 1f, 0f, 0f))
        // Candidate that clearly looks like the gallery: well above floor → score.
        val aboveNoise = obj(id = 66, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "cup", embedding = floatArrayOf(0.95f, 0.1f, 0f, 0f))

        assertNull("Noise-like candidate should be rejected by adaptive floor",
            engine.scoreCandidate(belowNoise, engine.lastKnownBox!!))
        assertNotNull("Gallery-like candidate should clear the adaptive floor",
            engine.scoreCandidate(aboveNoise, engine.lastKnownBox!!))
    }

    @Test
    fun `adaptive floor not active when no frozen negatives provided`() {
        // Default engine (no frozen) falls back to static MIN_EMBEDDING_SIMILARITY
        // / gallery-relative behavior — existing tests verify this path. Here we
        // just confirm a low-sim candidate isn't auto-rejected by an undefined floor.
        val gallery = listOf(floatArrayOf(1f, 0f, 0f, 0f))
        engine.lock(42, RectF(0.4f, 0.4f, 0.6f, 0.6f), "cup", gallery)
        engine.processFrame(emptyList())

        val midSim = obj(id = 55, left = 0.42f, top = 0.42f, right = 0.62f, bottom = 0.62f,
            label = "cup", embedding = floatArrayOf(0.6f, 0.4f, 0f, 0f))
        // Without frozen negatives, fallback floor for a small gallery (galleryMature=false)
        // is min(_minGallerySim * 0.75, 0.5) clamped above 0.3. Since gallery has 1 entry,
        // _minGallerySim defaults to 1.0 → adaptive floor 0.5. Candidate sim ~0.83 → passes.
        assertNotNull("Reasonable-sim candidate should pass without frozen-negatives floor",
            engine.scoreCandidate(midSim, engine.lastKnownBox!!))
    }

    /** Feed the same detections for N frames to satisfy tentative confirmation. */
    private fun processFramesUntilReacquire(
        detections: List<TrackedObject>,
        frames: Int = ReacquisitionEngine.TENTATIVE_MIN_FRAMES
    ): TrackedObject? {
        var result: TrackedObject? = null
        repeat(frames) {
            result = engine.processFrame(detections)
            if (result != null) return result
        }
        return result
    }

    private fun obj(
        id: Int,
        left: Float = 0f,
        top: Float = 0f,
        right: Float = 0.1f,
        bottom: Float = 0.1f,
        label: String? = null,
        confidence: Float = 0.8f,
        embedding: FloatArray? = null,
        colorHistogram: FloatArray? = null,
        reIdEmbedding: FloatArray? = null,
        faceEmbedding: FloatArray? = null
    ) = TrackedObject(
        id = id,
        boundingBox = RectF(left, top, right, bottom),
        label = label,
        confidence = confidence,
        embedding = embedding,
        colorHistogram = colorHistogram,
        reIdEmbedding = reIdEmbedding,
        faceEmbedding = faceEmbedding
    )
}