package com.haptictrack.tracking

import android.content.Context
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Ignore
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import java.security.MessageDigest

/**
 * Each frozen-negatives pool must come from the embedding model that ships.
 * Embeddings from different models are not comparable, and a stale pool fails
 * silently: it still loads, but skews the adaptive floor (#181).
 *
 * On failure: regenerate the pool with tools/generate_frozen_negatives.py.
 * Do not hand-edit the .meta.json.
 */
@RunWith(RobolectricTestRunner::class)
class FrozenNegativesProvenanceTest {

    private val context: Context = RuntimeEnvironment.getApplication()

    @Test
    fun `mnv3 pool was built with the shipped model`() =
        assertBuiltWith("frozen_negatives_mnv3", AppearanceEmbedder.MODEL_PATH)

    @Ignore("#181: the bundled pool is from osnet_x1_0_market and its source images are gone. Enable once regenerated.")
    @Test
    fun `osnet pool was built with the shipped model`() =
        assertBuiltWith("frozen_negatives_osnet", PersonReIdEmbedder.MODEL_ASSET)

    private fun assertBuiltWith(pool: String, shippedModel: String) {
        val meta = JSONObject(String(asset("$pool.meta.json")))
        assertEquals("$pool.bin was built with another model", shippedModel, meta.getString("model"))
        assertEquals("$shippedModel changed since $pool.bin was built",
            sha256(asset(shippedModel)), meta.getString("model_sha256"))
        assertEquals("$pool.bin does not match its .meta.json",
            sha256(asset("$pool.bin")), meta.getString("pool_sha256"))
    }

    private fun asset(name: String): ByteArray = context.assets.open(name).use { it.readBytes() }

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
}
