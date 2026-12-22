package com.haptictrack.audio

import android.content.Context
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.speech.tts.TextToSpeech
import com.haptictrack.tracking.Cue
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.shadows.AudioDeviceInfoBuilder
import org.robolectric.shadows.ShadowTextToSpeech

@RunWith(RobolectricTestRunner::class)
class VoiceGuideTest {
    private val context: Context = RuntimeEnvironment.getApplication()
    private val audio = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager

    private fun connect(vararg types: Int) = shadowOf(audio).setOutputDevices(
        types.map { AudioDeviceInfoBuilder.newBuilder().setType(it).build() })

    private fun readyGuide(): Pair<VoiceGuide, ShadowTextToSpeech> {
        val guide = VoiceGuide(context).also { it.start() }
        val tts = shadowOf(ShadowTextToSpeech.getLastTextToSpeechInstance())
        tts.onInitListener.onInit(TextToSpeech.SUCCESS)
        return guide to tts
    }

    @Test fun `only headset-like outputs are private`() {
        val private = listOf(
            AudioDeviceInfo.TYPE_BLUETOOTH_A2DP, AudioDeviceInfo.TYPE_BLE_HEADSET,
            AudioDeviceInfo.TYPE_HEARING_AID, AudioDeviceInfo.TYPE_WIRED_HEADSET,
            AudioDeviceInfo.TYPE_WIRED_HEADPHONES, AudioDeviceInfo.TYPE_USB_HEADSET)
        val audible = listOf(
            AudioDeviceInfo.TYPE_BUILTIN_SPEAKER, AudioDeviceInfo.TYPE_BUILTIN_EARPIECE,
            AudioDeviceInfo.TYPE_BLE_SPEAKER, AudioDeviceInfo.TYPE_BLUETOOTH_SCO,
            AudioDeviceInfo.TYPE_HDMI, AudioDeviceInfo.TYPE_UNKNOWN)
        assertEquals(private, (private + audible).filter(::isPrivateOutput))
    }

    @Test fun `silent on the phone speaker`() {
        connect(AudioDeviceInfo.TYPE_BUILTIN_SPEAKER)
        val (guide, tts) = readyGuide()
        guide.speak(Cue.LEVEL)
        assertNull(tts.lastSpokenText)
    }

    @Test fun `follows a headset connecting and disconnecting`() {
        connect(AudioDeviceInfo.TYPE_BUILTIN_SPEAKER)
        val (guide, tts) = readyGuide()
        connect(AudioDeviceInfo.TYPE_BUILTIN_SPEAKER, AudioDeviceInfo.TYPE_BLUETOOTH_A2DP)
        guide.speak(Cue.LEVEL)
        assertEquals("level the camera", tts.lastSpokenText)
        connect(AudioDeviceInfo.TYPE_BUILTIN_SPEAKER)
        guide.speak(Cue.MOVE_LEFT)
        assertEquals("level the camera", tts.lastSpokenText)
    }
}
