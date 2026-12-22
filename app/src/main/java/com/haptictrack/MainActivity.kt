package com.haptictrack

import android.os.Bundle
import android.view.KeyEvent
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import com.haptictrack.ui.CameraScreen
import com.haptictrack.ui.CameraViewModel
import com.haptictrack.ui.theme.HapticTrackTheme

class MainActivity : ComponentActivity() {

    private val viewModel: CameraViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            HapticTrackTheme {
                CameraScreen(viewModel)
            }
        }
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        val consumed = handleVolumeKey(
            keyCode, event?.repeatCount ?: 0, viewModel::onVolumeDown, viewModel::onVolumeUp
        )
        return consumed || super.onKeyDown(keyCode, event)
    }
}

/** Returns true if the key was a volume key. A held key auto-repeats: consumed, but acts only once. */
internal fun handleVolumeKey(
    keyCode: Int,
    repeatCount: Int,
    onVolumeDown: () -> Unit,
    onVolumeUp: () -> Unit
): Boolean {
    val action = when (keyCode) {
        KeyEvent.KEYCODE_VOLUME_DOWN -> onVolumeDown
        KeyEvent.KEYCODE_VOLUME_UP -> onVolumeUp
        else -> return false
    }
    if (repeatCount == 0) action()
    return true
}
