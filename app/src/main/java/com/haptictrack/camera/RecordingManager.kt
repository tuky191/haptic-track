package com.haptictrack.camera

import android.Manifest
import android.content.ContentValues
import android.content.Context
import android.os.Environment
import android.os.SystemClock
import android.provider.MediaStore
import androidx.annotation.RequiresPermission
import androidx.camera.video.MediaStoreOutputOptions
import androidx.camera.video.Recording
import androidx.camera.video.VideoCapture
import androidx.camera.video.VideoRecordEvent
import java.text.SimpleDateFormat
import java.util.Locale

class RecordingManager(private val context: Context) {

    private val session = RecordingSession<Recording>()

    val isRecording: Boolean
        get() = session.isRecording

    /**
     * [onFinalized] fires for every recording, including one that has already been superseded.
     * `failed` is false for a clean stop and for a user cancel before any data was written.
     */
    @RequiresPermission(Manifest.permission.RECORD_AUDIO)
    fun startRecording(
        videoCapture: VideoCapture<androidx.camera.video.Recorder>,
        onStarted: () -> Unit,
        onFinalized: (event: VideoRecordEvent.Finalize, isLatest: Boolean, failed: Boolean) -> Unit
    ) {
        val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(System.currentTimeMillis())
        val contentValues = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, "HapticTrack_$timestamp")
            put(MediaStore.MediaColumns.MIME_TYPE, "video/mp4")
            put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/HapticTrack")
        }

        val outputOptions = MediaStoreOutputOptions.Builder(
            context.contentResolver,
            MediaStore.Video.Media.EXTERNAL_CONTENT_URI
        ).setContentValues(contentValues).build()

        val pending = videoCapture.output
            .prepareRecording(context, outputOptions)
            .withAudioEnabled()

        val token = session.begin(SystemClock.elapsedRealtime())
        val recording = pending.start(context.mainExecutor) { event ->
            when (event) {
                is VideoRecordEvent.Start -> if (session.isActive(token)) onStarted()
                is VideoRecordEvent.Finalize -> {
                    val outcome = session.onFinalize(token)
                    val emptyCancel = outcome.cancelledEarly &&
                        event.error == VideoRecordEvent.Finalize.ERROR_NO_VALID_DATA
                    onFinalized(event, outcome.isLatest, event.hasError() && !emptyCancel)
                }
            }
        }
        if (!session.attach(token, recording)) recording.stop()
    }

    fun stopRecording() {
        session.stop(SystemClock.elapsedRealtime())?.stop()
    }
}
