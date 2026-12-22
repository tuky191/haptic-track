package com.haptictrack.ui

import android.view.MotionEvent
import android.view.ScaleGestureDetector
import androidx.camera.view.PreviewView
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.VectorConverter
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.State
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.ColorMatrix
import androidx.compose.ui.graphics.LinearGradientShader
import androidx.compose.ui.graphics.RadialGradientShader
import androidx.compose.ui.graphics.ShaderBrush
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.withTransform
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.pointerInteropFilter
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.google.accompanist.permissions.ExperimentalPermissionsApi
import com.google.accompanist.permissions.rememberMultiplePermissionsState
import com.haptictrack.tracking.CaptureMode
import com.haptictrack.tracking.FramingTarget
import com.haptictrack.tracking.GuidanceMode
import com.haptictrack.tracking.SentryPhase
import com.haptictrack.tracking.TrackingFilter
import com.haptictrack.tracking.TrackingStatus
import com.haptictrack.tracking.labelMatchesFilter
import com.haptictrack.tracking.TrackingUiState
import com.haptictrack.ui.theme.HapticAmber
import com.haptictrack.ui.theme.HapticCyan
import com.haptictrack.ui.theme.HapticGreen
import com.haptictrack.ui.theme.HapticRed
import kotlin.math.abs
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

// ---------------------------------------------------------------------------
// Coordinate Transform (FILL_CENTER)
// ---------------------------------------------------------------------------

private data class FillCenterTransform(
    val scale: Float,
    val offsetX: Float,
    val offsetY: Float,
    val mappedWidth: Float,
    val mappedHeight: Float
)

private fun computeFillCenterTransform(
    viewWidth: Float,
    viewHeight: Float,
    imageWidth: Int,
    imageHeight: Int
): FillCenterTransform {
    if (imageWidth <= 0 || imageHeight <= 0) {
        return FillCenterTransform(1f, 0f, 0f, viewWidth, viewHeight)
    }

    val viewAspect = viewWidth / viewHeight
    val imageAspect = imageWidth.toFloat() / imageHeight.toFloat()

    val scale = if (imageAspect > viewAspect) {
        viewHeight / imageHeight
    } else {
        viewWidth / imageWidth
    }

    val mappedWidth = imageWidth * scale
    val mappedHeight = imageHeight * scale
    val offsetX = (viewWidth - mappedWidth) / 2f
    val offsetY = (viewHeight - mappedHeight) / 2f

    return FillCenterTransform(scale, offsetX, offsetY, mappedWidth, mappedHeight)
}

private fun FillCenterTransform.toScreenX(normalizedX: Float): Float =
    offsetX + normalizedX * mappedWidth

private fun FillCenterTransform.toScreenY(normalizedY: Float): Float =
    offsetY + normalizedY * mappedHeight

private fun FillCenterTransform.toNormalizedX(screenX: Float): Float =
    (screenX - offsetX) / mappedWidth

private fun FillCenterTransform.toNormalizedY(screenY: Float): Float =
    (screenY - offsetY) / mappedHeight

// ---------------------------------------------------------------------------
// Main Screen
// ---------------------------------------------------------------------------

@OptIn(ExperimentalPermissionsApi::class, ExperimentalComposeUiApi::class)
@Composable
fun CameraScreen(viewModel: CameraViewModel = viewModel()) {
    val permissions = rememberMultiplePermissionsState(
        listOf(
            android.Manifest.permission.CAMERA,
            android.Manifest.permission.RECORD_AUDIO
        )
    )

    val uiState by viewModel.uiState.collectAsStateWithLifecycle()

    // Keep the screen awake for the whole session (recording, tracking, or sentry armed) so a
    // display timeout can't tear down the camera mid-shoot. Stealth mode still blacks the screen.
    val view = LocalView.current
    val sessionActive = uiState.isRecording ||
        uiState.status != TrackingStatus.IDLE ||
        uiState.sentryEnabled
    DisposableEffect(sessionActive) {
        view.keepScreenOn = sessionActive
        onDispose { view.keepScreenOn = false }
    }

    // Track foreground state so a recording teardown from intentional backgrounding
    // (home / app-switch) doesn't trigger the failure alarm.
    val foregroundOwner = LocalLifecycleOwner.current
    DisposableEffect(foregroundOwner) {
        val obs = LifecycleEventObserver { _, e ->
            when (e) {
                Lifecycle.Event.ON_RESUME -> viewModel.setForeground(true)
                Lifecycle.Event.ON_PAUSE -> viewModel.setForeground(false)
                else -> {}
            }
        }
        foregroundOwner.lifecycle.addObserver(obs)
        onDispose { foregroundOwner.lifecycle.removeObserver(obs) }
    }

    if (permissions.allPermissionsGranted) {
        val lifecycleOwner = LocalLifecycleOwner.current
        val context = LocalContext.current
        val previewView = remember {
            PreviewView(context).apply {
                scaleType = PreviewView.ScaleType.FILL_CENTER
            }
        }

        LaunchedEffect(Unit) {
            viewModel.startCamera(lifecycleOwner, previewView)
        }

        // --- Animations ---

        val light = remember { SubjectLightAnim() }
        val lightPhase = when {
            uiState.status == TrackingStatus.LOCKED && uiState.trackedObject != null -> LightPhase.LOCKED
            uiState.status == TrackingStatus.LOST && uiState.trackedObject != null -> LightPhase.LOST
            uiState.status == TrackingStatus.IDLE && uiState.sentryPhase == SentryPhase.INSPECTING &&
                uiState.sentryInspectBox != null -> LightPhase.INSPECTING
            else -> LightPhase.NONE
        }
        val lightBox = when (lightPhase) {
            LightPhase.LOCKED, LightPhase.LOST -> uiState.trackedObject?.boundingBox
            LightPhase.INSPECTING -> uiState.sentryInspectBox
            LightPhase.NONE -> null
        }

        LaunchedEffect(lightPhase) {
            when (lightPhase) {
                LightPhase.LOCKED, LightPhase.INSPECTING -> {
                    // The one authored motion: the shade starts close in and the light opens outward.
                    if (light.depth.value < 0.01f) light.spread.snapTo(LIGHT_ARRIVAL_SPREAD)
                    launch { light.spread.animateTo(1f, tween(450, easing = FastOutSlowInEasing)) }
                    light.depth.animateTo(
                        if (lightPhase == LightPhase.LOCKED) 1f else 0.5f,
                        tween(450, easing = FastOutSlowInEasing)
                    )
                }
                LightPhase.LOST -> {
                    // No subject to light: leave a faint, wide trace where it was last seen,
                    // draining over the search timeout.
                    launch { light.spread.animateTo(LIGHT_LOST_SPREAD, tween(300, easing = FastOutSlowInEasing)) }
                    light.depth.animateTo(LIGHT_LOST_DEPTH, tween(300, easing = FastOutSlowInEasing))
                    light.depth.animateTo(0f, tween(LOST_LINGER_MS, easing = LinearEasing))
                }
                LightPhase.NONE -> light.depth.animateTo(0f, tween(300, easing = FastOutSlowInEasing))
            }
        }

        // Follow the box with a critically damped spring so detector jitter doesn't shimmer.
        LaunchedEffect(lightBox) {
            val b = lightBox ?: return@LaunchedEffect
            val target = Rect(b.left, b.top, b.right, b.bottom)
            if (light.depth.value < 0.01f) light.box.snapTo(target)
            else light.box.animateTo(target, spring(stiffness = Spring.StiffnessMedium))
        }

        val driftShadeSpec = spring<Float>(stiffness = Spring.StiffnessLow)
        val locked = lightPhase == LightPhase.LOCKED
        val shadeX = animateFloatAsState(
            if (locked) driftShade(uiState.driftX) else 0f, driftShadeSpec, label = "driftShadeX"
        )
        val shadeY = animateFloatAsState(
            if (locked) driftShade(uiState.driftY) else 0f, driftShadeSpec, label = "driftShadeY"
        )

        val lost = uiState.status == TrackingStatus.LOST
        val saturation by animateFloatAsState(
            targetValue = if (lost) lostSaturation(uiState.subjectLightStrength) else 1f,
            animationSpec = tween(if (lost) 300 else 250, easing = FastOutSlowInEasing),
            label = "saturation"
        )
        val viewfinderFilter = remember(saturation) {
            if (saturation >= 0.999f) null
            else ColorFilter.colorMatrix(ColorMatrix().apply { setToSaturation(saturation) })
        }

        // --- Zoom indicator fade-out ---
        val zoomIndicatorOpacity = remember { Animatable(0f) }
        LaunchedEffect(uiState.showZoomIndicator) {
            if (uiState.showZoomIndicator) {
                zoomIndicatorOpacity.snapTo(1f)
            } else {
                zoomIndicatorOpacity.animateTo(0f, tween(500, easing = FastOutSlowInEasing))
            }
        }

        // --- Recording timer ---
        var elapsedSeconds by remember { mutableIntStateOf(0) }
        LaunchedEffect(uiState.isRecording) {
            if (uiState.isRecording) {
                elapsedSeconds = 0
                while (true) {
                    delay(1000L)
                    elapsedSeconds++
                }
            } else {
                elapsedSeconds = 0
            }
        }

        // --- Pinch-to-zoom ---
        val scaleDetector = remember {
            ScaleGestureDetector(context, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
                override fun onScale(detector: ScaleGestureDetector): Boolean {
                    viewModel.onPinchZoom(detector.scaleFactor)
                    return true
                }
                override fun onScaleEnd(detector: ScaleGestureDetector) {
                    viewModel.hideZoomIndicator()
                }
            })
        }
        var isScaling by remember { mutableStateOf(false) }

        // --- Debug sheet ---
        var showDebugSheet by remember { mutableStateOf(false) }

        Box(modifier = Modifier.fillMaxSize()) {
            // Camera preview (hidden — surface routed to SurfaceTextureFrameReader)
            AndroidView(
                factory = { previewView },
                modifier = Modifier
                    .fillMaxSize()
                    .pointerInteropFilter { event ->
                        if (uiState.stealthMode) return@pointerInteropFilter true

                        scaleDetector.onTouchEvent(event)

                        if (scaleDetector.isInProgress) {
                            isScaling = true
                            return@pointerInteropFilter true
                        }

                        when (event.action) {
                            MotionEvent.ACTION_DOWN -> {
                                isScaling = false
                                true
                            }
                            MotionEvent.ACTION_UP -> {
                                if (!isScaling && event.pointerCount <= 1) {
                                    val transform = computeFillCenterTransform(
                                        previewView.width.toFloat(),
                                        previewView.height.toFloat(),
                                        uiState.sourceImageWidth,
                                        uiState.sourceImageHeight
                                    )
                                    val normalizedX = transform.toNormalizedX(event.x)
                                    val normalizedY = transform.toNormalizedY(event.y)
                                    viewModel.onTapToLock(normalizedX, normalizedY)
                                }
                                isScaling = false
                                true
                            }
                            else -> true
                        }
                    }
            )

            // Viewfinder from SurfaceTexture GL thread
            if (!uiState.stealthMode) {
                val viewfinderBmp by viewModel.viewfinderBitmap.collectAsStateWithLifecycle()
                viewfinderBmp?.let { bmp ->
                    Image(
                        bitmap = bmp.asImageBitmap(),
                        contentDescription = null,
                        modifier = Modifier.fillMaxSize(),
                        contentScale = ContentScale.Crop,
                        colorFilter = viewfinderFilter
                    )
                }
            }

            // Stealth overlay
            if (uiState.stealthMode) {
                Box(modifier = Modifier.fillMaxSize().background(Color.Black))
            }

            // Loading overlay
            if (!uiState.isReady) {
                Box(
                    modifier = Modifier.fillMaxSize().background(Color.Black),
                    contentAlignment = Alignment.Center
                ) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        CircularProgressIndicator(color = Color.White, strokeWidth = 2.dp)
                        Spacer(modifier = Modifier.height(16.dp))
                        Text(uiState.loadingStatus, color = Color.White.copy(alpha = 0.7f), fontSize = 13.sp)
                    }
                }
            }

            if (!uiState.stealthMode) {
                // Tracking overlay (subject light)
                TrackingOverlay(state = uiState, light = light, shadeX = shadeX, shadeY = shadeY)

                // Top HUD
                val showZoomAlways = uiState.status == TrackingStatus.LOCKED || uiState.status == TrackingStatus.LOST
                val zoomAlpha = if (showZoomAlways) 1f else zoomIndicatorOpacity.value

                Column(
                    modifier = Modifier
                        .align(Alignment.TopCenter)
                        .fillMaxWidth()
                        .statusBarsPadding(),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    TopBar(
                        isRecording = uiState.isRecording,
                        elapsedSeconds = elapsedSeconds,
                        zoomRatio = uiState.currentZoomRatio,
                        zoomAlpha = zoomAlpha,
                        onSettingsClick = { showDebugSheet = true }
                    )
                    StatusIndicator(
                        status = uiState.status,
                        label = uiState.trackedObject?.label
                    )
                    if (uiState.recordingError && !uiState.isRecording) {
                        RecordingErrorBanner(onDismiss = { viewModel.dismissRecordingError() })
                    }
                }

                // Bottom controls
                BottomControls(
                    isRecording = uiState.isRecording,
                    captureMode = uiState.captureMode,
                    trackingFilter = uiState.trackingFilter,
                    showFlip = uiState.status == TrackingStatus.IDLE,
                    showClear = uiState.status != TrackingStatus.IDLE,
                    isIdle = uiState.status == TrackingStatus.IDLE,
                    sentryEnabled = uiState.sentryEnabled,
                    sentrySummary = run {
                        val who = when (uiState.sentryCriteria.gender) {
                            com.haptictrack.tracking.GenderFilter.MALE -> "Men"
                            com.haptictrack.tracking.GenderFilter.FEMALE -> "Women"
                            com.haptictrack.tracking.GenderFilter.ANY -> "Anyone"
                        }
                        val phase = if (uiState.sentryEnabled) " · ${uiState.sentryPhase}" else ""
                        "$who · ${viewModel.sentryAgeLabel()}$phase"
                    },
                    guidanceMode = uiState.guidanceMode,
                    framingTarget = uiState.framingTarget,
                    onSentryToggle = { viewModel.toggleSentry() },
                    onShutterClick = { viewModel.toggleRecording() },
                    onFlipClick = { viewModel.switchCamera() },
                    onClearClick = { viewModel.clearTracking() },
                    onModeToggle = { viewModel.toggleCaptureMode() },
                    onFilterCycle = { viewModel.cycleTrackingFilter() },
                    onGuidanceCycle = { viewModel.cycleGuidanceMode() },
                    onFramingCycle = { viewModel.cycleFramingTarget() },
                    modifier = Modifier.align(Alignment.BottomCenter)
                )

                // Debug bottom sheet
                if (showDebugSheet) {
                    DebugBottomSheet(
                        uiState = uiState,
                        onToggleIsp = { viewModel.toggleIspStabilization() },
                        onToggleGyro = { viewModel.toggleGyroEis() },
                        onToggleHorizonLock = { viewModel.toggleHorizonLock() },
                        onToggleFhd60Vdis = { viewModel.toggleFhd60Vdis() },
                        onGyroStrengthChange = { viewModel.setGyroStrength(it) },
                        onToggleAdaptive = { viewModel.toggleAdaptiveEis() },
                        onToggleTranslation = { viewModel.toggleTranslationEis() },
                        onToggleLeash = { viewModel.toggleLeash() },
                        onToggleOis = { viewModel.toggleOisCompensation() },
                        onHapticStrengthChange = { viewModel.setHapticStrength(it) },
                        onSubjectLightChange = { viewModel.setSubjectLightStrength(it) },
                        onToggleSentry = { viewModel.toggleSentry() },
                        onSentryGenderCycle = { viewModel.cycleSentryGender() },
                        onSentryAgeCycle = { viewModel.cycleSentryAgeGroup() },
                        sentryAgeLabel = viewModel.sentryAgeLabel(),
                        onDismiss = { showDebugSheet = false }
                    )
                }
            }
        }
    } else {
        LaunchedEffect(Unit) {
            permissions.launchMultiplePermissionRequest()
        }
        Box(modifier = Modifier.fillMaxSize().background(Color.Black), contentAlignment = Alignment.Center) {
            Text("Camera and microphone permissions required", color = Color.White.copy(alpha = 0.7f), fontSize = 14.sp)
        }
    }
}

/** Loud banner shown when recording stopped unexpectedly. Tap to dismiss. */
@Composable
private fun RecordingErrorBanner(onDismiss: () -> Unit) {
    Text(
        text = "● RECORDING STOPPED — tap to dismiss",
        color = Color.White,
        fontSize = 13.sp,
        fontWeight = FontWeight.Bold,
        modifier = Modifier
            .padding(top = 8.dp)
            .clip(RoundedCornerShape(8.dp))
            .clickable(onClick = onDismiss)
            .background(Color(0xFFD32F2F), RoundedCornerShape(8.dp))
            .padding(horizontal = 16.dp, vertical = 8.dp)
    )
}

// ---------------------------------------------------------------------------
// Top Bar
// ---------------------------------------------------------------------------

@Composable
private fun TopBar(
    isRecording: Boolean,
    elapsedSeconds: Int,
    zoomRatio: Float,
    zoomAlpha: Float,
    onSettingsClick: () -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        // Left: recording indicator or empty space
        Box(modifier = Modifier.weight(1f), contentAlignment = Alignment.CenterStart) {
            if (isRecording) {
                RecordingIndicator(elapsedSeconds)
            }
        }

        // Center: zoom pill
        ZoomPill(zoomRatio, zoomAlpha)

        // Right: settings gear
        Box(modifier = Modifier.weight(1f), contentAlignment = Alignment.CenterEnd) {
            CircleIconButton(
                icon = Icons.Filled.Settings,
                contentDescription = "Settings",
                onClick = onSettingsClick,
                size = 40.dp
            )
        }
    }
}

@Composable
private fun RecordingIndicator(elapsedSeconds: Int) {
    val dotAlpha = remember { Animatable(1f) }
    LaunchedEffect(Unit) {
        while (true) {
            dotAlpha.animateTo(0.3f, tween(500))
            dotAlpha.animateTo(1f, tween(500))
        }
    }

    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier
            .background(Color.Black.copy(alpha = 0.4f), RoundedCornerShape(16.dp))
            .padding(horizontal = 10.dp, vertical = 6.dp)
    ) {
        Canvas(Modifier.size(8.dp)) {
            drawCircle(HapticRed.copy(alpha = dotAlpha.value))
        }
        Spacer(Modifier.width(6.dp))
        Text(
            text = "%02d:%02d".format(elapsedSeconds / 60, elapsedSeconds % 60),
            color = Color.White,
            fontSize = 14.sp,
            fontWeight = FontWeight.Medium,
            fontFamily = FontFamily.Monospace
        )
    }
}

@Composable
private fun ZoomPill(zoomRatio: Float, alpha: Float) {
    Text(
        text = "%.1f×".format(zoomRatio),
        color = Color.White.copy(alpha = alpha),
        fontSize = 14.sp,
        fontWeight = FontWeight.SemiBold,
        modifier = Modifier
            .background(
                Color.Black.copy(alpha = 0.4f * alpha),
                RoundedCornerShape(16.dp)
            )
            .padding(horizontal = 14.dp, vertical = 6.dp)
    )
}

// ---------------------------------------------------------------------------
// Status Indicator
// ---------------------------------------------------------------------------

@Composable
private fun StatusIndicator(
    status: TrackingStatus,
    label: String?,
    modifier: Modifier = Modifier
) {
    val (text, color) = when (status) {
        TrackingStatus.IDLE -> "Tap to track" to Color.White.copy(alpha = 0.5f)
        TrackingStatus.SEARCHING -> "Searching" to HapticAmber
        TrackingStatus.LOCKED -> (if (label != null) "Tracking · $label" else "Tracking") to HapticGreen
        TrackingStatus.LOST -> "Lost" to HapticRed
    }

    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = modifier
            .padding(top = 2.dp)
            .background(Color.Black.copy(alpha = 0.25f), RoundedCornerShape(12.dp))
            .padding(horizontal = 10.dp, vertical = 4.dp)
    ) {
        if (status != TrackingStatus.IDLE) {
            Canvas(Modifier.size(6.dp)) {
                drawCircle(color)
            }
            Spacer(Modifier.width(6.dp))
        }
        Text(
            text = text,
            color = color,
            fontSize = 12.sp,
            fontWeight = FontWeight.Medium
        )
    }
}

// ---------------------------------------------------------------------------
// Bottom Controls
// ---------------------------------------------------------------------------

@Composable
private fun BottomControls(
    isRecording: Boolean,
    captureMode: CaptureMode,
    trackingFilter: TrackingFilter,
    showFlip: Boolean,
    showClear: Boolean,
    isIdle: Boolean,
    sentryEnabled: Boolean,
    sentrySummary: String,
    guidanceMode: GuidanceMode,
    framingTarget: FramingTarget,
    onSentryToggle: () -> Unit,
    onShutterClick: () -> Unit,
    onFlipClick: () -> Unit,
    onClearClick: () -> Unit,
    onModeToggle: () -> Unit,
    onFilterCycle: () -> Unit,
    onGuidanceCycle: () -> Unit,
    onFramingCycle: () -> Unit,
    modifier: Modifier = Modifier
) {
    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        modifier = modifier
            .fillMaxWidth()
            .navigationBarsPadding()
            .padding(bottom = 24.dp)
    ) {
        // Sentry auto-lock pill — visible while idle, or whenever sentry is armed.
        if ((isIdle && !isRecording) || sentryEnabled) {
            SentryPill(sentryEnabled, sentrySummary, onSentryToggle)
            Spacer(Modifier.height(8.dp))
        }

        // Tracking filter (IDLE only)
        if (isIdle && !isRecording) {
            TrackingFilterPill(trackingFilter, onFilterCycle)
            Spacer(Modifier.height(8.dp))
        }

        // Guidance coach toggle (always visible so users can arm it before locking)
        GuidancePill(guidanceMode, onGuidanceCycle)
        Spacer(Modifier.height(8.dp))
        if (guidanceMode != GuidanceMode.OFF) {
            FramingPill(framingTarget, onFramingCycle)
            Spacer(Modifier.height(8.dp))
        }

        // Mode selector
        if (!isRecording) {
            CaptureModePill(captureMode, onModeToggle)
            Spacer(Modifier.height(20.dp))
        } else {
            Spacer(Modifier.height(52.dp))
        }

        // Controls row: [flip] [shutter] [clear]
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 48.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            if (showFlip) {
                CircleIconButton(
                    icon = Icons.Filled.Refresh,
                    contentDescription = "Switch camera",
                    onClick = onFlipClick
                )
            } else {
                Spacer(Modifier.size(48.dp))
            }

            ShutterButton(
                isRecording = isRecording,
                onClick = onShutterClick
            )

            if (showClear) {
                CircleIconButton(
                    icon = Icons.Filled.Close,
                    contentDescription = "Clear tracking",
                    onClick = onClearClick
                )
            } else {
                Spacer(Modifier.size(48.dp))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Shutter Button
// ---------------------------------------------------------------------------

@Composable
private fun ShutterButton(
    isRecording: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val innerSize by animateDpAsState(
        targetValue = if (isRecording) 24.dp else 56.dp,
        animationSpec = tween(200, easing = FastOutSlowInEasing),
        label = "shutterInner"
    )
    val innerCorner by animateDpAsState(
        targetValue = if (isRecording) 6.dp else 28.dp,
        animationSpec = tween(200, easing = FastOutSlowInEasing),
        label = "shutterCorner"
    )
    val innerColor by animateColorAsState(
        targetValue = if (isRecording) HapticRed else Color.White,
        animationSpec = tween(200),
        label = "shutterColor"
    )

    Box(
        modifier = modifier
            .size(72.dp)
            .clip(CircleShape)
            .clickable(onClick = onClick),
        contentAlignment = Alignment.Center
    ) {
        // Outer ring
        Box(
            Modifier
                .fillMaxSize()
                .border(4.dp, Color.White.copy(alpha = 0.9f), CircleShape)
        )
        // Inner shape (circle when idle, rounded square when recording)
        Box(
            Modifier
                .size(innerSize)
                .background(innerColor, RoundedCornerShape(innerCorner))
        )
    }
}

// ---------------------------------------------------------------------------
// Capture Mode Pill
// ---------------------------------------------------------------------------

@Composable
private fun CaptureModePill(
    captureMode: CaptureMode,
    onToggle: () -> Unit,
    modifier: Modifier = Modifier
) {
    var totalDrag by remember { mutableStateOf(0f) }

    Row(
        modifier = modifier
            .background(Color.Black.copy(alpha = 0.3f), RoundedCornerShape(16.dp))
            .padding(horizontal = 4.dp, vertical = 2.dp)
            .pointerInput(Unit) {
                detectHorizontalDragGestures(
                    onDragEnd = {
                        if (abs(totalDrag) > 50f) {
                            onToggle()
                        }
                        totalDrag = 0f
                    },
                    onHorizontalDrag = { _, dragAmount ->
                        totalDrag += dragAmount
                    }
                )
            },
        horizontalArrangement = Arrangement.spacedBy(2.dp)
    ) {
        ModeLabel("VIDEO", selected = captureMode == CaptureMode.VIDEO)
        ModeLabel("PHOTO", selected = captureMode == CaptureMode.PHOTO)
    }
}

@Composable
private fun ModeLabel(text: String, selected: Boolean) {
    Text(
        text = text,
        color = if (selected) Color.White else Color.White.copy(alpha = 0.4f),
        fontSize = 12.sp,
        fontWeight = if (selected) FontWeight.Bold else FontWeight.Normal,
        modifier = Modifier
            .background(
                if (selected) Color.White.copy(alpha = 0.12f) else Color.Transparent,
                RoundedCornerShape(12.dp)
            )
            .padding(horizontal = 14.dp, vertical = 4.dp)
    )
}

// ---------------------------------------------------------------------------
// Tracking Filter Pill
// ---------------------------------------------------------------------------

@Composable
private fun TrackingFilterPill(
    filter: TrackingFilter,
    onCycle: () -> Unit,
    modifier: Modifier = Modifier
) {
    val label = when (filter) {
        TrackingFilter.ALL -> "All"
        TrackingFilter.PERSON_ONLY -> "People"
        TrackingFilter.PETS -> "Pets"
        TrackingFilter.NON_PERSON_ONLY -> "Things"
    }

    Text(
        text = label,
        color = when (filter) {
            TrackingFilter.ALL -> Color.White.copy(alpha = 0.6f)
            TrackingFilter.PERSON_ONLY -> HapticGreen
            TrackingFilter.PETS -> HapticCyan
            TrackingFilter.NON_PERSON_ONLY -> HapticAmber
        },
        fontSize = 12.sp,
        fontWeight = FontWeight.Medium,
        modifier = modifier
            .clip(RoundedCornerShape(12.dp))
            .clickable(onClick = onCycle)
            .background(Color.Black.copy(alpha = 0.3f), RoundedCornerShape(12.dp))
            .padding(horizontal = 14.dp, vertical = 4.dp)
    )
}

/** Main-screen sentry auto-lock toggle. Tap to arm/disarm; shows criteria + live phase when armed. */
@Composable
private fun SentryPill(
    enabled: Boolean,
    summary: String,
    onToggle: () -> Unit,
    modifier: Modifier = Modifier
) {
    val color = if (enabled) HapticAmber else Color.White.copy(alpha = 0.55f)
    Text(
        text = if (enabled) "◎ SENTRY · $summary" else "○ SENTRY",
        color = color,
        fontSize = 12.sp,
        fontWeight = FontWeight.SemiBold,
        modifier = modifier
            .clip(RoundedCornerShape(12.dp))
            .clickable(onClick = onToggle)
            .background(
                if (enabled) HapticAmber.copy(alpha = 0.18f) else Color.Black.copy(alpha = 0.3f),
                RoundedCornerShape(12.dp)
            )
            .padding(horizontal = 14.dp, vertical = 5.dp)
    )
}

@Composable
private fun GuidancePill(mode: GuidanceMode, onCycle: () -> Unit, modifier: Modifier = Modifier) {
    val (label, on) = when (mode) {
        GuidanceMode.OFF -> "COACH off" to false
        GuidanceMode.HAPTIC -> "COACH · haptic" to true
        GuidanceMode.VOICE -> "COACH · voice" to true
        GuidanceMode.BOTH -> "COACH · both" to true
    }
    Text(
        text = label,
        color = if (on) HapticAmber else Color.White.copy(alpha = 0.55f),
        fontSize = 12.sp,
        fontWeight = FontWeight.SemiBold,
        modifier = modifier
            .clip(RoundedCornerShape(12.dp))
            .clickable(onClick = onCycle)
            .background(
                if (on) HapticAmber.copy(alpha = 0.18f) else Color.Black.copy(alpha = 0.3f),
                RoundedCornerShape(12.dp)
            )
            .padding(horizontal = 14.dp, vertical = 5.dp)
    )
}

@Composable
private fun FramingPill(target: FramingTarget, onCycle: () -> Unit, modifier: Modifier = Modifier) {
    val label = when (target) {
        FramingTarget.FULL_BODY -> "frame: full body"
        FramingTarget.UPPER_BODY -> "frame: upper body"
        FramingTarget.FACE_HEAD -> "frame: face"
    }
    Text(
        text = label,
        color = Color.White.copy(alpha = 0.8f),
        fontSize = 12.sp,
        fontWeight = FontWeight.Medium,
        modifier = modifier
            .clip(RoundedCornerShape(12.dp))
            .clickable(onClick = onCycle)
            .background(Color.Black.copy(alpha = 0.3f), RoundedCornerShape(12.dp))
            .padding(horizontal = 14.dp, vertical = 4.dp)
    )
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

@Composable
private fun CircleIconButton(
    icon: ImageVector,
    contentDescription: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    size: Dp = 48.dp,
    tint: Color = Color.White
) {
    IconButton(
        onClick = onClick,
        modifier = modifier
            .size(size)
            .background(Color.Black.copy(alpha = 0.4f), CircleShape)
    ) {
        Icon(
            imageVector = icon,
            contentDescription = contentDescription,
            tint = tint,
            modifier = Modifier.size(size * 0.5f)
        )
    }
}

// ---------------------------------------------------------------------------
// Tracking Overlay
// ---------------------------------------------------------------------------

private enum class LightPhase { NONE, INSPECTING, LOCKED, LOST }

/** Animated subject-light state. Read only in the draw phase so it never recomposes the screen. */
private class SubjectLightAnim {
    /** Lit box in normalized picture coordinates. */
    val box = Animatable(Rect.Zero, Rect.VectorConverter)
    /** Share of the full scrim currently applied (1 = locked, 0.5 = sentry inspecting). */
    val depth = Animatable(0f)
    /** Multiplier on the light's radius. */
    val spread = Animatable(1f)
}

private const val LIGHT_ARRIVAL_SPREAD = 0.6f
private const val LIGHT_LOST_SPREAD = 1.6f
private const val LIGHT_LOST_DEPTH = 0.35f
/** Matches the re-acquisition timeout (maxFramesLost = 450 frames at ~30 fps). */
private const val LOST_LINGER_MS = 15_000

// Unit shaders, built once and placed with a draw transform — nothing is allocated per frame.
// Stops ease in and out so no edge or shape is perceivable.
private val scrimBrush = ShaderBrush(
    RadialGradientShader(
        center = Offset.Zero,
        radius = 1f,
        colors = listOf(0f, 0f, 0.16f, 0.5f, 0.84f, 1f).map { Color.Black.copy(alpha = it) },
        colorStops = listOf(0f) + listOf(0f, 0.25f, 0.5f, 0.75f, 1f).map { LIGHT_CLEAR_CORE + (1f - LIGHT_CLEAR_CORE) * it }
    )
)
private val liftBrush = ShaderBrush(
    RadialGradientShader(
        center = Offset.Zero,
        radius = 1f,
        colors = listOf(1f, 0.84f, 0.5f, 0.16f, 0f).map { Color.White.copy(alpha = it) }
    )
)
private val driftColors = listOf(1f, 0.56f, 0.25f, 0.06f, 0f).map { Color.Black.copy(alpha = it) }
private val driftBrushX = ShaderBrush(LinearGradientShader(Offset.Zero, Offset(1f, 0f), driftColors))
private val driftBrushY = ShaderBrush(LinearGradientShader(Offset.Zero, Offset(0f, 1f), driftColors))

/** How far past the detection box the idle lift reaches before it has fully faded. */
private const val IDLE_LIFT_REACH = 0.75f

@Composable
private fun TrackingOverlay(
    state: TrackingUiState,
    light: SubjectLightAnim,
    shadeX: State<Float>,
    shadeY: State<Float>
) {
    val minFeatherPx = with(LocalDensity.current) { 32.dp.toPx() }
    val strength = state.subjectLightStrength

    Canvas(modifier = Modifier.fillMaxSize()) {
        val transform = computeFillCenterTransform(
            size.width, size.height,
            state.sourceImageWidth, state.sourceImageHeight
        )
        val depth = light.depth.value
        val box = light.box.value
        val left = transform.toScreenX(box.left)
        val top = transform.toScreenY(box.top)
        val w = transform.toScreenX(box.right) - left
        val h = transform.toScreenY(box.bottom) - top
        val cx = left + w / 2f
        val cy = top + h / 2f

        // Idle: a barely-there lift on each tappable detection.
        val lift = idleLiftAlpha(strength) * (1f - depth)
        if (state.status == TrackingStatus.IDLE && lift > 0f) {
            for (obj in state.detectedObjects) {
                if (!labelMatchesFilter(obj.label, state.trackingFilter)) continue
                val b = obj.boundingBox
                withTransform({
                    translate(transform.toScreenX(b.centerX()), transform.toScreenY(b.centerY()))
                    scale(
                        b.width() * transform.mappedWidth * IDLE_LIFT_REACH,
                        b.height() * transform.mappedHeight * IDLE_LIFT_REACH,
                        pivot = Offset.Zero
                    )
                }) {
                    drawRect(liftBrush, topLeft = Offset(-1f, -1f), size = Size(2f, 2f), alpha = lift)
                }
            }
        }

        // Locked / inspecting / lost trace: the scene falls back, the subject's region stays clear.
        val scrim = scrimAlpha(strength) * depth
        if (scrim > 0f && w > 0f && h > 0f) {
            val spread = light.spread.value
            val rx = lightRadius(w, minOf(w, h), minFeatherPx) * spread
            val ry = lightRadius(h, minOf(w, h), minFeatherPx) * spread
            withTransform({
                translate(cx, cy)
                scale(rx, ry, pivot = Offset.Zero)
            }) {
                drawRect(
                    scrimBrush,
                    topLeft = Offset(-cx / rx, -cy / ry),
                    size = Size(size.width / rx, size.height / ry),
                    alpha = scrim
                )
            }

            // Drifting: deeper on the side to pan away from, fading to nothing at the subject.
            val extra = scrim * DRIFT_EXTRA_DEPTH
            val sx = shadeX.value
            if (sx != 0f) {
                val edge = if (sx > 0f) 0f else size.width
                withTransform({
                    translate(left = edge)
                    scale(cx.coerceIn(0f, size.width) - edge, 1f, pivot = Offset.Zero)
                }) {
                    drawRect(driftBrushX, size = Size(1f, size.height), alpha = extra * abs(sx))
                }
            }
            val sy = shadeY.value
            if (sy != 0f) {
                val edge = if (sy > 0f) 0f else size.height
                withTransform({
                    translate(top = edge)
                    scale(1f, cy.coerceIn(0f, size.height) - edge, pivot = Offset.Zero)
                }) {
                    drawRect(driftBrushY, size = Size(size.width, 1f), alpha = extra * abs(sy))
                }
            }
        }

        // Sentry Phase 2: gender/age label above the locked subject.
        if (state.status == TrackingStatus.LOCKED) {
            state.trackedObject?.faceAttributes?.let { attr ->
                val ageText = attr.ageBucket.ifEmpty { attr.age.toString() }
                drawAttributeLabel("${attr.genderLabel} · $ageText", left.coerceIn(0f, size.width), top)
            }
        }
    }
}

private val attrLabelPaint = android.graphics.Paint().apply {
    isAntiAlias = true
    textSize = 38f
    typeface = android.graphics.Typeface.DEFAULT_BOLD
    color = android.graphics.Color.WHITE
    setShadowLayer(6f, 0f, 0f, android.graphics.Color.BLACK)
}

private fun DrawScope.drawAttributeLabel(text: String, left: Float, top: Float) {
    val y = (top - 14f).coerceAtLeast(40f)
    drawContext.canvas.nativeCanvas.drawText(text, left, y, attrLabelPaint)
}

// ---------------------------------------------------------------------------
// Debug Bottom Sheet
// ---------------------------------------------------------------------------

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun DebugBottomSheet(
    uiState: TrackingUiState,
    onToggleIsp: () -> Unit,
    onToggleGyro: () -> Unit,
    onToggleHorizonLock: () -> Unit,
    onToggleFhd60Vdis: () -> Unit,
    onGyroStrengthChange: (Float) -> Unit,
    onToggleAdaptive: () -> Unit,
    onToggleTranslation: () -> Unit,
    onToggleLeash: () -> Unit,
    onToggleOis: () -> Unit,
    onHapticStrengthChange: (Float) -> Unit,
    onSubjectLightChange: (Float) -> Unit,
    onToggleSentry: () -> Unit,
    onSentryGenderCycle: () -> Unit,
    onSentryAgeCycle: () -> Unit,
    sentryAgeLabel: String,
    onDismiss: () -> Unit
) {
    ModalBottomSheet(
        onDismissRequest = onDismiss,
        containerColor = Color(0xFF1A1A1A),
        contentColor = Color.White
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(bottom = 32.dp)
        ) {
            Text(
                text = "STABILIZATION",
                color = Color.White.copy(alpha = 0.4f),
                fontSize = 11.sp,
                fontWeight = FontWeight.SemiBold,
                letterSpacing = 1.5.sp,
                modifier = Modifier.padding(horizontal = 24.dp, vertical = 8.dp)
            )

            SettingRow("ISP Stabilization", uiState.ispStabilization, onToggleIsp)
            SettingRow("Gyro EIS", uiState.gyroEis, onToggleGyro)
            SettingRow("Horizon Lock", uiState.horizonLock, onToggleHorizonLock)
            SettingRow("FHD 60fps + VDIS (off = 4K30)", uiState.fhd60Vdis, onToggleFhd60Vdis)

            if (uiState.gyroEis) {
                // Strength slider
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 24.dp, vertical = 4.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        "Strength",
                        color = Color.White,
                        fontSize = 14.sp,
                        modifier = Modifier.weight(0.35f)
                    )
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier.weight(0.65f)
                    ) {
                        Text("Lo", color = Color.White.copy(alpha = 0.35f), fontSize = 11.sp)
                        Slider(
                            value = uiState.gyroStrength,
                            onValueChange = onGyroStrengthChange,
                            modifier = Modifier.weight(1f).height(32.dp),
                            colors = SliderDefaults.colors(
                                thumbColor = Color.White,
                                activeTrackColor = Color.White.copy(alpha = 0.5f),
                                inactiveTrackColor = Color.White.copy(alpha = 0.12f)
                            )
                        )
                        Text("Hi", color = Color.White.copy(alpha = 0.35f), fontSize = 11.sp)
                    }
                }

                SettingRow("Adaptive Smoothing", uiState.adaptiveEis, onToggleAdaptive)
                SettingRow("Translation Correction", uiState.translationEis, onToggleTranslation)
                SettingRow("Leash", uiState.leashEnabled, onToggleLeash)
                SettingRow("OIS Compensation", uiState.oisCompensation, onToggleOis)
            }

            Spacer(Modifier.height(8.dp))

            Text(
                text = "HAPTICS",
                color = Color.White.copy(alpha = 0.4f),
                fontSize = 11.sp,
                fontWeight = FontWeight.SemiBold,
                letterSpacing = 1.5.sp,
                modifier = Modifier.padding(horizontal = 24.dp, vertical = 8.dp)
            )

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 24.dp, vertical = 4.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    "Strength",
                    color = Color.White,
                    fontSize = 14.sp,
                    modifier = Modifier.weight(0.35f)
                )
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.weight(0.65f)
                ) {
                    Text("Off", color = Color.White.copy(alpha = 0.35f), fontSize = 11.sp)
                    Slider(
                        value = uiState.hapticStrength,
                        onValueChange = onHapticStrengthChange,
                        modifier = Modifier.weight(1f).height(32.dp),
                        colors = SliderDefaults.colors(
                            thumbColor = Color.White,
                            activeTrackColor = Color.White.copy(alpha = 0.5f),
                            inactiveTrackColor = Color.White.copy(alpha = 0.12f)
                        )
                    )
                    Text("Max", color = Color.White.copy(alpha = 0.35f), fontSize = 11.sp)
                }
            }

            Spacer(Modifier.height(8.dp))

            Text(
                text = "VIEWFINDER",
                color = Color.White.copy(alpha = 0.4f),
                fontSize = 11.sp,
                fontWeight = FontWeight.SemiBold,
                letterSpacing = 1.5.sp,
                modifier = Modifier.padding(horizontal = 24.dp, vertical = 8.dp)
            )

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 24.dp, vertical = 4.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    "Subject light",
                    color = Color.White,
                    fontSize = 14.sp,
                    modifier = Modifier.weight(0.35f)
                )
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.weight(0.65f)
                ) {
                    Text("Off", color = Color.White.copy(alpha = 0.35f), fontSize = 11.sp)
                    Slider(
                        value = uiState.subjectLightStrength,
                        onValueChange = onSubjectLightChange,
                        modifier = Modifier.weight(1f).height(32.dp),
                        colors = SliderDefaults.colors(
                            thumbColor = Color.White,
                            activeTrackColor = Color.White.copy(alpha = 0.5f),
                            inactiveTrackColor = Color.White.copy(alpha = 0.12f)
                        )
                    )
                    Text("Max", color = Color.White.copy(alpha = 0.35f), fontSize = 11.sp)
                }
            }

            Spacer(Modifier.height(8.dp))

            Text(
                text = "SENTRY (AUTO-LOCK)",
                color = Color.White.copy(alpha = 0.4f),
                fontSize = 11.sp,
                fontWeight = FontWeight.SemiBold,
                letterSpacing = 1.5.sp,
                modifier = Modifier.padding(horizontal = 24.dp, vertical = 8.dp)
            )

            SettingRow("Active scan", uiState.sentryEnabled, onToggleSentry)
            if (uiState.sentryEnabled) {
                SentryChoiceRow("Gender", uiState.sentryCriteria.gender.name, onSentryGenderCycle)
                SentryChoiceRow("Age group", sentryAgeLabel, onSentryAgeCycle)
                Text(
                    "Status: ${uiState.sentryPhase}",
                    color = HapticCyan.copy(alpha = 0.8f),
                    fontSize = 12.sp,
                    modifier = Modifier.padding(horizontal = 24.dp, vertical = 6.dp)
                )
            }
        }
    }
}

/** A settings row whose right side shows the current choice and cycles on tap. */
@Composable
private fun SentryChoiceRow(label: String, value: String, onCycle: () -> Unit) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clickable { onCycle() }
            .padding(horizontal = 24.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(label, color = Color.White, fontSize = 14.sp, modifier = Modifier.weight(1f))
        Text(value, color = HapticCyan, fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
    }
}

@Composable
private fun SettingRow(label: String, enabled: Boolean, onToggle: () -> Unit) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onToggle)
            .padding(horizontal = 24.dp, vertical = 10.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(label, color = Color.White, fontSize = 14.sp)
        Switch(
            checked = enabled,
            onCheckedChange = { onToggle() },
            colors = SwitchDefaults.colors(
                checkedThumbColor = HapticGreen,
                checkedTrackColor = HapticGreen.copy(alpha = 0.3f),
                uncheckedThumbColor = Color.White.copy(alpha = 0.5f),
                uncheckedTrackColor = Color.White.copy(alpha = 0.12f),
                uncheckedBorderColor = Color.Transparent
            )
        )
    }
}
