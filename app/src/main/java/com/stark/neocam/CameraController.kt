package com.stark.neocam

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.MeteringRectangle
import android.media.Image
import android.media.ImageReader
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Size
import android.view.Surface
import org.opencv.core.CvType
import org.opencv.core.Mat
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class Burst(
    val frames: List<Mat>,      // NV21 frames (OpenCV path); caller releases
    val nv21: ByteArray?,       // single frame when OpenCV isn't available
    val width: Int,
    val height: Int,
    val rotation: Int,          // degrees clockwise to make the photo upright
    val night: Boolean,
    val gain: Float,
    val meta: ShotMeta,
    val lens: Lens
)

class CameraController(
    private val context: Context,
    private val lensManager: LensManager,
    private val listener: Listener,
    private val cvOk: Boolean
) {
    interface Listener {
        fun onCameraReady(lens: Lens)
        fun onStatus(text: String?)
        fun onBurst(burst: Burst)
        fun onCaptureFailed(msg: String)
        fun onError(msg: String)
        fun onPreviewInfo(text: String)
        fun onRawSaved(uri: Uri?)
    }

    private data class Plan(
        val frames: Int,
        val exposureNs: Long,
        val iso: Int,
        val gain: Float,
        val manual: Boolean,
        val night: Boolean
    )

    private val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private var camThread: HandlerThread? = null
    private var camHandler: Handler? = null
    private var ioThread: HandlerThread? = null
    private var ioHandler: Handler? = null
    private val dngExecutor = Executors.newSingleThreadExecutor()

    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var yuvReader: ImageReader? = null
    private var rawReader: ImageReader? = null
    private var texture: SurfaceTexture? = null
    private var previewSurface: Surface? = null
    private var previewBuilder: CaptureRequest.Builder? = null
    private var chars: CameraCharacteristics? = null
    private var lens: Lens? = null
    private var yuvSize = Size(0, 0)
    private var sessionRaw = false
    private var gen = 0
    private val rawFailedFor = HashSet<String>()

    @Volatile private var lastResult: TotalCaptureResult? = null
    @Volatile var deviceOrientation = 0
    @Volatile var night = false
    @Volatile var rawWanted = false

    private var busy = false
    private var waitingAf = false
    private var tapLocked = false
    private var lastInfo = ""

    private var collector: Collector? = null
    private var burstPlan: Plan? = null
    private var burstRotation = 0
    @Volatile private var firstBurstResult: TotalCaptureResult? = null

    private val rawLock = Any()
    private var rawImage: Image? = null
    private var rawResult: TotalCaptureResult? = null
    private var rawRotation = 0

    // ------------------------------------------------------------------ lifecycle

    fun start() {
        if (camThread != null) return
        val ct = HandlerThread("neo-cam").also { it.start() }
        camThread = ct
        camHandler = Handler(ct.looper)
        val io = HandlerThread("neo-io").also { t -> t.start() }
        ioThread = io
        ioHandler = Handler(io.looper)
    }

    fun stop() {
        val h = camHandler ?: return
        val latch = CountDownLatch(1)
        h.post {
            closeInternal()
            latch.countDown()
        }
        try { latch.await(2, TimeUnit.SECONDS) } catch (e: InterruptedException) { }
        camThread?.quitSafely()
        ioThread?.quitSafely()
        camThread = null; camHandler = null
        ioThread = null; ioHandler = null
    }

    fun open(l: Lens, st: SurfaceTexture) {
        camHandler?.post { openInternal(l, st) }
    }

    fun reopen() {
        camHandler?.post {
            val l = lens ?: return@post
            val st = texture ?: return@post
            closeInternal()
            openInternal(l, st)
        }
    }

    @SuppressLint("MissingPermission")
    private fun openInternal(l: Lens, st: SurfaceTexture) {
        if (busy) return
        if (device != null && session != null && lens?.cameraId == l.cameraId &&
            sessionRaw == rawWanted && texture === st
        ) {
            lens = l
            startPreview()
            return
        }
        closeInternal()
        lens = l
        texture = st
        val c = try { lensManager.chars(l.cameraId) } catch (e: Exception) {
            listener.onError("Can't read camera ${l.cameraId}"); return
        }
        chars = c
        val map = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        if (map == null) { listener.onError("Camera ${l.cameraId} has no stream map"); return }
        yuvSize = chooseYuv(map.getOutputSizes(ImageFormat.YUV_420_888))
        val pv = choosePreview(map.getOutputSizes(SurfaceTexture::class.java))
        st.setDefaultBufferSize(pv.width, pv.height)
        previewSurface = Surface(st)
        val token = ++gen
        try {
            manager.openCamera(l.cameraId, object : CameraDevice.StateCallback() {
                override fun onOpened(cd: CameraDevice) {
                    if (token != gen) { cd.close(); return }
                    device = cd
                    createSession()
                }

                override fun onDisconnected(cd: CameraDevice) {
                    cd.close()
                    if (device === cd) device = null
                }

                override fun onError(cd: CameraDevice, error: Int) {
                    cd.close()
                    if (device === cd) device = null
                    if (token == gen) listener.onError("Camera ${l.cameraId} error $error")
                }
            }, camHandler)
        } catch (e: Exception) {
            listener.onError("Can't open camera ${l.cameraId}: ${e.message}")
        }
    }

    private fun closeInternal() {
        if (busy) listener.onCaptureFailed("Capture interrupted")
        gen++
        camHandler?.removeCallbacks(afTimeout)
        camHandler?.removeCallbacks(burstTimeout)
        camHandler?.removeCallbacks(resetFocus)
        collector?.abandon()
        collector = null
        try { session?.close() } catch (e: Exception) { }
        session = null
        try { device?.close() } catch (e: Exception) { }
        device = null
        yuvReader?.close(); yuvReader = null
        rawReader?.close(); rawReader = null
        previewSurface?.release(); previewSurface = null
        previewBuilder = null
        busy = false
        waitingAf = false
        tapLocked = false
        lastResult = null
        synchronized(rawLock) {
            rawImage = null
            rawResult = null
        }
    }

    private fun createSession() {
        val d = device ?: return
        val c = chars ?: return
        val l = lens ?: return
        val ps = previewSurface ?: return
        val map = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: return

        yuvReader?.close()
        rawReader?.close()
        rawReader = null
        val yr = ImageReader.newInstance(yuvSize.width, yuvSize.height, ImageFormat.YUV_420_888, 6)
        yr.setOnImageAvailableListener({ r -> onYuvAvailable(r) }, ioHandler)
        yuvReader = yr
        val surfaces = mutableListOf(ps, yr.surface)

        sessionRaw = rawWanted
        if (rawWanted && hasCap(c, CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_RAW) &&
            !rawFailedFor.contains(l.cameraId)
        ) {
            val rs = map.getOutputSizes(ImageFormat.RAW_SENSOR)?.maxByOrNull { it.width.toLong() * it.height }
            if (rs != null) {
                val rr = ImageReader.newInstance(rs.width, rs.height, ImageFormat.RAW_SENSOR, 2)
                rr.setOnImageAvailableListener({ r -> onRawAvailable(r) }, ioHandler)
                rawReader = rr
                surfaces.add(rr.surface)
            }
        }

        val token = gen
        try {
            @Suppress("DEPRECATION")
            d.createCaptureSession(surfaces, object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) {
                    if (token != gen) { s.close(); return }
                    session = s
                    startPreview()
                }

                override fun onConfigureFailed(s: CameraCaptureSession) {
                    if (token != gen) return
                    if (rawReader != null) {
                        rawFailedFor.add(l.cameraId)
                        listener.onError("RAW isn't available on this lens; shooting JPEG only")
                        createSession()
                    } else {
                        listener.onError("Camera session failed")
                    }
                }
            }, camHandler)
        } catch (e: Exception) {
            listener.onError("Session error: ${e.message}")
        }
    }

    private fun startPreview() {
        val d = device ?: return
        val s = session ?: return
        val l = lens ?: return
        val c = chars ?: return
        val ps = previewSurface ?: return
        try {
            val b = d.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
            b.addTarget(ps)
            applyCommon(b, c, l)
            val af = afModeFor(c, l)
            b.set(CaptureRequest.CONTROL_AF_MODE, af)
            if (af == CameraMetadata.CONTROL_AF_MODE_OFF && l.macro) {
                val minF = c.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
                if (minF > 0f) b.set(CaptureRequest.LENS_FOCUS_DISTANCE, minF)
            }
            previewBuilder = b
            tapLocked = false
            s.setRepeatingRequest(b.build(), previewCb, camHandler)
            if (af == CameraMetadata.CONTROL_AF_MODE_MACRO) {
                // Macro is a one-shot AF mode: kick a focus scan so the preview is sharp.
                b.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_START)
                s.capture(b.build(), previewCb, camHandler)
                b.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_IDLE)
            }
            listener.onCameraReady(l)
        } catch (e: Exception) {
            listener.onError("Preview failed: ${e.message}")
        }
    }

    private fun applyCommon(b: CaptureRequest.Builder, c: CameraCharacteristics, l: Lens) {
        b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
        b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
        b.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO)
        setZoom(b, c, l.zoom)
        val ois = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)
        if (ois != null && ois.contains(CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON)) {
            b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON)
        }
    }

    private fun usesZoomRatio(c: CameraCharacteristics): Boolean =
        Build.VERSION.SDK_INT >= 30 && c.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE) != null

    private fun setZoom(b: CaptureRequest.Builder, c: CameraCharacteristics, z: Float) {
        if (Build.VERSION.SDK_INT >= 30) {
            val r = c.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)
            if (r != null) {
                b.set(CaptureRequest.CONTROL_ZOOM_RATIO, z.coerceIn(r.lower, r.upper))
                return
            }
        }
        if (z > 1.001f) b.set(CaptureRequest.SCALER_CROP_REGION, cropFor(c, z))
    }

    private fun cropFor(c: CameraCharacteristics, z: Float): Rect {
        val a = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) ?: Rect(0, 0, 4000, 3000)
        val maxZ = c.get(CameraCharacteristics.SCALER_AVAILABLE_MAX_DIGITAL_ZOOM) ?: 1f
        val zz = z.coerceIn(1f, max(1f, maxZ))
        val w = (a.width() / zz).toInt()
        val h = (a.height() / zz).toInt()
        val l = (a.width() - w) / 2
        val t = (a.height() - h) / 2
        return Rect(l, t, l + w, t + h)
    }

    private fun afModeFor(c: CameraCharacteristics, l: Lens): Int {
        val modes = c.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)?.toSet() ?: emptySet()
        return when {
            l.macro && modes.contains(CameraMetadata.CONTROL_AF_MODE_MACRO) -> CameraMetadata.CONTROL_AF_MODE_MACRO
            modes.contains(CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE) -> CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE
            modes.contains(CameraMetadata.CONTROL_AF_MODE_AUTO) -> CameraMetadata.CONTROL_AF_MODE_AUTO
            else -> CameraMetadata.CONTROL_AF_MODE_OFF
        }
    }

    private val previewCb = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(s: CameraCaptureSession, req: CaptureRequest, result: TotalCaptureResult) {
            lastResult = result
            if (waitingAf) {
                val st = result.get(CaptureResult.CONTROL_AF_STATE)
                if (st == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED ||
                    st == CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED
                ) {
                    waitingAf = false
                    camHandler?.removeCallbacks(afTimeout)
                    fireBurst()
                }
            }
            val phys = result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)
            val f = result.get(CaptureResult.LENS_FOCAL_LENGTH)
            val sb = StringBuilder()
            if (phys != null) sb.append("physical cam ").append(phys).append(" · ")
            if (f != null) sb.append(LensManager.fmt(f)).append("mm")
            val info = sb.toString()
            if (info != lastInfo) {
                lastInfo = info
                listener.onPreviewInfo(info)
            }
        }
    }

    // ------------------------------------------------------------------ tap to focus

    fun focusAt(nx0: Float, ny0: Float) {
        camHandler?.post {
            if (busy) return@post
            val c = chars ?: return@post
            val b = previewBuilder ?: return@post
            val s = session ?: return@post
            val l = lens ?: return@post
            val active = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) ?: return@post
            val so = c.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
            val front = c.get(CameraCharacteristics.LENS_FACING) == CameraMetadata.LENS_FACING_FRONT
            val nx = if (front) 1f - nx0 else nx0
            val ny = ny0
            val (sx, sy) = when (so) {
                90 -> Pair(ny, 1f - nx)
                180 -> Pair(1f - nx, 1f - ny)
                270 -> Pair(1f - ny, nx)
                else -> Pair(nx, ny)
            }
            val region = if (usesZoomRatio(c) || l.zoom <= 1.001f) {
                Rect(0, 0, active.width(), active.height())
            } else {
                cropFor(c, l.zoom)
            }
            val cx = region.left + sx * region.width()
            val cy = region.top + sy * region.height()
            val half = 0.08f * min(region.width(), region.height())
            val rect = Rect(
                (cx - half).toInt().coerceIn(region.left, region.right - 2),
                (cy - half).toInt().coerceIn(region.top, region.bottom - 2),
                (cx + half).toInt().coerceIn(region.left + 1, region.right - 1),
                (cy + half).toInt().coerceIn(region.top + 1, region.bottom - 1)
            )
            val mr = MeteringRectangle(rect, MeteringRectangle.METERING_WEIGHT_MAX - 1)
            val afModes = c.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)?.toSet() ?: emptySet()
            val maxAf = c.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0
            val maxAe = c.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE) ?: 0
            try {
                if (maxAe > 0) b.set(CaptureRequest.CONTROL_AE_REGIONS, arrayOf(mr))
                val canAf = maxAf > 0 && (afModes.contains(CameraMetadata.CONTROL_AF_MODE_AUTO) ||
                    afModes.contains(CameraMetadata.CONTROL_AF_MODE_MACRO))
                if (canAf) {
                    b.set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(mr))
                    val mode = if (l.macro && afModes.contains(CameraMetadata.CONTROL_AF_MODE_MACRO)) {
                        CameraMetadata.CONTROL_AF_MODE_MACRO
                    } else {
                        CameraMetadata.CONTROL_AF_MODE_AUTO
                    }
                    b.set(CaptureRequest.CONTROL_AF_MODE, mode)
                    b.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_CANCEL)
                    s.capture(b.build(), null, camHandler)
                    b.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_START)
                    s.capture(b.build(), previewCb, camHandler)
                    b.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_IDLE)
                    tapLocked = true
                }
                s.setRepeatingRequest(b.build(), previewCb, camHandler)
            } catch (e: Exception) {
                Log.w(TAG, "focusAt failed", e)
            }
            camHandler?.removeCallbacks(resetFocus)
            camHandler?.postDelayed(resetFocus, 10_000)
        }
    }

    private val resetFocus = Runnable {
        if (!busy && session != null) startPreview()
    }

    // ------------------------------------------------------------------ capture

    fun takePicture() {
        val h = camHandler
        if (h == null) { listener.onCaptureFailed("Camera not ready"); return }
        h.post {
            if (busy) return@post
            val b = previewBuilder
            val s = session
            if (b == null || s == null || device == null) {
                listener.onCaptureFailed("Camera not ready")
                return@post
            }
            busy = true
            camHandler?.removeCallbacks(resetFocus)
            val af = b.get(CaptureRequest.CONTROL_AF_MODE) ?: CameraMetadata.CONTROL_AF_MODE_OFF
            if (af == CameraMetadata.CONTROL_AF_MODE_OFF || tapLocked) {
                fireBurst()
                return@post
            }
            try {
                listener.onStatus("Focusing")
                b.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_START)
                s.capture(b.build(), previewCb, camHandler)
                b.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_IDLE)
                waitingAf = true
                camHandler?.postDelayed(afTimeout, 900)
            } catch (e: Exception) {
                fireBurst()
            }
        }
    }

    private val afTimeout = Runnable {
        if (waitingAf) {
            waitingAf = false
            fireBurst()
        }
    }

    private fun fireBurst() {
        val d = device
        val s = session
        val c = chars
        val l = lens
        val yr = yuvReader
        val ps = previewSurface
        val pb = previewBuilder
        if (d == null || s == null || c == null || l == null || yr == null || ps == null || pb == null) {
            busy = false
            listener.onStatus(null)
            listener.onCaptureFailed("Camera not ready")
            return
        }
        val plan = planExposure(c, lastResult, night)
        burstPlan = plan
        val so = c.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
        val front = c.get(CameraCharacteristics.LENS_FACING) == CameraMetadata.LENS_FACING_FRONT
        burstRotation = if (front) (so - deviceOrientation + 360) % 360 else (so + deviceOrientation) % 360
        firstBurstResult = null
        val col = Collector(plan.frames, cvOk)
        collector = col
        val rr = rawReader
        synchronized(rawLock) {
            rawImage?.close()
            rawImage = null
            rawResult = null
            rawRotation = burstRotation
        }

        val map = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        val minFd = try { map?.getOutputMinFrameDuration(ImageFormat.YUV_420_888, yuvSize) ?: 0L } catch (e: Exception) { 0L }
        val nrModes = c.get(CameraCharacteristics.NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES)?.toSet() ?: emptySet()
        val edgeModes = c.get(CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES)?.toSet() ?: emptySet()
        val awbLock = c.get(CameraCharacteristics.CONTROL_AWB_LOCK_AVAILABLE) == true

        val requests = ArrayList<CaptureRequest>()
        try {
            for (i in 0 until plan.frames) {
                val b = d.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE)
                b.addTarget(yr.surface)
                b.addTarget(ps)
                if (i == 0 && rr != null) b.addTarget(rr.surface)
                applyCommon(b, c, l)
                pb.get(CaptureRequest.CONTROL_AF_MODE)?.let { b.set(CaptureRequest.CONTROL_AF_MODE, it) }
                pb.get(CaptureRequest.CONTROL_AF_REGIONS)?.let { b.set(CaptureRequest.CONTROL_AF_REGIONS, it) }
                pb.get(CaptureRequest.CONTROL_AE_REGIONS)?.let { b.set(CaptureRequest.CONTROL_AE_REGIONS, it) }
                pb.get(CaptureRequest.LENS_FOCUS_DISTANCE)?.let { b.set(CaptureRequest.LENS_FOCUS_DISTANCE, it) }
                if (plan.manual) {
                    b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                    b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, plan.exposureNs)
                    b.set(CaptureRequest.SENSOR_SENSITIVITY, plan.iso)
                    b.set(CaptureRequest.SENSOR_FRAME_DURATION, max(plan.exposureNs, minFd))
                } else {
                    b.set(CaptureRequest.CONTROL_AE_LOCK, true)
                }
                if (awbLock) b.set(CaptureRequest.CONTROL_AWB_LOCK, true)
                if (plan.frames > 1) {
                    if (nrModes.contains(CameraMetadata.NOISE_REDUCTION_MODE_MINIMAL)) {
                        b.set(CaptureRequest.NOISE_REDUCTION_MODE, CameraMetadata.NOISE_REDUCTION_MODE_MINIMAL)
                    } else if (nrModes.contains(CameraMetadata.NOISE_REDUCTION_MODE_FAST)) {
                        b.set(CaptureRequest.NOISE_REDUCTION_MODE, CameraMetadata.NOISE_REDUCTION_MODE_FAST)
                    }
                    if (edgeModes.contains(CameraMetadata.EDGE_MODE_OFF)) {
                        b.set(CaptureRequest.EDGE_MODE, CameraMetadata.EDGE_MODE_OFF)
                    }
                } else {
                    if (nrModes.contains(CameraMetadata.NOISE_REDUCTION_MODE_HIGH_QUALITY)) {
                        b.set(CaptureRequest.NOISE_REDUCTION_MODE, CameraMetadata.NOISE_REDUCTION_MODE_HIGH_QUALITY)
                    }
                    if (edgeModes.contains(CameraMetadata.EDGE_MODE_HIGH_QUALITY)) {
                        b.set(CaptureRequest.EDGE_MODE, CameraMetadata.EDGE_MODE_HIGH_QUALITY)
                    }
                }
                b.setTag(i)
                requests.add(b.build())
            }
            listener.onStatus(if (plan.frames > 1) "Hold still" else null)
            s.captureBurst(requests, burstCb, camHandler)
        } catch (e: Exception) {
            collector = null
            col.abandon()
            busy = false
            listener.onStatus(null)
            listener.onCaptureFailed("Capture failed: ${e.message}")
            return
        }
        val timeoutMs = plan.frames * (plan.exposureNs / 1_000_000L + 150L) + 3000L
        camHandler?.postDelayed(burstTimeout, timeoutMs)
    }

    private val burstCb = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(s: CameraCaptureSession, req: CaptureRequest, result: TotalCaptureResult) {
            val i = req.tag as? Int ?: return
            if (i == 0) {
                firstBurstResult = result
                if (rawReader != null) {
                    synchronized(rawLock) { rawResult = result }
                    dngExecutor.execute { tryWriteDng() }
                }
            }
        }

        override fun onCaptureFailed(s: CameraCaptureSession, req: CaptureRequest, failure: CaptureFailure) {
            if (!failure.wasImageCaptured()) {
                collector?.markFailed()
                checkDone()
            }
        }

        override fun onCaptureBufferLost(s: CameraCaptureSession, req: CaptureRequest, target: Surface, frameNumber: Long) {
            if (target == yuvReader?.surface) {
                collector?.markFailed()
                checkDone()
            }
        }
    }

    private val burstTimeout = Runnable {
        val col = collector
        if (col != null) {
            col.forceComplete()
            finishBurst(col)
        }
    }

    private fun onYuvAvailable(r: ImageReader) {
        val img = try { r.acquireNextImage() } catch (e: Exception) { null } ?: return
        try {
            collector?.add(img)
        } catch (t: Throwable) {
            Log.e(TAG, "frame copy failed", t)
            collector?.markFailed()
        } finally {
            img.close()
        }
        checkDone()
    }

    private fun checkDone() {
        val col = collector ?: return
        if (col.complete()) camHandler?.post { finishBurst(col) }
    }

    private fun finishBurst(col: Collector) {
        if (collector !== col) return
        collector = null
        camHandler?.removeCallbacks(burstTimeout)
        unlockFocus()
        listener.onStatus(null)
        val plan = burstPlan
        val l = lens
        val frames = col.takeFrames()
        val nv = col.fallback
        busy = false
        if (plan == null || l == null || (frames.isEmpty() && nv == null)) {
            frames.forEach { it.release() }
            listener.onCaptureFailed("No frames came back from the camera")
            return
        }
        val res = firstBurstResult ?: lastResult
        val meta = ShotMeta(
            iso = res?.get(CaptureResult.SENSOR_SENSITIVITY) ?: plan.iso,
            exposureNs = res?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: plan.exposureNs,
            focalMm = res?.get(CaptureResult.LENS_FOCAL_LENGTH) ?: 0f,
            aperture = res?.get(CaptureResult.LENS_APERTURE) ?: 0f,
            frames = max(frames.size, 1),
            lensLabel = l.label
        )
        listener.onBurst(Burst(frames, nv, col.width, col.height, burstRotation, plan.night, plan.gain, meta, l))
    }

    private fun unlockFocus() {
        val b = previewBuilder ?: return
        val s = session ?: return
        try {
            if (!tapLocked && b.get(CaptureRequest.CONTROL_AF_MODE) == CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE) {
                b.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_CANCEL)
                s.capture(b.build(), previewCb, camHandler)
                b.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_IDLE)
            }
            s.setRepeatingRequest(b.build(), previewCb, camHandler)
        } catch (e: Exception) {
            Log.w(TAG, "unlockFocus", e)
        }
        if (tapLocked) {
            camHandler?.removeCallbacks(resetFocus)
            camHandler?.postDelayed(resetFocus, 10_000)
        }
    }

    // ------------------------------------------------------------------ RAW

    private fun onRawAvailable(r: ImageReader) {
        val img = try { r.acquireNextImage() } catch (e: Exception) { null } ?: return
        synchronized(rawLock) {
            rawImage?.close()
            rawImage = img
        }
        dngExecutor.execute { tryWriteDng() }
    }

    private fun tryWriteDng() {
        var img: Image? = null
        var res: TotalCaptureResult? = null
        var rot = 0
        synchronized(rawLock) {
            if (rawImage != null && rawResult != null) {
                img = rawImage
                res = rawResult
                rot = rawRotation
                rawImage = null
                rawResult = null
            }
        }
        val i = img ?: return
        val r = res ?: return
        val c = chars
        try {
            if (c != null) listener.onRawSaved(Saver.saveDng(context, c, r, i, Saver.exifFromDegrees(rot)))
        } catch (e: Exception) {
            listener.onError("DNG save failed: ${e.message}")
        } finally {
            try { i.close() } catch (e: Exception) { }
        }
    }

    // ------------------------------------------------------------------ exposure plan

    private fun planExposure(c: CameraCharacteristics, r: TotalCaptureResult?, nightMode: Boolean): Plan {
        val mExp = r?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 20_000_000L
        val mIso = r?.get(CaptureResult.SENSOR_SENSITIVITY) ?: 200
        if (!cvOk) return Plan(1, mExp, mIso, 1f, false, nightMode)

        val expR = c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
        val isoR = c.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
        val manual = hasCap(c, CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR) &&
            expR != null && isoR != null && r != null
        if (!manual || expR == null || isoR == null) {
            return Plan(if (nightMode) 10 else 6, mExp, mIso, if (nightMode) 1.5f else 1.15f, false, nightMode)
        }
        val isoMin = isoR.lower.toDouble()
        val isoMax = isoR.upper.toDouble()
        val expMin = expR.lower.toDouble()
        val expMax = expR.upper.toDouble()
        val product = mExp.toDouble() * mIso
        var exp: Double
        var iso: Double
        val frames: Int
        val extra: Double
        if (!nightMode) {
            // Underexpose ~0.7 EV to protect highlights, recover shadows by merging + tone mapping.
            val target = product * 0.6
            exp = mExp.toDouble()
            iso = target / exp
            if (iso < isoMin) { iso = isoMin; exp = target / iso }
            frames = 8
            extra = 1.0
        } else {
            val ois = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)
                ?.contains(CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON) == true
            val maxExp = if (ois) 125_000_000.0 else 66_000_000.0
            exp = min(maxExp, max(mExp * 4.0, mExp.toDouble()))
            iso = product / exp
            if (iso < isoMin) { iso = isoMin; exp = product / iso }
            frames = (2_000_000_000.0 / exp).toInt().coerceIn(6, 12)
            extra = 1.5
        }
        exp = exp.coerceIn(expMin, expMax)
        iso = iso.coerceIn(isoMin, isoMax)
        val gain = (product / (exp * iso) * extra).toFloat().coerceIn(1f, 4f)
        return Plan(frames, exp.toLong(), iso.roundToInt(), gain, true, nightMode)
    }

    // ------------------------------------------------------------------ helpers

    private fun hasCap(c: CameraCharacteristics, cap: Int): Boolean =
        c.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)?.contains(cap) == true

    private fun chooseYuv(sizes: Array<Size>?): Size {
        val all = sizes?.toList() ?: emptyList()
        val capped = all.filter { it.width.toLong() * it.height <= 13_500_000L }
        val four3 = capped.filter { abs(it.width.toFloat() / it.height - 4f / 3f) < 0.02f }
        val pick = four3.ifEmpty { capped }.ifEmpty { all }
        return pick.maxByOrNull { it.width.toLong() * it.height } ?: Size(1920, 1440)
    }

    private fun choosePreview(sizes: Array<Size>?): Size {
        val all = sizes?.toList() ?: emptyList()
        val four3 = all.filter {
            abs(it.width.toFloat() / it.height - 4f / 3f) < 0.02f && it.width <= 1920 && it.height <= 1440
        }
        return four3.maxByOrNull { it.width.toLong() * it.height }
            ?: all.minByOrNull { abs(it.width - 1440) }
            ?: Size(1440, 1080)
    }

    /** Copies burst frames out of the ImageReader as soon as they arrive. */
    private class Collector(val expected: Int, val useCv: Boolean) {
        private val mats = ArrayList<Mat>()
        var fallback: ByteArray? = null
        var width = 0
        var height = 0
        private var received = 0
        private var failed = 0
        private var done = false
        private var scratch: ByteArray? = null

        @Synchronized
        fun add(img: Image) {
            if (done) return
            val w = img.width
            val h = img.height
            if (width == 0) { width = w; height = h }
            if (w != width || h != height) { failed++; return }
            val size = w * h * 3 / 2
            var buf = scratch
            if (buf == null || buf.size != size) { buf = ByteArray(size); scratch = buf }
            ImageUtil.toNv21(img, buf)
            if (useCv) {
                val m = Mat(h * 3 / 2, w, CvType.CV_8UC1)
                m.put(0, 0, buf)
                mats.add(m)
            } else if (fallback == null) {
                fallback = buf.copyOf()
            }
            received++
        }

        @Synchronized fun markFailed() { failed++ }

        @Synchronized
        fun complete(): Boolean {
            if (done) return false
            if (received + failed >= expected) { done = true; return true }
            return false
        }

        @Synchronized fun forceComplete() { done = true }

        @Synchronized
        fun takeFrames(): List<Mat> {
            val l = ArrayList(mats)
            mats.clear()
            scratch = null
            return l
        }

        @Synchronized
        fun abandon() {
            done = true
            mats.forEach { it.release() }
            mats.clear()
            scratch = null
        }
    }

    companion object {
        private const val TAG = "NeoCamera"
    }
}
