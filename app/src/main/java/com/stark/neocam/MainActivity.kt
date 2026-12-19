package com.stark.neocam

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.SurfaceTexture
import android.graphics.YuvImage
import android.media.ExifInterface
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.view.Gravity
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.OrientationEventListener
import android.view.TextureView
import android.view.View
import android.view.ViewGroup
import android.view.WindowInsets
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfInt
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import java.io.ByteArrayOutputStream
import java.util.Locale
import java.util.concurrent.Executors
import org.opencv.core.Size as CvSize

class MainActivity : Activity(), CameraController.Listener {

    private lateinit var root: LinearLayout
    private lateinit var previewBox: FrameLayout
    private lateinit var preview: TextureView
    private lateinit var focusRing: View
    private lateinit var status: TextView
    private lateinit var lensNote: TextView
    private lateinit var lensRow: LinearLayout
    private lateinit var modePhoto: TextView
    private lateinit var modeNight: TextView
    private lateinit var modeHint: TextView
    private lateinit var thumb: ImageView
    private lateinit var spinner: ProgressBar
    private lateinit var shutter: View
    private lateinit var shutterInner: View
    private lateinit var btnRaw: TextView
    private lateinit var btnInfo: TextView

    private lateinit var lensManager: LensManager
    private lateinit var controller: CameraController
    private lateinit var orientationListener: OrientationEventListener
    private val processor = Executors.newSingleThreadExecutor()

    private var cvOk = false
    private var scanned = false
    private var askedPermission = false
    private var current: Lens? = null
    private var lastUri: Uri? = null
    @Volatile private var processing = false
    private var night = false
    private var raw = false
    private val chips = ArrayList<Pair<Lens, TextView>>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        root = findViewById(R.id.root)
        previewBox = findViewById(R.id.previewBox)
        preview = findViewById(R.id.preview)
        focusRing = findViewById(R.id.focusRing)
        status = findViewById(R.id.status)
        lensNote = findViewById(R.id.lensNote)
        lensRow = findViewById(R.id.lensRow)
        modePhoto = findViewById(R.id.modePhoto)
        modeNight = findViewById(R.id.modeNight)
        modeHint = findViewById(R.id.modeHint)
        thumb = findViewById(R.id.thumb)
        spinner = findViewById(R.id.spinner)
        shutter = findViewById(R.id.shutter)
        shutterInner = findViewById(R.id.shutterInner)
        btnRaw = findViewById(R.id.btnRaw)
        btnInfo = findViewById(R.id.btnInfo)

        cvOk = try { OpenCVLoader.initLocal() } catch (t: Throwable) { false }

        setupEdgeToEdge()
        previewBox.post { sizePreview() }

        lensManager = LensManager(this)
        controller = CameraController(this, lensManager, this, cvOk)

        preview.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
            override fun onSurfaceTextureAvailable(st: SurfaceTexture, w: Int, h: Int) { openCurrent() }
            override fun onSurfaceTextureSizeChanged(st: SurfaceTexture, w: Int, h: Int) {}
            override fun onSurfaceTextureDestroyed(st: SurfaceTexture): Boolean = true
            override fun onSurfaceTextureUpdated(st: SurfaceTexture) {}
        }
        preview.setOnTouchListener { v, e ->
            if (e.action == MotionEvent.ACTION_UP) {
                onTap(e.x, e.y)
                v.performClick()
            }
            true
        }
        shutter.setOnClickListener { onShutter() }
        thumb.setOnClickListener { openLast() }
        modePhoto.setOnClickListener { setNight(false) }
        modeNight.setOnClickListener { setNight(true) }
        btnRaw.setOnClickListener { toggleRaw() }
        btnInfo.setOnClickListener { showInfo() }

        orientationListener = object : OrientationEventListener(this) {
            override fun onOrientationChanged(o: Int) {
                if (o == ORIENTATION_UNKNOWN) return
                controller.deviceOrientation = ((o + 45) / 90 * 90) % 360
            }
        }

        setNight(false)
        styleChip(btnInfo, false)
        styleChip(btnRaw, false)
        if (!cvOk) toast("OpenCV didn't load: single-frame mode")
    }

    override fun onResume() {
        super.onResume()
        controller.start()
        orientationListener.enable()
        if (hasCam()) {
            ensureScanned()
            openCurrent()
        } else if (!askedPermission) {
            askedPermission = true
            requestPermissions(arrayOf(Manifest.permission.CAMERA), REQ_CAM)
        }
    }

    override fun onPause() {
        orientationListener.disable()
        controller.stop()
        super.onPause()
    }

    override fun onRequestPermissionsResult(code: Int, perms: Array<out String>, results: IntArray) {
        super.onRequestPermissionsResult(code, perms, results)
        if (code != REQ_CAM) return
        if (results.isNotEmpty() && results[0] == PackageManager.PERMISSION_GRANTED) {
            ensureScanned()
            openCurrent()
        } else {
            showStatus("NeoCam needs camera permission")
        }
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if (keyCode == KeyEvent.KEYCODE_VOLUME_DOWN || keyCode == KeyEvent.KEYCODE_VOLUME_UP) {
            if (event?.repeatCount == 0) onShutter()
            return true
        }
        return super.onKeyDown(keyCode, event)
    }

    // ------------------------------------------------------------------ setup

    private fun hasCam() = checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    private fun ensureScanned() {
        if (scanned) return
        lensManager.scan()
        scanned = true
        buildChips()
        current = lensManager.lenses.firstOrNull { it.kind == LensKind.MAIN } ?: lensManager.lenses.firstOrNull()
        refreshChips()
        if (lensManager.lenses.isEmpty()) showStatus("No cameras found")
    }

    private fun openCurrent() {
        if (!hasCam() || !scanned) return
        val l = current ?: return
        if (!preview.isAvailable) return
        val st = preview.surfaceTexture ?: return
        lensNote.text = l.note
        controller.open(l, st)
    }

    private fun sizePreview() {
        val w = previewBox.width
        if (w <= 0) return
        val lp = previewBox.layoutParams
        lp.height = w * 4 / 3
        previewBox.layoutParams = lp
    }

    private fun setupEdgeToEdge() {
        if (Build.VERSION.SDK_INT >= 30) {
            window.setDecorFitsSystemWindows(false)
        } else {
            @Suppress("DEPRECATION")
            window.decorView.systemUiVisibility = View.SYSTEM_UI_FLAG_LAYOUT_STABLE or
                View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN or View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
        }
        root.setOnApplyWindowInsetsListener { v, insets ->
            val top = if (Build.VERSION.SDK_INT >= 30) insets.getInsets(WindowInsets.Type.systemBars()).top else legacyTop(insets)
            val bottom = if (Build.VERSION.SDK_INT >= 30) insets.getInsets(WindowInsets.Type.systemBars()).bottom else legacyBottom(insets)
            v.setPadding(0, top, 0, bottom)
            insets
        }
    }

    @Suppress("DEPRECATION")
    private fun legacyTop(i: WindowInsets) = i.systemWindowInsetTop

    @Suppress("DEPRECATION")
    private fun legacyBottom(i: WindowInsets) = i.systemWindowInsetBottom

    private fun buildChips() {
        lensRow.removeAllViews()
        chips.clear()
        for (l in lensManager.lenses) {
            val tv = TextView(this)
            tv.text = l.label
            tv.textSize = 14f
            tv.gravity = Gravity.CENTER
            tv.minWidth = dp(48)
            tv.setPadding(dp(14), 0, dp(14), 0)
            val lp = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(40))
            lp.marginStart = dp(3)
            lp.marginEnd = dp(3)
            tv.layoutParams = lp
            tv.setOnClickListener { selectLens(l) }
            lensRow.addView(tv)
            chips.add(Pair(l, tv))
        }
    }

    private fun refreshChips() {
        for ((l, tv) in chips) styleChip(tv, l == current)
    }

    private fun styleChip(tv: TextView, on: Boolean) {
        tv.background = getDrawable(if (on) R.drawable.chip_on else R.drawable.chip_bg)
        tv.setTextColor(if (on) Color.BLACK else Color.WHITE)
    }

    private fun selectLens(l: Lens) {
        if (l == current) return
        current = l
        refreshChips()
        openCurrent()
    }

    private fun setNight(n: Boolean) {
        night = n
        controller.night = n
        styleChip(modePhoto, !n)
        styleChip(modeNight, n)
        modeHint.text = defaultHint()
    }

    private fun defaultHint(): String = when {
        !cvOk -> "Single\nframe"
        night -> "Night\nmerge"
        else -> "HDR\nmerge"
    }

    private fun toggleRaw() {
        raw = !raw
        controller.rawWanted = raw
        btnRaw.text = if (raw) "RAW on" else "RAW off"
        styleChip(btnRaw, raw)
        controller.reopen()
        if (raw) toast("Also saves a .dng RAW file (when the lens allows it)")
    }

    private fun showInfo() {
        if (!scanned && hasCam()) ensureScanned()
        val text = lensManager.diagnostics() + "\nOpenCV: " + (if (cvOk) "loaded" else "NOT loaded")
        AlertDialog.Builder(this)
            .setTitle("Lens info")
            .setMessage(text)
            .setPositiveButton("OK", null)
            .setNeutralButton("Copy") { _, _ ->
                val cm = getSystemService(ClipboardManager::class.java)
                cm?.setPrimaryClip(ClipData.newPlainText("NeoCam lens info", text))
                toast("Copied")
            }
            .show()
    }

    // ------------------------------------------------------------------ interaction

    private fun onTap(x: Float, y: Float) {
        val w = preview.width.toFloat()
        val h = preview.height.toFloat()
        if (w <= 0f || h <= 0f) return
        controller.focusAt(x / w, y / h)
        val size = focusRing.layoutParams.width
        focusRing.animate().cancel()
        focusRing.x = x - size / 2f
        focusRing.y = y - size / 2f
        focusRing.alpha = 1f
        focusRing.scaleX = 1.3f
        focusRing.scaleY = 1.3f
        focusRing.visibility = View.VISIBLE
        focusRing.animate().scaleX(1f).scaleY(1f).setDuration(180).withEndAction {
            focusRing.animate().alpha(0f).setStartDelay(1200).setDuration(300).withEndAction {
                focusRing.visibility = View.GONE
            }
        }
    }

    private fun onShutter() {
        if (processing) {
            toast("Still processing the last photo")
            return
        }
        if (current == null || !hasCam()) return
        processing = true
        shutter.isEnabled = false
        shutterInner.animate().scaleX(0.82f).scaleY(0.82f).setDuration(80).withEndAction {
            shutterInner.animate().scaleX(1f).scaleY(1f).setDuration(140)
        }
        controller.takePicture()
    }

    private fun openLast() {
        val uri = lastUri ?: return
        try {
            startActivity(
                Intent(Intent.ACTION_VIEW)
                    .setDataAndType(uri, "image/*")
                    .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            )
        } catch (e: Exception) {
            toast("No gallery app found")
        }
    }

    private fun flashPreview() {
        preview.animate().cancel()
        preview.alpha = 0.25f
        preview.animate().alpha(1f).setDuration(220)
    }

    // ------------------------------------------------------------------ controller callbacks

    override fun onCameraReady(lens: Lens) = runOnUiThread {
        lensNote.text = lens.note
        status.visibility = View.GONE
    }

    override fun onStatus(text: String?) = runOnUiThread { showStatus(text) }

    override fun onPreviewInfo(text: String) = runOnUiThread {
        val base = current?.note ?: ""
        lensNote.text = if (text.isEmpty()) base else "$base  ·  $text"
    }

    override fun onCaptureFailed(msg: String) = runOnUiThread {
        processing = false
        shutter.isEnabled = true
        spinner.visibility = View.GONE
        showStatus(null)
        toast(msg)
    }

    override fun onError(msg: String) = runOnUiThread { toast(msg) }

    override fun onRawSaved(uri: Uri?) = runOnUiThread {
        if (uri != null) toast("RAW (.dng) saved")
    }

    override fun onBurst(burst: Burst) {
        runOnUiThread {
            spinner.visibility = View.VISIBLE
            flashPreview()
        }
        processor.execute { handleBurst(burst) }
    }

    // ------------------------------------------------------------------ processing

    private fun handleBurst(b: Burst) {
        val t0 = SystemClock.elapsedRealtime()
        var uri: Uri? = null
        var thumbBmp: Bitmap? = null
        var err: String? = null
        try {
            if (b.frames.isNotEmpty()) {
                val p = Pipeline.Params(
                    iso = b.meta.iso,
                    gain = b.gain,
                    sharpen = sharpenFor(b.lens),
                    localContrast = if (b.night) 0.45 else 0.35,
                    saturation = 1.04
                )
                val progress: (String) -> Unit = { s -> runOnUiThread { modeHint.text = s } }
                var bgr: Mat = try {
                    Pipeline.run(b.frames, b.width, b.height, p, progress)
                } catch (t: Throwable) {
                    Log.e(TAG, "merge failed, using single frame", t)
                    Pipeline.run(b.frames.subList(0, 1), b.width, b.height, p, progress)
                }
                b.frames.forEach { it.release() }
                val rotCode = when (b.rotation) {
                    90 -> Core.ROTATE_90_CLOCKWISE
                    180 -> Core.ROTATE_180
                    270 -> Core.ROTATE_90_COUNTERCLOCKWISE
                    else -> -1
                }
                if (rotCode >= 0) {
                    val r = Mat()
                    Core.rotate(bgr, r, rotCode)
                    bgr.release()
                    bgr = r
                }
                val buf = MatOfByte()
                Imgcodecs.imencode(".jpg", bgr, buf, MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, 95))
                val bytes = buf.toArray()
                buf.release()
                thumbBmp = makeThumb(bgr)
                bgr.release()
                uri = Saver.saveJpeg(this, bytes, b.meta, ExifInterface.ORIENTATION_NORMAL)
            } else if (b.nv21 != null) {
                val out = ByteArrayOutputStream()
                YuvImage(b.nv21, ImageFormat.NV21, b.width, b.height, null)
                    .compressToJpeg(Rect(0, 0, b.width, b.height), 95, out)
                val bytes = out.toByteArray()
                uri = Saver.saveJpeg(this, bytes, b.meta, Saver.exifFromDegrees(b.rotation))
                thumbBmp = decodeThumb(bytes, b.rotation)
            }
        } catch (t: Throwable) {
            Log.e(TAG, "processing failed", t)
            err = t.message ?: t.javaClass.simpleName
            b.frames.forEach { m -> try { m.release() } catch (e: Exception) { } }
        }
        val secs = (SystemClock.elapsedRealtime() - t0) / 1000.0
        val savedUri = uri
        val bmp = thumbBmp
        val msg = err
        runOnUiThread {
            spinner.visibility = View.GONE
            modeHint.text = defaultHint()
            processing = false
            shutter.isEnabled = true
            if (savedUri != null) {
                lastUri = savedUri
                if (bmp != null) thumb.setImageBitmap(bmp)
                toast(String.format(Locale.US, "Saved · %d frames · %.1fs", b.meta.frames, secs))
            } else {
                toast("Save failed: ${msg ?: "unknown error"}")
            }
        }
    }

    private fun sharpenFor(l: Lens): Double = when (l.kind) {
        LensKind.ULTRAWIDE, LensKind.MACRO -> 0.75
        LensKind.FRONT -> 0.35
        else -> 0.6
    }

    private fun makeThumb(bgr: Mat): Bitmap {
        val tw = 256
        val th = (bgr.rows().toDouble() * tw / bgr.cols()).toInt().coerceAtLeast(1)
        val small = Mat()
        Imgproc.resize(bgr, small, CvSize(tw.toDouble(), th.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        val rgba = Mat()
        Imgproc.cvtColor(small, rgba, Imgproc.COLOR_BGR2RGBA)
        val bmp = Bitmap.createBitmap(tw, th, Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(rgba, bmp)
        small.release()
        rgba.release()
        return bmp
    }

    private fun decodeThumb(bytes: ByteArray, rot: Int): Bitmap? {
        val opts = BitmapFactory.Options().apply { inSampleSize = 16 }
        val src = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, opts) ?: return null
        if (rot == 0) return src
        val m = Matrix()
        m.postRotate(rot.toFloat())
        return Bitmap.createBitmap(src, 0, 0, src.width, src.height, m, true)
    }

    // ------------------------------------------------------------------ small helpers

    private fun showStatus(text: String?) {
        if (text == null) {
            status.visibility = View.GONE
        } else {
            status.text = text
            status.visibility = View.VISIBLE
        }
    }

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    companion object {
        private const val TAG = "NeoCam"
        private const val REQ_CAM = 7
    }
}
