package com.stark.neocam

import android.content.ContentValues
import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.DngCreator
import android.hardware.camera2.TotalCaptureResult
import android.media.ExifInterface
import android.media.Image
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

data class ShotMeta(
    val iso: Int,
    val exposureNs: Long,
    val focalMm: Float,
    val aperture: Float,
    val frames: Int,
    val lensLabel: String
)

object Saver {
    private const val FOLDER = "NeoCam"

    fun fileName(ext: String, suffix: String = ""): String {
        val ts = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(Date())
        return "NEO_$ts$suffix.$ext"
    }

    /** Saves JPEG bytes to DCIM/NeoCam with EXIF. exifOrientation: ExifInterface.ORIENTATION_* */
    fun saveJpeg(ctx: Context, bytes: ByteArray, meta: ShotMeta, exifOrientation: Int): Uri? {
        val tmp = File(ctx.cacheDir, "pending.jpg")
        tmp.writeBytes(bytes)
        try {
            val exif = ExifInterface(tmp.absolutePath)
            val now = SimpleDateFormat("yyyy:MM:dd HH:mm:ss", Locale.US).format(Date())
            exif.setAttribute(ExifInterface.TAG_MAKE, Build.MANUFACTURER)
            exif.setAttribute(ExifInterface.TAG_MODEL, Build.MODEL)
            exif.setAttribute(ExifInterface.TAG_SOFTWARE, "NeoCam (${meta.frames}-frame merge, ${meta.lensLabel})")
            exif.setAttribute(ExifInterface.TAG_DATETIME, now)
            exif.setAttribute(ExifInterface.TAG_DATETIME_ORIGINAL, now)
            exif.setAttribute(ExifInterface.TAG_DATETIME_DIGITIZED, now)
            if (meta.exposureNs > 0) {
                exif.setAttribute(ExifInterface.TAG_EXPOSURE_TIME, "${meta.exposureNs}/1000000000")
            }
            if (meta.iso > 0) exif.setAttribute(ExifInterface.TAG_PHOTOGRAPHIC_SENSITIVITY, meta.iso.toString())
            if (meta.focalMm > 0f) {
                exif.setAttribute(ExifInterface.TAG_FOCAL_LENGTH, "${(meta.focalMm * 1000).toInt()}/1000")
            }
            if (meta.aperture > 0f) {
                exif.setAttribute(ExifInterface.TAG_F_NUMBER, "${(meta.aperture * 100).toInt()}/100")
            }
            exif.setAttribute(ExifInterface.TAG_ORIENTATION, exifOrientation.toString())
            exif.saveAttributes()
        } catch (e: Exception) {
            // EXIF is nice-to-have; keep the photo anyway.
        }

        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, fileName("jpg"))
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_DCIM + "/" + FOLDER)
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val resolver = ctx.contentResolver
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return null
        resolver.openOutputStream(uri)?.use { out -> tmp.inputStream().use { it.copyTo(out) } }
        values.clear()
        values.put(MediaStore.Images.Media.IS_PENDING, 0)
        resolver.update(uri, values, null, null)
        tmp.delete()
        return uri
    }

    fun saveDng(
        ctx: Context,
        chars: CameraCharacteristics,
        result: TotalCaptureResult,
        image: Image,
        exifOrientation: Int
    ): Uri? {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, fileName("dng"))
            put(MediaStore.Images.Media.MIME_TYPE, "image/x-adobe-dng")
            put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_DCIM + "/" + FOLDER)
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val resolver = ctx.contentResolver
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return null
        DngCreator(chars, result).use { dng ->
            dng.setOrientation(exifOrientation)
            resolver.openOutputStream(uri)?.use { out -> dng.writeImage(out, image) }
        }
        values.clear()
        values.put(MediaStore.Images.Media.IS_PENDING, 0)
        resolver.update(uri, values, null, null)
        return uri
    }

    fun exifFromDegrees(deg: Int): Int = when ((deg % 360 + 360) % 360) {
        90 -> ExifInterface.ORIENTATION_ROTATE_90
        180 -> ExifInterface.ORIENTATION_ROTATE_180
        270 -> ExifInterface.ORIENTATION_ROTATE_270
        else -> ExifInterface.ORIENTATION_NORMAL
    }
}
