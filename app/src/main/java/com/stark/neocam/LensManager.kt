package com.stark.neocam

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.os.Build
import android.util.Range
import java.util.Locale
import kotlin.math.sqrt

enum class LensKind { ULTRAWIDE, MAIN, MAIN_2X, TELE, MACRO, FRONT }

/**
 * One button in the lens bar.
 * cameraId = the Camera2 id to open; zoom = CONTROL_ZOOM_RATIO (or crop) to apply on it.
 */
data class Lens(
    val kind: LensKind,
    val label: String,
    val cameraId: String,
    val zoom: Float,
    val macro: Boolean,
    val note: String
)

data class CamInfo(
    val id: String,
    val listed: Boolean,
    val facing: Int,
    val focalMm: Float,
    val eqFocal: Float,
    val megapixels: Float,
    val logical: Boolean,
    val physicalIds: Set<String>,
    val zoomRange: Range<Float>?,
    val minFocusDiopters: Float,
    val raw: Boolean,
    val manual: Boolean,
    val level: Int
)

/**
 * Finds the Edge 50 Neo's lenses: 50MP main (LYT-700C, 24mm eq), 13MP ultrawide (13mm eq, AF, macro),
 * 10MP 3x telephoto (73mm eq), 32MP front. Works generically so it degrades gracefully if Motorola
 * hides some of them from third-party apps.
 */
class LensManager(context: Context) {
    private val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    val cams = mutableListOf<CamInfo>()
    val lenses = mutableListOf<Lens>()

    fun chars(id: String): CameraCharacteristics = manager.getCameraCharacteristics(id)

    fun scan() {
        cams.clear()
        lenses.clear()
        val listed = try { manager.cameraIdList.toList() } catch (e: Exception) { emptyList() }
        val ids = LinkedHashSet<String>(listed)
        for (i in 0..15) ids.add(i.toString())
        for (id in ids) {
            val c = try { manager.getCameraCharacteristics(id) } catch (e: Exception) { null } ?: continue
            cams.add(info(id, c, listed.contains(id)))
        }
        build()
    }

    private fun info(id: String, c: CameraCharacteristics, listed: Boolean): CamInfo {
        val caps = c.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)?.toSet() ?: emptySet()
        val focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.minOrNull() ?: 0f
        val size = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
        val diag = if (size != null) sqrt(size.width * size.width + size.height * size.height) else 0f
        val eq = if (diag > 0f && focal > 0f) focal * 43.27f / diag else 0f
        val px = c.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
        val mp = if (px != null) px.width.toFloat() * px.height / 1_000_000f else 0f
        val logical = caps.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA)
        val phys = if (logical) c.physicalCameraIds else emptySet()
        val zr: Range<Float>? = if (Build.VERSION.SDK_INT >= 30) c.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE) else null
        return CamInfo(
            id = id,
            listed = listed,
            facing = c.get(CameraCharacteristics.LENS_FACING) ?: -1,
            focalMm = focal,
            eqFocal = eq,
            megapixels = mp,
            logical = logical,
            physicalIds = phys,
            zoomRange = zr,
            minFocusDiopters = c.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f,
            raw = caps.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_RAW),
            manual = caps.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR),
            level = c.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL) ?: -1
        )
    }

    private fun build() {
        val back = cams.filter { it.listed && it.facing == CameraMetadata.LENS_FACING_BACK }
        val front = cams.filter { it.listed && it.facing == CameraMetadata.LENS_FACING_FRONT }
        val main = back.firstOrNull()

        if (main != null) {
            val others = back.filter { it.id != main.id }
            val uwDirect = others.filter { it.eqFocal in 1f..19f }.minByOrNull { it.eqFocal }
            val teleDirect = others.filter { it.eqFocal >= 45f }.maxByOrNull { it.eqFocal }
            val zr = main.zoomRange
            val mainEq = if (main.eqFocal > 0f) main.eqFocal else 24f

            val uw: Lens? = when {
                uwDirect != null -> Lens(
                    LensKind.ULTRAWIDE, ratioLabel(uwDirect.eqFocal / mainEq), uwDirect.id, 1f, false,
                    "Ultrawide · camera ${uwDirect.id}"
                )
                zr != null && zr.lower < 0.95f -> Lens(
                    LensKind.ULTRAWIDE, ratioLabel(zr.lower), main.id, zr.lower, false,
                    "Ultrawide via phone zoom"
                )
                else -> null
            }
            uw?.let { lenses.add(it) }

            lenses.add(Lens(LensKind.MAIN, "1×", main.id, 1f, false, "Main 50MP · camera ${main.id}"))
            lenses.add(Lens(LensKind.MAIN_2X, "2×", main.id, 2f, false, "Main 2× sensor crop"))

            val tele: Lens = when {
                teleDirect != null -> Lens(
                    LensKind.TELE, ratioLabel(teleDirect.eqFocal / mainEq), teleDirect.id, 1f, false,
                    "Telephoto · camera ${teleDirect.id}"
                )
                zr != null && zr.upper >= 2.9f -> Lens(
                    LensKind.TELE, "3×", main.id, 3f, false, "Telephoto via phone zoom"
                )
                else -> Lens(LensKind.TELE, "3×", main.id, 3f, false, "3× digital (tele hidden)")
            }
            lenses.add(tele)

            val macro: Lens = when {
                uwDirect != null && uwDirect.minFocusDiopters > 0f -> Lens(
                    LensKind.MACRO, "Macro", uwDirect.id, 1f, true, "Macro · ultrawide close focus"
                )
                uw != null && uwDirect == null -> Lens(
                    LensKind.MACRO, "Macro", uw.cameraId, uw.zoom, true, "Macro · ultrawide via zoom"
                )
                else -> Lens(LensKind.MACRO, "Macro", main.id, 2f, true, "Macro · main 2× close focus")
            }
            lenses.add(macro)
        }
        front.firstOrNull()?.let {
            lenses.add(Lens(LensKind.FRONT, "Selfie", it.id, 1f, false, "Front 32MP · camera ${it.id}"))
        }
    }

    fun diagnostics(): String {
        val sb = StringBuilder()
        sb.append("Device: ${Build.MANUFACTURER} ${Build.MODEL} · Android ${Build.VERSION.RELEASE}\n\n")
        sb.append("Buttons in use:\n")
        for (l in lenses) sb.append("• ${l.label}: ${l.note}  [id ${l.cameraId}, zoom ${fmt(l.zoom)}]\n")
        sb.append("\nAll cameras found:\n")
        for (c in cams) {
            val facing = when (c.facing) {
                CameraMetadata.LENS_FACING_BACK -> "back"
                CameraMetadata.LENS_FACING_FRONT -> "front"
                else -> "other"
            }
            sb.append("\nID ${c.id} · $facing · ${if (c.listed) "open to apps" else "HIDDEN from apps"}\n")
            sb.append("  ${fmt(c.focalMm)}mm (~${c.eqFocal.toInt()}mm eq) · ${fmt(c.megapixels)}MP · ${levelName(c.level)}\n")
            if (c.logical) sb.append("  logical multi-cam, physical ${c.physicalIds.joinToString(",")}\n")
            c.zoomRange?.let { sb.append("  zoom ${fmt(it.lower)}–${fmt(it.upper)}×\n") }
            sb.append("  min focus ${fmt(c.minFocusDiopters)} D · RAW ${yn(c.raw)} · manual ${yn(c.manual)}\n")
        }
        return sb.toString()
    }

    companion object {
        fun ratioLabel(r: Float): String {
            var s = String.format(Locale.US, "%.1f", r)
            if (s.endsWith(".0")) s = s.dropLast(2)
            return "$s×"
        }

        fun fmt(v: Float): String {
            var s = String.format(Locale.US, "%.2f", v)
            s = s.trimEnd('0').trimEnd('.')
            return s
        }

        private fun yn(b: Boolean) = if (b) "yes" else "no"

        private fun levelName(l: Int) = when (l) {
            CameraMetadata.INFO_SUPPORTED_HARDWARE_LEVEL_LEGACY -> "LEGACY"
            CameraMetadata.INFO_SUPPORTED_HARDWARE_LEVEL_LIMITED -> "LIMITED"
            CameraMetadata.INFO_SUPPORTED_HARDWARE_LEVEL_FULL -> "FULL"
            CameraMetadata.INFO_SUPPORTED_HARDWARE_LEVEL_3 -> "LEVEL_3"
            CameraMetadata.INFO_SUPPORTED_HARDWARE_LEVEL_EXTERNAL -> "EXTERNAL"
            else -> "?"
        }
    }
}
