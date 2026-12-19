package com.stark.neocam

import android.util.Log
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * HDR+-style burst pipeline (simplified):
 *  1. pick the sharpest of the first frames as reference
 *  2. align every frame to it (phase correlation + ECC euclidean on 1/4-res luma)
 *  3. merge in YUV with per-pixel ghost rejection (moving things are taken from the reference)
 *  4. tone map: linearise, apply exposure gain, highlight roll-off, back to gamma
 *  5. finish: gentle local contrast (CLAHE), unsharp mask, chroma noise smoothing
 * Works in horizontal strips so memory stays low on 12.5MP frames.
 */
object Pipeline {
    private const val TAG = "NeoPipeline"

    class Params(
        val iso: Int,
        val gain: Float,       // exposure gain to apply in linear light (>=1 brightens)
        val sharpen: Double,   // unsharp amount on L
        val localContrast: Double, // CLAHE blend 0..1
        val saturation: Double
    )

    /** frames: NV21 Mats (rows = h*3/2, cols = w, CV_8UC1). Caller releases them. Returns BGR 8UC3. */
    fun run(frames: List<Mat>, w: Int, h: Int, p: Params, progress: (String) -> Unit): Mat {
        val n = frames.size
        val ys = frames.map { it.submat(0, h, 0, w) }
        val uvs = frames.map { it.submat(h, h + h / 2, 0, w).reshape(2) }

        // ---------- 1+2: reference + alignment ----------
        val warps = arrayOfNulls<Mat>(n)
        var refIdx = 0
        if (n > 1) {
            progress("Aligning $n frames")
            val s = 4
            val sw = w / s
            val sh = h / s
            val smalls = ys.map { y ->
                val m = Mat()
                Imgproc.resize(y, m, Size(sw.toDouble(), sh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                m
            }
            refIdx = pickSharpest(smalls, min(3, n))
            val refF = Mat()
            smalls[refIdx].convertTo(refF, CvType.CV_32F)
            val win = Mat()
            Imgproc.createHanningWindow(win, refF.size(), CvType.CV_32F)
            for (i in 0 until n) {
                if (i == refIdx) continue
                warps[i] = try { align(refF, smalls[i], win, s.toDouble(), sw, sh) } catch (e: Exception) {
                    Log.w(TAG, "align failed for frame $i", e); null
                }
            }
            refF.release(); win.release()
            smalls.forEach { it.release() }
        }
        val used = (0 until n).filter { it == refIdx || warps[it] != null }
        Log.i(TAG, "merging ${used.size}/$n frames, ref=$refIdx")

        // ---------- 3+4: merge + tone, strip by strip ----------
        progress(if (used.size > 1) "Merging ${used.size} frames" else "Processing")
        val out = Mat(h + h / 2, w, CvType.CV_8UC1)
        val outY = out.submat(0, h, 0, w)
        val outUV = out.submat(h, h + h / 2, 0, w).reshape(2)
        val t = (2.5 + 2.0 * sqrt(p.iso / 100.0)).coerceIn(3.0, 24.0)
        val margin = 16
        val stripH = 512
        var y0 = 0
        while (y0 < h) {
            val y1 = min(h, y0 + stripH)
            val e0 = max(0, y0 - margin)
            val e1 = min(h, y1 + margin)
            mergeStrip(ys, uvs, warps, used, refIdx, w, y0, y1, e0, e1, t, p, outY, outUV)
            y0 = y1
        }
        warps.forEach { it?.release() }

        // ---------- 5: finish ----------
        progress("Finishing")
        val bgr = Mat()
        Imgproc.cvtColor(out, bgr, Imgproc.COLOR_YUV2BGR_NV21)
        out.release()
        finish(bgr, p)
        return bgr
    }

    private fun pickSharpest(smalls: List<Mat>, k: Int): Int {
        var best = 0
        var bestV = -1.0
        val lap = Mat()
        val mean = MatOfDouble()
        val std = MatOfDouble()
        for (i in 0 until k) {
            Imgproc.Laplacian(smalls[i], lap, CvType.CV_32F)
            Core.meanStdDev(lap, mean, std)
            val v = std.toArray()[0]
            if (v > bestV) { bestV = v; best = i }
        }
        lap.release(); mean.release(); std.release()
        return best
    }

    /** Returns a full-res 2x3 warp mapping reference coords -> frame coords, or null if unreliable. */
    private fun align(refF: Mat, small: Mat, win: Mat, s: Double, sw: Int, sh: Int): Mat? {
        val f = Mat()
        small.convertTo(f, CvType.CV_32F)
        // phaseCorrelate may apply the window to its inputs in place, so give it copies.
        val a1 = refF.clone()
        val a2 = f.clone()
        val shift = try { Imgproc.phaseCorrelate(a1, a2, win) } catch (e: Exception) { Point(0.0, 0.0) }
        a1.release(); a2.release()
        var best: Mat? = null
        var bestCc = -1.0
        val inits = if (shift.x == 0.0 && shift.y == 0.0) doubleArrayOf(0.0) else doubleArrayOf(1.0, -1.0, 0.0)
        for (sign in inits) {
            val warp = Mat.eye(2, 3, CvType.CV_32F)
            warp.put(0, 2, shift.x * sign)
            warp.put(1, 2, shift.y * sign)
            val cc = try {
                Video.findTransformECC(
                    refF, f, warp, Video.MOTION_EUCLIDEAN,
                    TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 100, 1e-5),
                    Mat(), 5
                )
            } catch (e: Exception) { -1.0 }
            if (cc > bestCc) {
                best?.release(); best = warp; bestCc = cc
            } else {
                warp.release()
            }
            if (bestCc > 0.95) break
        }
        f.release()
        val wm = best ?: return null
        if (bestCc < 0.8) { wm.release(); return null }

        val a = FloatArray(6)
        wm.get(0, 0, a)
        wm.release()
        val angle = abs(atan2(a[3].toDouble(), a[0].toDouble()))
        if (angle > 0.05 || abs(a[2]) > sw * 0.12 || abs(a[5]) > sh * 0.12) return null

        // small -> full: x_full = s*x_small + c, c = (s-1)/2
        val c = (s - 1.0) / 2.0
        val tx = s * a[2] + (1.0 - a[0]) * c - a[1] * c
        val ty = s * a[5] - a[3] * c + (1.0 - a[4]) * c
        val full = Mat(2, 3, CvType.CV_32F)
        full.put(0, 0, a[0].toDouble(), a[1].toDouble(), tx, a[3].toDouble(), a[4].toDouble(), ty)
        return full
    }

    private fun mergeStrip(
        ys: List<Mat>, uvs: List<Mat>, warps: Array<Mat?>, used: List<Int>, refIdx: Int,
        w: Int, y0: Int, y1: Int, e0: Int, e1: Int, t: Double, p: Params,
        outY: Mat, outUV: Mat
    ) {
        val sh = e1 - e0
        val ySize = Size(w.toDouble(), sh.toDouble())
        val uvSize = Size((w / 2).toDouble(), (sh / 2).toDouble())
        val sumY = Mat.zeros(sh, w, CvType.CV_32F)
        val sumW = Mat.zeros(sh, w, CvType.CV_32F)
        val sumUV = Mat.zeros(sh / 2, w / 2, CvType.CV_32FC2)
        val sumWuv = Mat.zeros(sh / 2, w / 2, CvType.CV_32FC2)

        val refY = ys[refIdx].submat(e0, e1, 0, w)
        val refBlur = Mat()
        Imgproc.GaussianBlur(refY, refBlur, Size(5.0, 5.0), 0.0)
        val refUV = uvs[refIdx].submat(e0 / 2, e1 / 2, 0, w / 2)
        val refUVBlur = Mat()
        Imgproc.GaussianBlur(refUV, refUVBlur, Size(5.0, 5.0), 0.0)
        refUV.release()

        for (i in used) {
            val y8: Mat
            val uv8: Mat
            val wgt: Mat
            if (i == refIdx) {
                y8 = refY
                uv8 = uvs[i].submat(e0 / 2, e1 / 2, 0, w / 2)
                wgt = Mat.ones(sh, w, CvType.CV_32F)
            } else {
                val a = FloatArray(6)
                warps[i]!!.get(0, 0, a)
                val my = Mat(2, 3, CvType.CV_32F)
                my.put(
                    0, 0,
                    a[0].toDouble(), a[1].toDouble(), a[2].toDouble() + a[1].toDouble() * e0,
                    a[3].toDouble(), a[4].toDouble(), a[5].toDouble() + a[4].toDouble() * e0
                )
                y8 = Mat()
                Imgproc.warpAffine(
                    ys[i], y8, my, ySize,
                    Imgproc.INTER_LINEAR + Imgproc.WARP_INVERSE_MAP, Core.BORDER_REFLECT
                )
                val e0h = (e0 / 2).toDouble()
                val muv = Mat(2, 3, CvType.CV_32F)
                muv.put(
                    0, 0,
                    a[0].toDouble(), a[1].toDouble(), a[2].toDouble() / 2.0 + a[1].toDouble() * e0h,
                    a[3].toDouble(), a[4].toDouble(), a[5].toDouble() / 2.0 + a[4].toDouble() * e0h
                )
                uv8 = Mat()
                Imgproc.warpAffine(
                    uvs[i], uv8, muv, uvSize,
                    Imgproc.INTER_LINEAR + Imgproc.WARP_INVERSE_MAP, Core.BORDER_REFLECT
                )
                my.release(); muv.release()

                // Ghost rejection: weight 1 where the frame matches the reference, fading to 0 by 2T.
                val bl = Mat()
                Imgproc.GaussianBlur(y8, bl, Size(5.0, 5.0), 0.0)
                val d8 = Mat()
                Core.absdiff(bl, refBlur, d8)
                wgt = Mat()
                d8.convertTo(wgt, CvType.CV_32F, -1.0 / t, 2.0)
                Imgproc.threshold(wgt, wgt, 1.0, 1.0, Imgproc.THRESH_TRUNC)
                Imgproc.threshold(wgt, wgt, 0.0, 0.0, Imgproc.THRESH_TOZERO)

                // Same test on chroma, so movers with the same brightness but a different colour are caught too.
                val ub = Mat()
                Imgproc.GaussianBlur(uv8, ub, Size(5.0, 5.0), 0.0)
                val duv = Mat()
                Core.absdiff(ub, refUVBlur, duv)
                val dch = ArrayList<Mat>()
                Core.split(duv, dch)
                val dmax = Mat()
                Core.max(dch[0], dch[1], dmax)
                val wc = Mat()
                dmax.convertTo(wc, CvType.CV_32F, -1.0 / t, 2.0)
                Imgproc.threshold(wc, wc, 1.0, 1.0, Imgproc.THRESH_TRUNC)
                Imgproc.threshold(wc, wc, 0.0, 0.0, Imgproc.THRESH_TOZERO)
                val wcf = Mat()
                Imgproc.resize(wc, wcf, ySize, 0.0, 0.0, Imgproc.INTER_LINEAR)
                Core.min(wgt, wcf, wgt)
                ub.release(); duv.release(); dch.forEach { it.release() }; dmax.release(); wc.release(); wcf.release()

                Imgproc.blur(wgt, wgt, Size(7.0, 7.0))
                bl.release(); d8.release()
            }

            val yF = Mat()
            y8.convertTo(yF, CvType.CV_32F)
            Imgproc.accumulateProduct(yF, wgt, sumY)
            Imgproc.accumulate(wgt, sumW)

            val wuv = Mat()
            Imgproc.resize(wgt, wuv, uvSize, 0.0, 0.0, Imgproc.INTER_AREA)
            val w2 = Mat()
            Core.merge(listOf(wuv, wuv), w2)
            val uvF = Mat()
            uv8.convertTo(uvF, CvType.CV_32F)
            Imgproc.accumulateProduct(uvF, w2, sumUV)
            Imgproc.accumulate(w2, sumWuv)

            yF.release(); wuv.release(); w2.release(); uvF.release(); wgt.release()
            if (i != refIdx) { y8.release() }
            uv8.release()
        }

        val yM = Mat()
        Core.divide(sumY, sumW, yM)
        val uvM = Mat()
        Core.divide(sumUV, sumWuv, uvM)
        sumY.release(); sumW.release(); sumUV.release(); sumWuv.release()
        refBlur.release(); refUVBlur.release(); refY.release()

        // ---- tone (luma) ----
        val yT = toneY(yM, p.gain)

        // ---- chroma follows luma change, with saturation ----
        val num = Mat()
        Core.add(yT, Scalar.all(4.0), num)
        val den = Mat()
        Core.add(yM, Scalar.all(4.0), den)
        val r = Mat()
        Core.divide(num, den, r)
        clampLow(r, 0.7)
        Imgproc.threshold(r, r, 1.8, 1.8, Imgproc.THRESH_TRUNC)
        Core.multiply(r, Scalar.all(p.saturation), r)
        val ruv = Mat()
        Imgproc.resize(r, ruv, uvSize, 0.0, 0.0, Imgproc.INTER_AREA)
        val r2 = Mat()
        Core.merge(listOf(ruv, ruv), r2)
        Core.subtract(uvM, Scalar.all(128.0), uvM)
        Core.multiply(uvM, r2, uvM)
        Core.add(uvM, Scalar.all(128.0), uvM)
        num.release(); den.release(); r.release(); ruv.release(); r2.release()

        // ---- write the strip (without its margins) ----
        val yo8 = Mat()
        yT.convertTo(yo8, CvType.CV_8U)
        val uvo8 = Mat()
        uvM.convertTo(uvo8, CvType.CV_8U)
        val cy = y0 - e0
        val rows = y1 - y0
        val ySrc = yo8.submat(cy, cy + rows, 0, w)
        val yDst = outY.submat(y0, y1, 0, w)
        ySrc.copyTo(yDst)
        val uvSrc = uvo8.submat(cy / 2, (cy + rows) / 2, 0, w / 2)
        val uvDst = outUV.submat(y0 / 2, y1 / 2, 0, w / 2)
        uvSrc.copyTo(uvDst)
        ySrc.release(); yDst.release(); uvSrc.release(); uvDst.release()
        yo8.release(); uvo8.release(); yT.release(); yM.release(); uvM.release()
    }

    /** y in 0..255 (gamma). Linearise, apply gain, Reinhard-extended roll-off with white point = gain, re-gamma. */
    private fun toneY(y: Mat, gain: Float): Mat {
        val g = max(gain, 1f).toDouble()
        val x = Mat()
        Core.multiply(y, Scalar.all(1.0 / 255.0), x)
        clampLow(x, 0.0)
        Core.pow(x, 2.2, x)
        Core.multiply(x, Scalar.all(g), x)
        val numr = Mat()
        x.convertTo(numr, -1, 1.0 / (g * g), 1.0)   // 1 + x/W^2
        Core.multiply(numr, x, numr)
        val denr = Mat()
        Core.add(x, Scalar.all(1.0), denr)
        Core.divide(numr, denr, x)
        numr.release(); denr.release()
        Core.pow(x, 1.0 / 2.2, x)
        Core.multiply(x, Scalar.all(255.0), x)
        return x
    }

    private fun clampLow(m: Mat, lo: Double) {
        Core.subtract(m, Scalar.all(lo), m)
        Imgproc.threshold(m, m, 0.0, 0.0, Imgproc.THRESH_TOZERO)
        Core.add(m, Scalar.all(lo), m)
    }

    /** Local contrast + sharpening on L, light chroma smoothing on a/b. In place on BGR 8UC3. */
    private fun finish(bgr: Mat, p: Params) {
        val lab = Mat()
        Imgproc.cvtColor(bgr, lab, Imgproc.COLOR_BGR2Lab)
        val ch = ArrayList<Mat>()
        Core.split(lab, ch)
        val l = ch[0]
        if (p.localContrast > 0.0) {
            val cl = Mat()
            Imgproc.createCLAHE(1.6, Size(8.0, 8.0)).apply(l, cl)
            Core.addWeighted(l, 1.0 - p.localContrast, cl, p.localContrast, 0.0, l)
            cl.release()
        }
        if (p.sharpen > 0.0) {
            val bl = Mat()
            Imgproc.GaussianBlur(l, bl, Size(0.0, 0.0), 1.1)
            Core.addWeighted(l, 1.0 + p.sharpen, bl, -p.sharpen, 0.0, l)
            bl.release()
        }
        Imgproc.GaussianBlur(ch[1], ch[1], Size(5.0, 5.0), 0.0)
        Imgproc.GaussianBlur(ch[2], ch[2], Size(5.0, 5.0), 0.0)
        Core.merge(ch, lab)
        Imgproc.cvtColor(lab, bgr, Imgproc.COLOR_Lab2BGR)
        ch.forEach { it.release() }
        lab.release()
    }
}
