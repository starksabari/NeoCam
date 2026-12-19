package com.stark.neocam

import android.media.Image
import kotlin.math.min

object ImageUtil {
    private var rowU = ByteArray(0)
    private var rowV = ByteArray(0)

    /** Copies a YUV_420_888 Image into an NV21 (Y + interleaved VU) byte array of size w*h*3/2. */
    fun toNv21(image: Image, out: ByteArray) {
        val w = image.width
        val h = image.height
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        // ---- Y ----
        val yBuf = yPlane.buffer
        val yRs = yPlane.rowStride
        val yPs = yPlane.pixelStride
        if (yPs == 1 && yRs == w) {
            yBuf.position(0)
            yBuf.get(out, 0, w * h)
        } else {
            for (r in 0 until h) {
                if (yPs == 1) {
                    yBuf.position(r * yRs)
                    yBuf.get(out, r * w, w)
                } else {
                    val base = r * yRs
                    for (c in 0 until w) out[r * w + c] = yBuf.get(base + c * yPs)
                }
            }
        }

        // ---- VU interleaved ----
        val cw = w / 2
        val ch = h / 2
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer
        val rs = uPlane.rowStride
        val ps = uPlane.pixelStride
        if (rowU.size < rs) {
            rowU = ByteArray(rs)
            rowV = ByteArray(rs)
        }
        val need = (cw - 1) * ps + 1
        var o = w * h
        for (r in 0 until ch) {
            val base = r * rs
            uBuf.position(base)
            uBuf.get(rowU, 0, min(need, uBuf.remaining()))
            vBuf.position(base)
            vBuf.get(rowV, 0, min(need, vBuf.remaining()))
            var idx = 0
            for (c in 0 until cw) {
                out[o++] = rowV[idx]
                out[o++] = rowU[idx]
                idx += ps
            }
        }
    }
}
