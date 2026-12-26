package com.example.engine

import com.example.model.AdaptiveAdjustmentParams
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Immutable uniforms passed to the OpenGL ES 3.1 compute shader for single-pass
 * commercial-safe adaptive 3D LUT color grading, linear-light CAT16 white balance,
 * tone sculpting, skin-shielded vibrance, soft gamut compression, and IGN dithering.
 */
data class ColorGradeUniforms(
    val wbMatrixColMajor: FloatArray = IDENTITY_MAT3.copyOf(),
    val lutWeights: FloatArray = floatArrayOf(1f, 0f, 0f, 0f),
    val sharpness: Float = 0.25f,
    val contrast: Float = 1.08f,
    val saturation: Float = 1.08f,
    val vibrance: Float = 0.25f,
    val brightness: Float = 0f,
    val shadowsLift: Float = 0.04f,
    val brilliance: Float = 0.06f,
    val blacksCrush: Float = 0.03f,
    val whitesGain: Float = 0.04f,
    val highlightCompress: Float = 0.08f,
    val skinToneProtection: Float = 1f,
    val ditherStrength: Float = 1.0f / 255.0f,
    val frameSeed: Float = 0f
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is ColorGradeUniforms) return false
        return wbMatrixColMajor.contentEquals(other.wbMatrixColMajor) &&
            lutWeights.contentEquals(other.lutWeights) &&
            sharpness == other.sharpness &&
            contrast == other.contrast &&
            saturation == other.saturation &&
            vibrance == other.vibrance &&
            brightness == other.brightness &&
            shadowsLift == other.shadowsLift &&
            brilliance == other.brilliance &&
            blacksCrush == other.blacksCrush &&
            whitesGain == other.whitesGain &&
            highlightCompress == other.highlightCompress &&
            skinToneProtection == other.skinToneProtection &&
            ditherStrength == other.ditherStrength &&
            frameSeed == other.frameSeed
    }

    override fun hashCode(): Int {
        var result = wbMatrixColMajor.contentHashCode()
        result = 31 * result + lutWeights.contentHashCode()
        result = 31 * result + sharpness.hashCode()
        result = 31 * result + contrast.hashCode()
        result = 31 * result + saturation.hashCode()
        result = 31 * result + vibrance.hashCode()
        result = 31 * result + brightness.hashCode()
        result = 31 * result + shadowsLift.hashCode()
        result = 31 * result + brilliance.hashCode()
        result = 31 * result + blacksCrush.hashCode()
        result = 31 * result + whitesGain.hashCode()
        result = 31 * result + highlightCompress.hashCode()
        result = 31 * result + skinToneProtection.hashCode()
        result = 31 * result + ditherStrength.hashCode()
        result = 31 * result + frameSeed.hashCode()
        return result
    }

    companion object {
        val IDENTITY_MAT3 = floatArrayOf(
            1f, 0f, 0f,
            0f, 1f, 0f,
            0f, 0f, 1f
        )
    }
}

/**
 * Lightweight frame-level color telemetry measured on a tiny downsampled proxy (<= 64x64).
 */
data class FrameColorStats(
    val avgLuma: Float,
    val darkRatio: Float,
    val overRatio: Float,
    val satMean: Float,
    val contrastStd: Float,
    val meanCr: Float,
    val meanCb: Float,
    val shadesOfGrayR: Float,
    val shadesOfGrayG: Float,
    val shadesOfGrayB: Float,
    val minLuma: Float = 0f
)

/**
 * ClearKit first-party, 100% ClearKit-owned adaptive 3D LUT color grading engine.
 *
 * Zero third-party pretrained weights or restricted datasets:
 * - Generates 4 smooth, monotonic 33x33x33 basis 3D LUTs deterministically in code:
 *     0 = Natural Clean   (balanced neutral anchor, subtle S-curve + skin axis fidelity)
 *     1 = Vibrant Rich    (lush foliage/sky chroma separation, crisp micro-contrast)
 *     2 = Golden Cinema   (subtle warm highlights + gentle cool shadow depth)
 *     3 = Cool Crisp      (haze-clearing black anchor, airy cyan-blue clarity)
 * - Predicts scene-adaptive blending weights summing to 1.0 from compact frame telemetry.
 * - Computes linear-light CAT16 3x3 chromatic adaptation matrix from Shades-of-Gray (p=6).
 * - Smooths LUT weights, WB gains, tone scalars, and chroma means via scene-cut-gated EMA
 *   to eliminate frame-to-frame color flickering while snapping cleanly on hard cuts.
 */
object ColorGradingLutMath {

    const val LUT_SIZE = 33
    const val BASIS_COUNT = 4
    const val BASIS_NATURAL = 0
    const val BASIS_VIBRANT = 1
    const val BASIS_GOLDEN = 2
    const val BASIS_COOL_CRISP = 3

    // CAT16 (Li et al. 2017) chromatic adaptation matrix & inverse (row-major 3x3)
    private val CAT16_M = doubleArrayOf(
        0.401288, 0.650173, -0.051461,
        -0.250268, 1.204414, 0.045854,
        -0.002079, 0.048952, 0.953127
    )
    private val CAT16_MINV = doubleArrayOf(
        1.86206786, -1.01125463, 0.14918677,
        0.38752654, 0.62144744, -0.00897398,
        -0.01584150, -0.03412294, 1.04996444
    )

    // Pre-multiplied sRGB <-> XYZ (D65) matrices (IEC 61966-2-1 standard constants)
    private val RGB_TO_XYZ = doubleArrayOf(
        0.4124564, 0.3575761, 0.1804375,
        0.2126729, 0.7151522, 0.0721750,
        0.0193339, 0.1191920, 0.9503041
    )
    private val XYZ_TO_RGB = doubleArrayOf(
        3.2404542, -1.5371385, -0.4985314,
        -0.9692660, 1.8760108, 0.0415560,
        0.0556434, -0.2040259, 1.0572252
    )

    fun srgbToLinear(c: Double): Double {
        val x = c.coerceIn(0.0, 1.0)
        return if (x <= 0.04045) x / 12.92 else ((x + 0.055) / 1.055).pow(2.4)
    }

    fun linearToSrgb(c: Double): Double {
        val x = c.coerceIn(0.0, 1.0)
        return if (x <= 0.0031308) x * 12.92 else 1.055 * x.pow(1.0 / 2.4) - 0.055
    }

    fun smoothstep(edge0: Double, edge1: Double, x: Double): Double {
        val span = (edge1 - edge0).takeIf { abs(it) > 1e-9 } ?: return if (x >= edge1) 1.0 else 0.0
        val t = ((x - edge0) / span).coerceIn(0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)
    }

    /**
     * Generates a 33x33x33 RGBA8 3D LUT texture laid out in OpenGL ES order:
     * index = ((b * size + g) * size + r) * 4.
     * Every basis LUT is smooth, continuous, monotonic on the neutral axis, and keeps
     * skin-locus hues stable without clipping.
     */
    fun generateBasisLutRgba8(basisIndex: Int): ByteArray {
        val size = LUT_SIZE
        val data = ByteArray(size * size * size * 4)
        val denom = (size - 1).toDouble()
        var ptr = 0

        for (bi in 0 until size) {
            val b0 = bi / denom
            for (gi in 0 until size) {
                val g0 = gi / denom
                for (ri in 0 until size) {
                    val r0 = ri / denom
                    val rgb = evaluateBasisLutPoint(basisIndex, r0, g0, b0)
                    data[ptr++] = (rgb[0] * 255.0).roundToInt().coerceIn(0, 255).toByte()
                    data[ptr++] = (rgb[1] * 255.0).roundToInt().coerceIn(0, 255).toByte()
                    data[ptr++] = (rgb[2] * 255.0).roundToInt().coerceIn(0, 255).toByte()
                    data[ptr++] = 255.toByte()
                }
            }
        }
        return data
    }

    private fun evaluateBasisLutPoint(basisIndex: Int, r0: Double, g0: Double, b0: Double): DoubleArray {
        var r = srgbToLinear(r0)
        var g = srgbToLinear(g0)
        var b = srgbToLinear(b0)

        val lumaLin = (0.2126 * r + 0.7152 * g + 0.0722 * b).coerceIn(0.0, 1.0)
        // Smooth monotonic S-curve strength tailored per basis look
        val contrastPivot = 0.18 // ~mid-gray in linear light
        val (sCurveAmt, shadowLift, hlRoll, satBoost, warmHi, coolShad, greenLush, blueClear) = when (basisIndex) {
            BASIS_NATURAL -> LutParams(0.06, 0.015, 0.06, 0.06, 0.008, 0.004, 0.03, 0.03)
            BASIS_VIBRANT -> LutParams(0.11, 0.028, 0.10, 0.22, 0.010, 0.008, 0.11, 0.12)
            BASIS_GOLDEN -> LutParams(0.13, 0.012, 0.14, 0.14, 0.055, 0.045, 0.03, 0.04)
            else -> LutParams(0.12, 0.010, 0.10, 0.15, -0.018, 0.038, 0.06, 0.10) // COOL_CRISP
        }

        // 1. Luminance-preserving smooth tone curve (guaranteed monotonic)
        val curved = applySmoothLinearTone(lumaLin, contrastPivot, sCurveAmt, shadowLift, hlRoll)
        if (lumaLin > 1e-6) {
            val scale = curved / lumaLin
            r *= scale
            g *= scale
            b *= scale
        } else {
            r = curved
            g = curved
            b = curved
        }

        // 2. Gentle split-toning (highlights vs shadows) weighted strictly away from pure black/white
        val midMask = 4.0 * curved * (1.0 - curved)
        val hiMask = smoothstep(0.32, 0.78, curved) * (1.0 - smoothstep(0.88, 1.0, curved))
        val shMask = (1.0 - smoothstep(0.08, 0.45, curved)) * smoothstep(0.01, 0.12, curved)

        r += hiMask * warmHi * 0.28 - shMask * coolShad * 0.22
        g += hiMask * (warmHi * 0.09)
        b += -hiMask * warmHi * 0.26 + shMask * coolShad * 0.30

        // 3. Hue-aware enrichment (gentle lush greens & crisp blues) with continuous skin protection
        val sr = linearToSrgb(r)
        val sg = linearToSrgb(g)
        val sb = linearToSrgb(b)
        val y = 0.299 * sr + 0.587 * sg + 0.114 * sb
        val maxC = max(sr, max(sg, sb))
        val minC = min(sr, min(sg, sb))
        val sat = if (maxC > 1e-4) ((maxC - minC) / maxC).coerceIn(0.0, 1.0) else 0.0
        val skinKeep = skinNonMaskWeightContinuous(sr, sg, sb).toDouble()

        val greenDom = smoothstep(0.02, 0.22, sg - max(sr, sb)) * (1.0 - 0.35 * sat)
        val blueDom = smoothstep(0.02, 0.22, sb - max(sr, sg)) * (1.0 - 0.35 * sat)
        val extraSat = satBoost * (1.0 - 0.58 * sat * sat) * (0.45 + 0.55 * midMask)
        val gain = 1.0 + (extraSat + greenDom * greenLush + blueDom * blueClear) * skinKeep

        var outR = y + (sr - y) * gain
        var outG = y + (sg - y) * gain
        var outB = y + (sb - y) * gain

        // Soft gamut rolloff to prevent abrupt channel clipping at saturated edges
        val peak = max(outR, max(outG, outB))
        if (peak > 1.0) {
            val lumaOut = 0.299 * outR + 0.587 * outG + 0.114 * outB
            val denom = max(peak - lumaOut, 1e-6)
            val t = ((1.0 - lumaOut) / denom).coerceIn(0.0, 1.0)
            outR = lumaOut + (outR - lumaOut) * t
            outG = lumaOut + (outG - lumaOut) * t
            outB = lumaOut + (outB - lumaOut) * t
        }
        val floor = min(outR, min(outG, outB))
        if (floor < 0.0) {
            val lumaOut = 0.299 * outR + 0.587 * outG + 0.114 * outB
            val denom = max(lumaOut - floor, 1e-6)
            val t = (lumaOut / denom).coerceIn(0.0, 1.0)
            outR = lumaOut + (outR - lumaOut) * t
            outG = lumaOut + (outG - lumaOut) * t
            outB = lumaOut + (outB - lumaOut) * t
        }

        // Preserve neutral anchor precision at extreme black/white corners
        val neutralSnap = 1.0 - smoothstep(0.0, 0.03, sat)
        if (neutralSnap > 0.0 && (lumaLin < 0.015 || lumaLin > 0.985)) {
            outR = outR * (1.0 - neutralSnap * 0.65) + linearToSrgb(lumaLin) * (neutralSnap * 0.65)
            outG = outG * (1.0 - neutralSnap * 0.65) + linearToSrgb(lumaLin) * (neutralSnap * 0.65)
            outB = outB * (1.0 - neutralSnap * 0.65) + linearToSrgb(lumaLin) * (neutralSnap * 0.65)
        }

        return doubleArrayOf(outR.coerceIn(0.0, 1.0), outG.coerceIn(0.0, 1.0), outB.coerceIn(0.0, 1.0))
    }

    private fun applySmoothLinearTone(
        x: Double,
        pivot: Double,
        sCurveAmt: Double,
        shadowLift: Double,
        hlRoll: Double
    ): Double {
        if (x <= 0.0) return 0.0
        if (x >= 1.0) return 1.0
        // Blend between linear identity and smooth perceptual S-curve around mid-gray
        val power = 1.0 + sCurveAmt * 0.95
        val xp = x.pow(power)
        val pp = pivot.pow(power)
        val sVal = xp / (xp + ((1.0 - x).pow(power) * pp / max(1.0 - pp, 1e-6)))
        var y = x * (1.0 - sCurveAmt * 0.55) + sVal * (sCurveAmt * 0.55)
        // Subtle shadow lift that tapers to 0 at black and midtones
        val shBell = (1.0 - x).pow(2.4) * smoothstep(0.0, 0.08, x)
        y += shBell * shadowLift * 0.45
        // Soft highlight compression shoulder (normalized so y(1) = 1.0)
        if (hlRoll > 1e-4) {
            val k = hlRoll * 0.55
            val shoulder = y / (1.0 + k * y)
            val norm = 1.0 / (1.0 + k)
            y = (shoulder / norm)
        }
        return y.coerceIn(0.0, 1.0)
    }

    /**
     * Continuous smoothstep YCrCb skin-tone non-mask weight:
     * Returns ~0.28 inside core human skin locus (strong protection from oversaturation/shifts)
     * and smoothly ramps to 1.0 outside with ZERO binary seam boundaries.
     */
    fun skinNonMaskWeightContinuous(rNorm: Double, gNorm: Double, bNorm: Double): Float {
        val y = 0.299 * rNorm + 0.587 * gNorm + 0.114 * bNorm
        val cr = (rNorm - y) * 0.713 + 0.5
        val cb = (bNorm - y) * 0.564 + 0.5
        // Smooth elliptical distance centered near skin locus (Cr=0.595, Cb=0.405)
        val dCr = (cr - 0.595) / 0.075
        val dCb = (cb - 0.405) / 0.095
        val dist = sqrt(dCr * dCr + dCb * dCb)
        val coreMask = 1.0 - smoothstep(0.75, 1.65, dist)
        val lumLow = smoothstep(0.08, 0.20, y)
        val lumHigh = 1.0 - smoothstep(0.86, 0.98, y)
        val inSkin = coreMask * lumLow * lumHigh
        return (1.0 - inSkin * 0.72).toFloat().coerceIn(0.28f, 1.0f)
    }

    /**
     * Computes a linear-light 3x3 CAT16 chromatic adaptation matrix (column-major FloatArray(9)
     * ready for OpenGL ES `glUniformMatrix3fv`) from safe RGB white balance gains.
     */
    fun computeCat16WbMatrixColMajor(gainR: Float, gainG: Float, gainB: Float): FloatArray {
        val r = gainR.toDouble().coerceIn(0.84, 1.18)
        val g = gainG.toDouble().coerceIn(0.92, 1.08)
        val b = gainB.toDouble().coerceIn(0.84, 1.18)
        if (abs(r - 1.0) < 0.002 && abs(g - 1.0) < 0.002 && abs(b - 1.0) < 0.002) {
            return ColorGradeUniforms.IDENTITY_MAT3.copyOf()
        }

        // Convert source white point (1/gain) to XYZ -> CAT16 LMS, adapt to D65 neutral (1,1,1)
        val srcWhiteRgb = doubleArrayOf(1.0 / r, 1.0 / g, 1.0 / b)
        val srcXyz = mul3Vec(RGB_TO_XYZ, srcWhiteRgb)
        val refXyz = mul3Vec(RGB_TO_XYZ, doubleArrayOf(1.0, 1.0, 1.0))

        val srcLms = mul3Vec(CAT16_M, srcXyz)
        val refLms = mul3Vec(CAT16_M, refXyz)

        val dL = (refLms[0] / max(srcLms[0], 1e-6)).coerceIn(0.78, 1.28)
        val dM = (refLms[1] / max(srcLms[1], 1e-6)).coerceIn(0.78, 1.28)
        val dS = (refLms[2] / max(srcLms[2], 1e-6)).coerceIn(0.78, 1.28)

        val diag = doubleArrayOf(
            dL, 0.0, 0.0,
            0.0, dM, 0.0,
            0.0, 0.0, dS
        )
        // M_rgb = XYZ_TO_RGB * CAT16_MINV * diag * CAT16_M * RGB_TO_XYZ
        val t1 = mul3Mat(diag, CAT16_M)
        val t2 = mul3Mat(CAT16_MINV, t1)
        val t3 = mul3Mat(t2, RGB_TO_XYZ)
        val mRgb = mul3Mat(XYZ_TO_RGB, t3)

        // Convert row-major mRgb to column-major FloatArray(9) for GLSL mat3
        return floatArrayOf(
            mRgb[0].toFloat(), mRgb[3].toFloat(), mRgb[6].toFloat(),
            mRgb[1].toFloat(), mRgb[4].toFloat(), mRgb[7].toFloat(),
            mRgb[2].toFloat(), mRgb[5].toFloat(), mRgb[8].toFloat()
        )
    }

    /**
     * Predicts smooth normalized blending weights [Natural, Vibrant, Golden, CoolCrisp]
     * summing to 1.0 from scene telemetry and enhancement profile.
     */
    fun predictBasisWeights(
        avgLuma: Float,
        darkRatio: Float,
        overRatio: Float,
        satMean: Float,
        contrastStd: Float,
        wbShiftR: Float,
        wbShiftB: Float,
        profileId: String
    ): FloatArray {
        val dullness = ((95f - satMean) / 70f).coerceIn(0f, 1f)
        val haze = ((48f - contrastStd) / 38f).coerceIn(0f, 1f) * (1f - darkRatio).coerceIn(0.2f, 1f)
        val warmMood = ((wbShiftB - wbShiftR) * 3.0f).coerceIn(-0.4f, 0.7f).coerceAtLeast(0f) *
            (1f - overRatio * 2f).coerceIn(0.3f, 1f)
        val dramatic = (contrastStd / 72f).coerceIn(0f, 1f) * (1f - haze * 0.5f)

        val profileVibrantScale = when (profileId) {
            "HD" -> 0.55f
            "HD_PLUS" -> 0.85f
            "FHD" -> 1.00f
            "TWO_K" -> 1.15f
            else -> 0.85f
        }

        var wNatural = 0.58f + (1f - dullness) * 0.25f + (if (avgLuma in 95f..165f) 0.12f else 0f)
        var wVibrant = (0.18f + dullness * 0.58f) * profileVibrantScale
        var wGolden = (0.04f + warmMood * 0.22f + dramatic * 0.10f) * (0.75f + 0.25f * profileVibrantScale)
        var wCool = (0.06f + haze * 0.42f + (if (wbShiftR < 0.94f) 0.14f else 0f)) * (0.75f + 0.25f * profileVibrantScale)

        // Ensure natural skin/highlight headroom on bright or overexposed scenes
        if (overRatio > 0.10f) {
            wNatural += 0.25f
            wVibrant *= 0.75f
        }

        val sum = max(wNatural + wVibrant + wGolden + wCool, 1e-5f)
        return floatArrayOf(wNatural / sum, wVibrant / sum, wGolden / sum, wCool / sum)
    }

    /**
     * Pure-Kotlin trilinear lookup matching hardware GLSL `texture(sampler3D, uvw)`.
     * Used by unit tests to verify smoothness, monotonicity, and identity properties.
     */
    fun sample3dLutTrilinear(lutRgba8: ByteArray, r: Double, g: Double, b: Double): DoubleArray {
        val size = LUT_SIZE
        val maxIdx = (size - 1).toDouble()
        val rf = r.coerceIn(0.0, 1.0) * maxIdx
        val gf = g.coerceIn(0.0, 1.0) * maxIdx
        val bf = b.coerceIn(0.0, 1.0) * maxIdx

        val r0 = rf.toInt().coerceIn(0, size - 1)
        val g0 = gf.toInt().coerceIn(0, size - 1)
        val b0 = bf.toInt().coerceIn(0, size - 1)
        val r1 = min(r0 + 1, size - 1)
        val g1 = min(g0 + 1, size - 1)
        val b1 = min(b0 + 1, size - 1)

        val dr = rf - r0
        val dg = gf - g0
        val db = bf - b0

        val out = DoubleArray(3)
        for (c in 0 until 3) {
            fun v(ri: Int, gi: Int, bi: Int): Double {
                val off = ((bi * size + gi) * size + ri) * 4 + c
                return (lutRgba8[off].toInt() and 0xFF) / 255.0
            }
            val c00 = v(r0, g0, b0) * (1.0 - dr) + v(r1, g0, b0) * dr
            val c10 = v(r0, g1, b0) * (1.0 - dr) + v(r1, g1, b0) * dr
            val c01 = v(r0, g0, b1) * (1.0 - dr) + v(r1, g0, b1) * dr
            val c11 = v(r0, g1, b1) * (1.0 - dr) + v(r1, g1, b1) * dr
            val c0 = c00 * (1.0 - dg) + c10 * dg
            val c1 = c01 * (1.0 - dg) + c11 * dg
            out[c] = c0 * (1.0 - db) + c1 * db
        }
        return out
    }

    private data class LutParams(
        val sCurveAmt: Double,
        val shadowLift: Double,
        val hlRoll: Double,
        val satBoost: Double,
        val warmHi: Double,
        val coolShad: Double,
        val greenLush: Double,
        val blueClear: Double
    )

    private fun mul3Vec(m: DoubleArray, v: DoubleArray): DoubleArray = doubleArrayOf(
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2]
    )

    private fun mul3Mat(a: DoubleArray, b: DoubleArray): DoubleArray {
        val out = DoubleArray(9)
        for (r in 0 until 3) {
            for (c in 0 until 3) {
                out[r * 3 + c] =
                    a[r * 3 + 0] * b[0 * 3 + c] +
                        a[r * 3 + 1] * b[1 * 3 + c] +
                        a[r * 3 + 2] * b[2 * 3 + c]
            }
        }
        return out
    }
}

/**
 * Stateful scene-cut-gated EMA temporal smoother for color grading parameters.
 * Eliminates frame-to-frame flicker of LUT weights, white balance gains, tone scalars,
 * and chroma means within a shot while resetting cleanly on scene cuts.
 */
class ColorTemporalSmoother(
    private val alpha: Float = 0.12f
) {
    private var initialized = false
    private val smoothWeights = FloatArray(ColorGradingLutMath.BASIS_COUNT)
    var smoothGainR: Float = 1f
        private set
    var smoothGainG: Float = 1f
        private set
    var smoothGainB: Float = 1f
        private set
    var smoothMeanCr: Double = 128.0
        private set
    var smoothMeanCb: Double = 128.0
        private set

    fun updateWeightsAndWb(
        targetWeights: FloatArray,
        targetGainR: Float,
        targetGainG: Float,
        targetGainB: Float,
        isSceneCut: Boolean
    ): FloatArray {
        val a = alpha.coerceIn(0.04f, 0.50f)
        if (!initialized || isSceneCut) {
            for (i in 0 until ColorGradingLutMath.BASIS_COUNT) {
                smoothWeights[i] = targetWeights.getOrElse(i) { if (i == 0) 1f else 0f }
            }
            smoothGainR = targetGainR
            smoothGainG = targetGainG
            smoothGainB = targetGainB
            initialized = true
        } else {
            var sum = 0f
            for (i in 0 until ColorGradingLutMath.BASIS_COUNT) {
                val next = smoothWeights[i] * (1f - a) + targetWeights.getOrElse(i) { 0f } * a
                smoothWeights[i] = next
                sum += next
            }
            if (sum > 1e-5f) {
                for (i in 0 until ColorGradingLutMath.BASIS_COUNT) {
                    smoothWeights[i] /= sum
                }
            }
            smoothGainR = smoothGainR * (1f - a) + targetGainR * a
            smoothGainG = smoothGainG * (1f - a) + targetGainG * a
            smoothGainB = smoothGainB * (1f - a) + targetGainB * a
        }
        return smoothWeights.copyOf()
    }

    fun updateChromaMeans(meanCr: Double, meanCb: Double, isSceneCut: Boolean): Pair<Double, Double> {
        if (!initialized || isSceneCut) {
            smoothMeanCr = meanCr
            smoothMeanCb = meanCb
        } else {
            val a = alpha.toDouble().coerceIn(0.04, 0.35)
            smoothMeanCr = smoothMeanCr * (1.0 - a) + meanCr * a
            smoothMeanCb = smoothMeanCb * (1.0 - a) + meanCb * a
        }
        return smoothMeanCr to smoothMeanCb
    }

    fun reset() {
        initialized = false
        smoothWeights[0] = 1f
        smoothWeights[1] = 0f
        smoothWeights[2] = 0f
        smoothWeights[3] = 0f
        smoothGainR = 1f
        smoothGainG = 1f
        smoothGainB = 1f
        smoothMeanCr = 128.0
        smoothMeanCb = 128.0
    }
}

/**
 * Per-video coordinator that computes downsampled frame color stats (< 0.2ms on 48x48 proxy),
 * predicts scene-adaptive 3D LUT weights, stabilizes white balance and chroma means temporally,
 * and emits compact [ColorGradeUniforms] for the GLES 3.1 compute shader.
 */
class ColorGradingLutEngine {

    private val smoother = ColorTemporalSmoother(alpha = 0.12f)
    private var proxyMat: Mat? = null
    private var proxyBytes: ByteArray = ByteArray(48 * 48 * 3)

    fun computeFrameUniforms(
        srcBgr: Mat,
        params: AdaptiveAdjustmentParams,
        sharpness: Float,
        frameIndex: Int,
        isSceneCut: Boolean
    ): ColorGradeUniforms {
        val stats = measureProxyStats(srcBgr)
        val wbShiftR = if (stats.shadesOfGrayR > 1e-3f) stats.shadesOfGrayG / stats.shadesOfGrayR else 1f
        val wbShiftB = if (stats.shadesOfGrayB > 1e-3f) stats.shadesOfGrayG / stats.shadesOfGrayB else 1f

        val rawWeights = ColorGradingLutMath.predictBasisWeights(
            avgLuma = stats.avgLuma,
            darkRatio = stats.darkRatio,
            overRatio = stats.overRatio,
            satMean = stats.satMean,
            contrastStd = stats.contrastStd,
            wbShiftR = wbShiftR,
            wbShiftB = wbShiftB,
            profileId = params.profileId
        )

        // Blend video-level baseline WB (stable across clips) with subtle per-frame Shades-of-Gray drift correction
        val (dynGainR, dynGainB) = ColorMath.computeAutoWhiteBalanceGains(wbShiftR, wbShiftB, 0f)
        val blendedGainR = (params.wbGainR * 0.72f + dynGainR * 0.28f).coerceIn(0.86f, 1.16f)
        val blendedGainB = (params.wbGainB * 0.72f + dynGainB * 0.28f).coerceIn(0.86f, 1.16f)

        val smoothedWeights = smoother.updateWeightsAndWb(
            targetWeights = rawWeights,
            targetGainR = blendedGainR,
            targetGainG = params.wbGainG,
            targetGainB = blendedGainB,
            isSceneCut = isSceneCut
        )
        smoother.updateChromaMeans(stats.meanCr.toDouble(), stats.meanCb.toDouble(), isSceneCut)

        val cat16Matrix = ColorGradingLutMath.computeCat16WbMatrixColMajor(
            smoother.smoothGainR,
            smoother.smoothGainG,
            smoother.smoothGainB
        )

        return ColorGradeUniforms(
            wbMatrixColMajor = cat16Matrix,
            lutWeights = smoothedWeights,
            sharpness = sharpness.coerceIn(0f, 0.70f),
            contrast = params.contrastGain.coerceIn(0.95f, 1.25f),
            saturation = params.saturationGain.coerceIn(0.94f, 1.24f),
            vibrance = params.vibranceGain.coerceIn(0f, 0.70f),
            brightness = (params.brightnessShift / 255f).coerceIn(-0.08f, 0.08f),
            shadowsLift = params.shadowsLift.coerceIn(0f, 0.25f),
            brilliance = params.brillianceStrength.coerceIn(0f, 0.28f),
            blacksCrush = params.blacksCrush.coerceIn(0f, 0.16f),
            whitesGain = params.whitesGain.coerceIn(0f, 0.22f),
            highlightCompress = params.exposureHighlightCompress.coerceIn(0f, 0.36f),
            skinToneProtection = if (params.skinToneProtection) 1f else 0f,
            ditherStrength = 1.0f / 255.0f,
            frameSeed = (frameIndex % 16).toFloat()
        )
    }

    fun measureProxyStats(srcBgr: Mat): FrameColorStats {
        if (srcBgr.empty()) {
            return FrameColorStats(128f, 0.1f, 0.02f, 90f, 45f, 128f, 128f, 128f, 128f, 128f, 0f)
        }
        val proxy = proxyMat ?: Mat().also { proxyMat = it }
        Imgproc.resize(srcBgr, proxy, Size(48.0, 48.0), 0.0, 0.0, Imgproc.INTER_LINEAR)
        val count = proxy.cols() * proxy.rows()
        val needed = count * 3
        if (proxyBytes.size != needed) proxyBytes = ByteArray(needed)
        proxy.get(0, 0, proxyBytes)

        var sumY = 0.0
        var sumY2 = 0.0
        var minY = 255.0
        var sumSat = 0.0
        var sumCr = 0.0
        var sumCb = 0.0
        var darkCount = 0
        var overCount = 0
        // Shades-of-Gray Minkowski p=6 norm (fast approximation via power)
        var sogR6 = 0.0
        var sogG6 = 0.0
        var sogB6 = 0.0

        var p = 0
        for (i in 0 until count) {
            val b = (proxyBytes[p++].toInt() and 0xFF) / 255.0
            val g = (proxyBytes[p++].toInt() and 0xFF) / 255.0
            val r = (proxyBytes[p++].toInt() and 0xFF) / 255.0

            val y = (0.299 * r + 0.587 * g + 0.114 * b) * 255.0
            if (y < minY) minY = y
            sumY += y
            sumY2 += y * y
            if (y < 36.0) darkCount++
            if (y > 232.0) overCount++

            val maxC = max(r, max(g, b))
            val minC = min(r, min(g, b))
            val s = if (maxC > 1e-4) ((maxC - minC) / maxC) * 255.0 else 0.0
            sumSat += s

            val cr = (r * 255.0 - y) * 0.713 + 128.0
            val cb = (b * 255.0 - y) * 0.564 + 128.0
            sumCr += cr
            sumCb += cb

            // p=6 via cheap squaring + cubing (no Math.pow overhead!)
            val r2 = r * r; val r6 = r2 * r2 * r2
            val g2 = g * g; val g6 = g2 * g2 * g2
            val b2 = b * b; val b6 = b2 * b2 * b2
            sogR6 += r6
            sogG6 += g6
            sogB6 += b6
        }

        val inv = 1.0 / count.coerceAtLeast(1)
        val meanY = sumY * inv
        val variance = (sumY2 * inv - meanY * meanY).coerceAtLeast(0.0)
        val stdY = sqrt(variance)
        val sixth = 1.0 / 6.0

        return FrameColorStats(
            avgLuma = meanY.toFloat(),
            darkRatio = (darkCount * inv).toFloat(),
            overRatio = (overCount * inv).toFloat(),
            satMean = (sumSat * inv).toFloat(),
            contrastStd = stdY.toFloat(),
            meanCr = (sumCr * inv).toFloat(),
            meanCb = (sumCb * inv).toFloat(),
            shadesOfGrayR = ((sogR6 * inv).pow(sixth) * 255.0).toFloat(),
            shadesOfGrayG = ((sogG6 * inv).pow(sixth) * 255.0).toFloat(),
            shadesOfGrayB = ((sogB6 * inv).pow(sixth) * 255.0).toFloat(),
            minLuma = minY.toFloat()
        )
    }

    fun smoothChromaMeans(meanCr: Double, meanCb: Double, isSceneCut: Boolean): Pair<Double, Double> {
        return smoother.updateChromaMeans(meanCr, meanCb, isSceneCut)
    }

    fun reset() {
        smoother.reset()
        proxyMat?.release()
        proxyMat = null
    }
}
