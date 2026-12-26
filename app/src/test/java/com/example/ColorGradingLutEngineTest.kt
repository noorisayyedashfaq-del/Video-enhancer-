package com.example

import com.example.engine.ColorGradeUniforms
import com.example.engine.ColorGradingLutEngine
import com.example.engine.ColorGradingLutMath
import com.example.engine.ColorTemporalSmoother
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class ColorGradingLutEngineTest {

    @Test
    fun `all four basis 33x33x33 RGBA8 3D LUTs are valid, smooth, monotonic on neutral axis, and non-identity`() {
        val size = ColorGradingLutMath.LUT_SIZE
        val expectedLength = size * size * size * 4

        val luts = (0 until ColorGradingLutMath.BASIS_COUNT).map { basis ->
            ColorGradingLutMath.generateBasisLutRgba8(basis)
        }

        for ((basis, lut) in luts.withIndex()) {
            assertEquals("Basis $basis must have exact 33^3 RGBA8 length", expectedLength, lut.size)

            // Verify strict monotonicity along the neutral diagonal (0,0,0) -> (1,1,1)
            var prevLuma = -1.0
            for (i in 0 until size) {
                val x = i.toDouble() / (size - 1)
                val out = ColorGradingLutMath.sample3dLutTrilinear(lut, x, x, x)
                for (c in out) {
                    assertTrue("LUT output must be finite in [0,1]", c.isFinite() && c in 0.0..1.0)
                }
                val luma = 0.299 * out[0] + 0.587 * out[1] + 0.114 * out[2]
                assertTrue(
                    "Basis $basis neutral luma must be monotonic at step $i: prev=$prevLuma curr=$luma",
                    luma + 1e-4 >= prevLuma
                )
                prevLuma = luma
            }

            // Verify black/white anchors remain clean
            val black = ColorGradingLutMath.sample3dLutTrilinear(lut, 0.0, 0.0, 0.0)
            val white = ColorGradingLutMath.sample3dLutTrilinear(lut, 1.0, 1.0, 1.0)
            assertTrue("Basis $basis black anchor should stay near 0", black.all { it <= 0.03 })
            assertTrue("Basis $basis white anchor should stay near 1", white.all { it >= 0.97 })

            // Verify bounded step size between adjacent grid points (no banding cliffs)
            var maxChannelStep = 0.0
            for (bi in 0 until size step 2) {
                for (gi in 0 until size step 2) {
                    for (ri in 0 until size - 1) {
                        val o0 = ((bi * size + gi) * size + ri) * 4
                        val o1 = ((bi * size + gi) * size + (ri + 1)) * 4
                        for (c in 0 until 3) {
                            val v0 = (lut[o0 + c].toInt() and 0xFF) / 255.0
                            val v1 = (lut[o1 + c].toInt() and 0xFF) / 255.0
                            maxChannelStep = maxOf(maxChannelStep, abs(v1 - v0))
                        }
                    }
                }
            }
            assertTrue(
                "Basis $basis max adjacent grid step should remain smooth (<= 0.12), got $maxChannelStep",
                maxChannelStep <= 0.12
            )
        }

        // Verify Vibrant, Golden, and Cool Crisp apply distinct enrichment vs identity
        val sky = doubleArrayOf(0.28, 0.52, 0.80)
        val vibrantSky = ColorGradingLutMath.sample3dLutTrilinear(luts[ColorGradingLutMath.BASIS_VIBRANT], sky[0], sky[1], sky[2])
        val vibrantDiff = abs(vibrantSky[0] - sky[0]) + abs(vibrantSky[1] - sky[1]) + abs(vibrantSky[2] - sky[2])
        assertTrue("Vibrant LUT must enrich muted sky color", vibrantDiff > 0.02)

        val warmHi = doubleArrayOf(0.75, 0.72, 0.68)
        val goldenOut = ColorGradingLutMath.sample3dLutTrilinear(luts[ColorGradingLutMath.BASIS_GOLDEN], warmHi[0], warmHi[1], warmHi[2])
        val coolOut = ColorGradingLutMath.sample3dLutTrilinear(luts[ColorGradingLutMath.BASIS_COOL_CRISP], warmHi[0], warmHi[1], warmHi[2])
        assertTrue(
            "Golden basis should produce warmer R-B balance than Cool Crisp in highlights",
            (goldenOut[0] - goldenOut[2]) > (coolOut[0] - coolOut[2])
        )
    }

    @Test
    fun `predictBasisWeights stays normalized and adapts to dull, hazy, and overexposed scenes`() {
        val balanced = ColorGradingLutMath.predictBasisWeights(
            avgLuma = 128f, darkRatio = 0.05f, overRatio = 0.01f,
            satMean = 100f, contrastStd = 55f, wbShiftR = 1.0f, wbShiftB = 1.0f, profileId = "FHD"
        )
        val dull = ColorGradingLutMath.predictBasisWeights(
            avgLuma = 125f, darkRatio = 0.05f, overRatio = 0.01f,
            satMean = 35f, contrastStd = 55f, wbShiftR = 1.0f, wbShiftB = 1.0f, profileId = "FHD"
        )
        val hazy = ColorGradingLutMath.predictBasisWeights(
            avgLuma = 135f, darkRatio = 0.02f, overRatio = 0.01f,
            satMean = 75f, contrastStd = 18f, wbShiftR = 1.0f, wbShiftB = 1.0f, profileId = "FHD"
        )
        val overexposed = ColorGradingLutMath.predictBasisWeights(
            avgLuma = 195f, darkRatio = 0.01f, overRatio = 0.25f,
            satMean = 60f, contrastStd = 45f, wbShiftR = 1.0f, wbShiftB = 1.0f, profileId = "FHD"
        )

        for (w in listOf(balanced, dull, hazy, overexposed)) {
            assertEquals(ColorGradingLutMath.BASIS_COUNT, w.size)
            assertTrue("All LUT weights must be finite and non-negative", w.all { it.isFinite() && it >= 0f })
            assertEquals("LUT weights must sum to 1.0", 1.0f, w.sum(), 1e-4f)
        }

        assertTrue(
            "Dull scene must shift weight toward BASIS_VIBRANT",
            dull[ColorGradingLutMath.BASIS_VIBRANT] > balanced[ColorGradingLutMath.BASIS_VIBRANT]
        )
        assertTrue(
            "Hazy scene must shift weight toward BASIS_COOL_CRISP",
            hazy[ColorGradingLutMath.BASIS_COOL_CRISP] > balanced[ColorGradingLutMath.BASIS_COOL_CRISP]
        )
        assertTrue(
            "Overexposed scene must preserve higher BASIS_NATURAL headroom than dull scene",
            overexposed[ColorGradingLutMath.BASIS_NATURAL] > dull[ColorGradingLutMath.BASIS_NATURAL]
        )
    }

    @Test
    fun `CAT16 white balance matrix is identity at neutral and compensates warm casts cleanly`() {
        val identity = ColorGradingLutMath.computeCat16WbMatrixColMajor(1.0f, 1.0f, 1.0f)
        assertArrayEquals(ColorGradeUniforms.IDENTITY_MAT3, identity, 1e-5f)

        // Warm illuminant cast requires lower R gain and higher B gain to neutralize
        val warmFix = ColorGradingLutMath.computeCat16WbMatrixColMajor(0.90f, 1.0f, 1.12f)
        assertEquals(9, warmFix.size)
        assertTrue("All CAT16 entries must be finite", warmFix.all { it.isFinite() })

        // Multiply column-major mat3 * neutral linear gray (0.5, 0.5, 0.5)
        val x = 0.5f
        val rOut = warmFix[0] * x + warmFix[3] * x + warmFix[6] * x
        val bOut = warmFix[2] * x + warmFix[5] * x + warmFix[8] * x
        assertTrue("Warm-cast compensation must boost blue relative to red (rOut=$rOut, bOut=$bOut)", bOut > rOut)
    }

    @Test
    fun `temporal smoother dampens frame-to-frame jitter and snaps immediately on scene cut`() {
        val smoother = ColorTemporalSmoother(alpha = 0.12f)
        val wShotA = floatArrayOf(0.8f, 0.1f, 0.05f, 0.05f)
        val wJitter = floatArrayOf(0.2f, 0.6f, 0.1f, 0.1f)
        val wShotB = floatArrayOf(0.1f, 0.1f, 0.7f, 0.1f)

        val f0 = smoother.updateWeightsAndWb(wShotA, 1.0f, 1.0f, 1.0f, isSceneCut = false)
        assertArrayEquals(wShotA, f0, 1e-5f)

        // Within same shot, output should move smoothly between f0 and wJitter
        val f1 = smoother.updateWeightsAndWb(wJitter, 0.90f, 1.0f, 1.10f, isSceneCut = false)
        assertEquals(1.0f, f1.sum(), 1e-4f)
        assertTrue("Weight[0] must dampen smoothly", f1[0] > wJitter[0] && f1[0] < wShotA[0])
        assertTrue("WB R must dampen smoothly", smoother.smoothGainR < 1.0f && smoother.smoothGainR > 0.90f)
        assertTrue("WB B must dampen smoothly", smoother.smoothGainB > 1.0f && smoother.smoothGainB < 1.10f)

        val (cr1, cb1) = smoother.updateChromaMeans(140.0, 118.0, isSceneCut = false)
        assertTrue("Chroma Cr mean must dampen within shot", cr1 > 128.0 && cr1 < 140.0)
        assertTrue("Chroma Cb mean must dampen within shot", cb1 < 128.0 && cb1 > 118.0)

        // Scene cut must snap immediately without bleeding old shot colors into new shot
        val fCut = smoother.updateWeightsAndWb(wShotB, 1.08f, 1.0f, 0.94f, isSceneCut = true)
        assertArrayEquals(wShotB, fCut, 1e-5f)
        assertEquals(1.08f, smoother.smoothGainR, 1e-5f)
        assertEquals(0.94f, smoother.smoothGainB, 1e-5f)
        val (crCut, cbCut) = smoother.updateChromaMeans(122.0, 134.0, isSceneCut = true)
        assertEquals(122.0, crCut, 1e-5)
        assertEquals(134.0, cbCut, 1e-5)
    }

    @Test
    fun `skinNonMaskWeightContinuous shields skin tones smoothly with no binary boundary seam`() {
        // Representative warm midtone skin RGB
        val skinWeight = ColorGradingLutMath.skinNonMaskWeightContinuous(0.78, 0.56, 0.44)
        // Representative blue sky and green foliage RGB
        val skyWeight = ColorGradingLutMath.skinNonMaskWeightContinuous(0.24, 0.54, 0.88)
        val foliageWeight = ColorGradingLutMath.skinNonMaskWeightContinuous(0.18, 0.62, 0.24)

        assertTrue("Skin tone must be strongly shielded (<= 0.45), got $skinWeight", skinWeight <= 0.45f)
        assertTrue("Blue sky must pass through (>= 0.90), got $skyWeight", skyWeight >= 0.90f)
        assertTrue("Green foliage must pass through (>= 0.90), got $foliageWeight", foliageWeight >= 0.90f)

        // Sweep continuously from skin locus toward neutral gray and confirm no sharp binary jump
        var prev = skinWeight
        for (step in 1..40) {
            val t = step / 40.0
            val r = 0.78 * (1.0 - t) + 0.50 * t
            val g = 0.56 * (1.0 - t) + 0.50 * t
            val b = 0.44 * (1.0 - t) + 0.50 * t
            val w = ColorGradingLutMath.skinNonMaskWeightContinuous(r, g, b)
            assertTrue("Skin transition must stay in [0.28, 1.0]", w in 0.28f..1.0f)
            assertTrue("Skin transition must be smooth without step seam (delta=${abs(w - prev)})", abs(w - prev) <= 0.12f)
            prev = w
        }
    }

    @Test
    fun `ColorGradingLutEngine initializes and resets cleanly offline with zero external dependencies`() {
        val engine = ColorGradingLutEngine()
        val (cr, cb) = engine.smoothChromaMeans(132.0, 124.0, isSceneCut = false)
        assertEquals(132.0, cr, 1e-5)
        assertEquals(124.0, cb, 1e-5)
        engine.reset()
        val (crAfter, cbAfter) = engine.smoothChromaMeans(120.0, 136.0, isSceneCut = false)
        assertEquals(120.0, crAfter, 1e-5)
        assertEquals(136.0, cbAfter, 1e-5)
    }
}
