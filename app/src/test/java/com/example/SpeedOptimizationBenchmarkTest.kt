package com.example

import com.example.engine.ColorTemporalSmoother
import com.example.engine.DnCnnResidualMath
import com.example.engine.GlesGpuImageProcessor
import com.example.engine.SpeedBudgetGovernor
import com.example.engine.SpeedExecutionTier
import com.example.model.EnhancementMode
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Locale
import kotlin.math.abs

class SpeedOptimizationBenchmarkTest {

    @Test
    fun adaptiveDnCnnWorkingSize_selectsExpectedGridAndFlopsSavings() {
        val fastHw = DnCnnResidualMath.chooseOptimalWorkingSize(measured256EqMs = 18L, isHardwareAccelerated = true)
        val fastCpu = DnCnnResidualMath.chooseOptimalWorkingSize(measured256EqMs = 18L, isHardwareAccelerated = false)
        val mid = DnCnnResidualMath.chooseOptimalWorkingSize(measured256EqMs = 55L, isHardwareAccelerated = false)
        val standardCpu = DnCnnResidualMath.chooseOptimalWorkingSize(measured256EqMs = 140L, isHardwareAccelerated = false)
        val slowCpu = DnCnnResidualMath.chooseOptimalWorkingSize(measured256EqMs = 450L, isHardwareAccelerated = false)

        assertEquals(256, fastHw)
        assertEquals(160, fastCpu)
        assertEquals(160, mid)
        assertEquals(128, standardCpu)
        assertEquals(96, slowCpu)

        val r256 = DnCnnResidualMath.computeFlopsReductionVs256(256)
        val r160 = DnCnnResidualMath.computeFlopsReductionVs256(160)
        val r128 = DnCnnResidualMath.computeFlopsReductionVs256(128)
        val r96 = DnCnnResidualMath.computeFlopsReductionVs256(96)

        assertTrue("256px baseline should be 1.0x", abs(r256 - 1.0) < 0.01)
        assertTrue("160px should be 2.56x lighter", abs(r160 - 2.56) < 0.01)
        assertTrue("128px should be 4.00x lighter", abs(r128 - 4.00) < 0.01)
        assertTrue("96px should be ~7.11x lighter", abs(r96 - 7.111) < 0.02)

        // Exact MACs/FLOPs count for 17-layer 64ch DnCNN (1x64 + 15x64x64 + 64x1, 3x3 kernels = 555,264 conv weights * 2)
        val paramsConv = (1L * 64L + 15L * 64L * 64L + 64L * 1L) * 9L
        fun gflops(side: Int): Double = (2.0 * paramsConv * side.toDouble() * side.toDouble()) / 1e9
        println(
            String.format(
                Locale.US,
                "[SPEED_OPT_FLOPS] 256px=%.2fGFLOP/f (1.00x) | 160px=%.2fGFLOP/f (%.2fx lighter) | 128px=%.2fGFLOP/f (%.2fx lighter) | 96px=%.2fGFLOP/f (%.2fx lighter)",
                gflops(256), gflops(160), r160, gflops(128), r128, gflops(96), r96
            )
        )
    }

    @Test
    fun speedBudgetGovernor_prevents2xFrameExplosionOnNonFastDevices_andKeepsDnCnn100Percent() {
        val fastGov = SpeedBudgetGovernor(
            mode = EnhancementMode.HD,
            durationMs = 30_000L,
            estimatedFrames = 720,
            presetTileSize = 256,
            presetTilesCap = 1,
            measuredSrTileMs = 15L,
            deviceCapacityScore = 90,
            measuredDnCnnMs = 8L
        )
        assertEquals(SpeedExecutionTier.FULL_NEURAL_PER_FRAME, fastGov.activeTier)
        assertTrue(fastGov.allowInterpolationByBaseline())

        val midSingleGov = SpeedBudgetGovernor(
            mode = EnhancementMode.HD,
            durationMs = 30_000L,
            estimatedFrames = 720,
            presetTileSize = 256,
            presetTilesCap = 2,
            measuredSrTileMs = 45L,
            deviceCapacityScore = 55,
            measuredDnCnnMs = 25L
        )
        assertEquals(SpeedExecutionTier.SINGLE_TILE_NEURAL, midSingleGov.activeTier)
        assertFalse("SINGLE_TILE_NEURAL must not double frame count via 2x interpolation", midSingleGov.allowInterpolationByBaseline())

        val hybridGov = SpeedBudgetGovernor(
            mode = EnhancementMode.HD,
            durationMs = 30_000L,
            estimatedFrames = 720,
            presetTileSize = 256,
            presetTilesCap = 2,
            measuredSrTileMs = 320L,
            deviceCapacityScore = 40,
            measuredDnCnnMs = 45L
        )
        assertEquals(SpeedExecutionTier.KEYFRAME_NEURAL_HYBRID, hybridGov.activeTier)
        assertFalse("KEYFRAME_NEURAL_HYBRID must not double frame count via 2x interpolation", hybridGov.allowInterpolationByBaseline())

        val slowGov = SpeedBudgetGovernor(
            mode = EnhancementMode.HD,
            durationMs = 30_000L,
            estimatedFrames = 720,
            presetTileSize = 256,
            presetTilesCap = 2,
            measuredSrTileMs = 1_800L,
            deviceCapacityScore = 25,
            measuredDnCnnMs = 95L
        )
        assertEquals(SpeedExecutionTier.GPU_SHADER_FAST_PASS, slowGov.activeTier)
        assertFalse("GPU_SHADER_FAST_PASS must not double frame count via 2x interpolation", slowGov.allowInterpolationByBaseline())

        // Verify DnCNN remains enabled on 100% of frames across EVERY tier
        for (gov in listOf(fastGov, midSingleGov, hybridGov, slowGov)) {
            for (f in 0 until 60) {
                val decision = gov.decisionForFrame(frameIndex = f, isSceneCut = (f == 0), forceLightweight = false)
                assertTrue("DnCNN must stay active on frame $f for ${gov.activeTier}", decision.allowDnCnn)
            }
        }
    }

    @Test
    fun glesFastReadbackThreshold_isBoundedReasonably() {
        assertTrue(GlesGpuImageProcessor.MAX_FAST_640x360_MS in 15L..60L)
    }

    @Test
    fun jvmMicrobenchmark_q4ResidualGridScaling_andColorTemporalSmoother() {
        fun benchGrid(side: Int): Double {
            val n = side * side
            val orig = FloatArray(n) { ((it * 37) % 256) / 255f }
            val den = FloatArray(n) { (orig[it] + 0.02f).coerceIn(0f, 1f) }
            val q4 = ShortArray(n)
            val srcY = ByteArray(n) { (orig[it] * 255f).toInt().toByte() }
            val dstY = ByteArray(n)
            // Warmup
            repeat(5) {
                DnCnnResidualMath.quantizeResidualToQ4(orig, den, 0.55f, q4)
                DnCnnResidualMath.applyQ4ResidualAndEdgeGatedSmooth(srcY, side, side, q4, 0.55f, dstY)
            }
            val iters = 40
            val t0 = System.nanoTime()
            repeat(iters) {
                DnCnnResidualMath.quantizeResidualToQ4(orig, den, 0.55f, q4)
                DnCnnResidualMath.applyQ4ResidualAndEdgeGatedSmooth(srcY, side, side, q4, 0.55f, dstY)
            }
            return (System.nanoTime() - t0) / (iters * 1_000_000.0)
        }

        val ms256 = benchGrid(256)
        val ms160 = benchGrid(160)
        val ms128 = benchGrid(128)
        val ms96 = benchGrid(96)

        val smoother = ColorTemporalSmoother(alpha = 0.12f)
        val wTarget = floatArrayOf(0.25f, 0.45f, 0.20f, 0.10f)
        val ts0 = System.nanoTime()
        for (f in 0 until 1800) {
            smoother.updateWeightsAndWb(wTarget, 1.03f, 1.0f, 0.97f, isSceneCut = (f == 0))
            smoother.updateChromaMeans(130.0, 126.0, isSceneCut = (f == 0))
        }
        val smooth1800Ms = (System.nanoTime() - ts0) / 1_000_000.0

        println(
            String.format(
                Locale.US,
                "[SPEED_OPT_BENCHMARK] q4_grid_ms: 256px=%.3fms | 160px=%.3fms (%.2fx) | 128px=%.3fms (%.2fx) | 96px=%.3fms (%.2fx) | colorSmoother_1800f=%.2fms",
                ms256,
                ms160, ms256 / ms160.coerceAtLeast(0.001),
                ms128, ms256 / ms128.coerceAtLeast(0.001),
                ms96, ms256 / ms96.coerceAtLeast(0.001),
                smooth1800Ms
            )
        )
        assertTrue("128px grid must execute faster than 256px grid", ms128 < ms256)
        assertTrue("96px grid must execute faster than 256px grid", ms96 < ms256)
        assertTrue("1800-frame temporal smoothing should complete quickly", smooth1800Ms < 200.0)
    }
}
