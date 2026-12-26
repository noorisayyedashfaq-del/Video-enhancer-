package com.example.engine

import android.content.Context
import android.graphics.Bitmap
import com.example.model.AdaptiveAdjustmentParams
import com.example.model.DeviceCapabilities
import com.example.model.OutputDimensions
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.CLAHE
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.roundToInt

data class FrameProcessResult(
    val usedAiDenoise: Boolean = false,
    val dncnnInferenceMs: Long = 0L,
    val usedAsyncDnCnnPrefetch: Boolean = false,
    val lightweightFallbackTriggered: Boolean = false,
    val fallbackReason: String? = null,
    val activeAccelerationLabel: String = "",
    val staticTilesReused: Int = 0,
    val usedDuplicateFrameReuse: Boolean = false,
    val colorEnhanced: Boolean = true
)

class OpenCvFrameProcessor(
    private val context: Context,
    private val onnxEngine: OnnxAiInferenceEngine
) {
    private var openCvInitialized = false

    // Dedicated Color & Smoothness sub-engines
    val colorEngine: ColorEnhancementEngine = ColorEnhancementEngine()
    val colorLutEngine: ColorGradingLutEngine = ColorGradingLutEngine()
    val motionEngine: MotionSmoothnessEngine = MotionSmoothnessEngine()

    // Duplicate-frame & scene-cut detector (48x48 thumbnail MAD)
    private val frameMotionProbe = StaticTileReuseCache()
    private var consecutiveDuplicateReuses: Int = 0

    // Persistent temporal & reusable scratch Mats (eliminates per-frame native heap churn)
    private var workMatScratch: Mat? = null
    private var prevTemporalFrame: Mat? = null
    private var prevLumaMean: Double? = null
    private var reusableRgbaMat: Mat? = null
    private var ycrcbScratch: Mat? = null
    private var chromaSmallA: Mat? = null
    private var chromaSmallB: Mat? = null
    private var lumaSmallScratch: Mat? = null
    private var lumaSmallClahe: Mat? = null
    private var lumaUpScratch: Mat? = null
    private var diffScratch: Mat? = null
    private var grayDiffScratch: Mat? = null
    private var staticMaskScratch: Mat? = null
    private var blendScratch: Mat? = null
    private var blurScratch: Mat? = null
    private var cachedClahe: CLAHE? = null
    private var cachedClaheClip: Double = -1.0
    private var alignedScratch: Mat? = null
    private var toneLutMat: Mat? = null
    private var cachedLutKey: String = ""

    val isOpenCvReady: Boolean get() = openCvInitialized

    @Synchronized
    fun ensureInitialized(): Boolean {
        if (!openCvInitialized) {
            openCvInitialized = try {
                OpenCVLoader.initLocal()
            } catch (_: Throwable) {
                false
            }
        }
        return openCvInitialized
    }

    fun resetTemporalState() {
        frameMotionProbe.reset()
        consecutiveDuplicateReuses = 0
        workMatScratch?.release(); workMatScratch = null
        prevTemporalFrame?.release(); prevTemporalFrame = null
        prevLumaMean = null
        reusableRgbaMat?.release(); reusableRgbaMat = null
        ycrcbScratch?.release(); ycrcbScratch = null
        chromaSmallA?.release(); chromaSmallA = null
        chromaSmallB?.release(); chromaSmallB = null
        lumaSmallScratch?.release(); lumaSmallScratch = null
        lumaSmallClahe?.release(); lumaSmallClahe = null
        lumaUpScratch?.release(); lumaUpScratch = null
        diffScratch?.release(); diffScratch = null
        grayDiffScratch?.release(); grayDiffScratch = null
        staticMaskScratch?.release(); staticMaskScratch = null
        blendScratch?.release(); blendScratch = null
        blurScratch?.release(); blurScratch = null
        cachedClahe = null
        cachedClaheClip = -1.0
        alignedScratch?.release(); alignedScratch = null
        toneLutMat?.release(); toneLutMat = null
        cachedLutKey = ""
        colorEngine.release()
        colorLutEngine.reset()
        motionEngine.release()
    }

    /**
     * Speed-first adaptive enhancement pipeline per frame:
     * 0. Scene-cut detector (48x48 thumbnail MAD)
     * 1. Gated temporal motion-masked denoise (full neural mode only)
     * 2. Fast YCrCb luma mastering (mandatory per-frame DnCNN + edge-preserving chroma denoise)
     * 3. Budget-governed Real-ESRGAN x4v3 (1-4 tiles) OR fast bicubic resize
     * 4. Unified single-pass GLES 3.1 compute shader (CAT16 WB + 4-basis 33^3 3D LUT + skin shield + IGN dither)
     */
    fun processFrame(
        srcBgr: Mat,
        outDims: OutputDimensions,
        params: AdaptiveAdjustmentParams,
        capabilities: DeviceCapabilities,
        reusableOutBitmap: Bitmap,
        estimatedTotalFrames: Int,
        forceLightweightFallback: Boolean,
        tileSizeOverride: Int? = null,
        frameIndex: Int = 0,
        logger: EngineDiagnosticsLogger? = null,
        isCancelled: () -> Boolean,
        onUpscaleTileProgress: (done: Int, total: Int, tileSize: Int) -> Unit = { _, _, _ -> },
        speedDecision: FrameSpeedDecision? = null,
        modeBudgetFrameMs: Long = AiSpeedPolicy.MAX_ACCEPTABLE_AI_FRAME_MS,
        prefetchedDnCnnToken: OnnxAiInferenceEngine.DnCnnPrefetchToken? = null,
        onDnCnnStageComplete: () -> Unit = {}
    ): FrameProcessResult {
        val fastGpuMode = forceLightweightFallback ||
            (speedDecision?.fastGpuMode == true) ||
            (speedDecision != null && !speedDecision.runNeuralSrNow)
        val runHeavyCpuPreFilters = !fastGpuMode &&
            (speedDecision == null || (speedDecision.tier == SpeedExecutionTier.FULL_NEURAL_PER_FRAME && modeBudgetFrameMs >= 160L))

        var usedFallback = forceLightweightFallback || fastGpuMode
        var fallbackReason: String? = null
        var accelLabel = if (fastGpuMode && onnxEngine.isGlesGpuReady) "GLES 3.1 GPU Fast" else onnxEngine.providerLabel
        var usedAiDenoise = false
        var usedAsyncDnCnnHit = false
        var dncnnMs = 0L
        var staticTilesReused = 0

        // 0. Measure thumbnail frame MAD for scene-cut gating.
        // Duplicate-frame whole-frame reuse is disabled so DnCNN processes 100% of frames independently (zero skipping).
        val (_, frameMad) = frameMotionProbe.computeFrameThumbnailAndMad(srcBgr)
        consecutiveDuplicateReuses = 0
        val isSceneCut = frameIndex == 0 || frameMad >= TemporalReusePolicy.SCENE_CUT_MAD_THRESHOLD

        val workScratch = workMatScratch ?: Mat().also { workMatScratch = it }
        srcBgr.copyTo(workScratch)
        var activeMat = workScratch
        var ownedAiMat: Mat? = null

        val shouldRunNeuralSr = !fastGpuMode &&
            outDims.needsAiSuperResolution &&
            outDims.tilesPerFrame > 0 &&
            outDims.aiTileSize > 0 &&
            (speedDecision?.runNeuralSrNow ?: true)
        val useSinglePassGpuColorShader = onnxEngine.isGlesGpuReady
        val proxyStats = if (runHeavyCpuPreFilters) colorLutEngine.measureProxyStats(activeMat) else null

        try {
            // 1. Single merged motion-masked temporal micro-jitter + denoise pass (eliminates duplicate full-frame absdiff/blend)
            val wantJitter = params.enableSmoothness && params.motionSmoothStrength >= 0.05f
            val wantTemporalDenoise = runHeavyCpuPreFilters && params.denoiseStrength >= 0.45f
            if (wantJitter || wantTemporalDenoise) {
                val jitterAlpha = if (wantJitter) (params.motionSmoothStrength.toDouble() * 0.24).coerceIn(0.05, 0.20) else 0.0
                val denoiseAlpha = if (wantTemporalDenoise) (0.06 + params.denoiseStrength * 0.12).coerceIn(0.06, 0.18) else 0.0
                val combinedAlpha = maxOf(jitterAlpha, denoiseAlpha)
                val diffThreshold = if (wantTemporalDenoise) 13.0 else 9.0
                applyMergedTemporalStabilizeAndDenoise(activeMat, combinedAlpha, diffThreshold, isSceneCut)
            }

            // 2. Single-Pass Fused YCrCb Mastering: White Balance + Mandatory Every-Frame DnCNN (Y) + Tone LUT (Y) + Skin-Protected Vibrance (Cr/Cb)
            val allowDnCnnNow = params.useAiDenoise && onnxEngine.isDncnnReady && (speedDecision?.allowDnCnn ?: true)
            if (!useSinglePassGpuColorShader) {
                colorEngine.applyWhiteBalanceBgr(activeMat, params)
            }
            val ycrcbOutcome = applyFusedYCrCbMastering(
                bgr = activeMat,
                params = params,
                proxyStats = proxyStats,
                isSceneCut = isSceneCut,
                allowDnCnn = allowDnCnnNow,
                runHeavyFilters = runHeavyCpuPreFilters,
                skipToneLutForGpuShader = useSinglePassGpuColorShader,
                applyChromaInPass = !useSinglePassGpuColorShader,
                frameIndex = frameIndex,
                prefetchedDnCnnToken = prefetchedDnCnnToken,
                onDnCnnStageComplete = onDnCnnStageComplete,
                logger = logger
            )
            usedAiDenoise = ycrcbOutcome.appliedDnCnn
            dncnnMs = ycrcbOutcome.dncnnMs
            usedAsyncDnCnnHit = ycrcbOutcome.usedAsyncPrefetchHit

            // 3. Real-ESRGAN x4v3 Neural SR (with Frequency-Aware Detail Fusion + Deblur) vs Ultra-Fast Resize
            if (shouldRunNeuralSr) {
                val tAi0 = System.currentTimeMillis()
                val activeTileSize = speedDecision?.tileSizeForFrame ?: tileSizeOverride ?: outDims.aiTileSize
                val activeTilesCap = (speedDecision?.maxTilesForFrame ?: outDims.tilesPerFrame).coerceIn(1, 4)
                val outcome = onnxEngine.enhanceBgrWithPresetTiles(
                    srcBgr = activeMat,
                    outW = outDims.width,
                    outH = outDims.height,
                    tileSize = activeTileSize,
                    targetTilesPerFrame = activeTilesCap,
                    estimatedTotalFrames = estimatedTotalFrames,
                    forceLightweightFallback = forceLightweightFallback,
                    aiStrength = params.aiStrength,
                    detailRecovery = params.detailRecovery,
                    deblurStrength = params.deblurStrength,
                    aiSharpening = params.aiSharpening,
                    fallbackSharpnessBoost = params.sharpnessAmount,
                    isSceneCut = isSceneCut,
                    modeBudgetFrameMs = modeBudgetFrameMs,
                    skipPostSharpen = useSinglePassGpuColorShader,
                    isCancelled = isCancelled,
                    logger = logger,
                    onTileProgress = onUpscaleTileProgress
                )
                logger?.aiInferenceMs?.addAndGet(System.currentTimeMillis() - tAi0)
                staticTilesReused = outcome.staticTilesReused
                usedFallback = outcome.usedLightweightFallback
                fallbackReason = outcome.fallbackReason
                accelLabel = outcome.activeAccelerationLabel
                ownedAiMat = outcome.outputBgr
                activeMat = ownedAiMat
            } else {
                if (activeMat.cols() != outDims.width || activeMat.rows() != outDims.height) {
                    val aligned = alignedScratch ?: Mat().also { alignedScratch = it }
                    Imgproc.resize(
                        activeMat,
                        aligned,
                        Size(outDims.width.toDouble(), outDims.height.toDouble()),
                        0.0,
                        0.0,
                        Imgproc.INTER_CUBIC
                    )
                    activeMat = aligned
                }
                if (!useSinglePassGpuColorShader && (params.sharpnessAmount > 0.03f || params.deblurStrength > 0.1f)) {
                    val totalSharp = (params.sharpnessAmount + params.edgeEnhancementAmount * 0.35f + params.deblurStrength * 0.22f)
                        .coerceIn(0.08f, 0.48f)
                    applyFastUnsharpMask(activeMat, totalSharp, params.edgeEnhancementAmount)
                }
            }

            // Ensure exact target output resolution
            if (activeMat.cols() != outDims.width || activeMat.rows() != outDims.height) {
                val aligned = alignedScratch ?: Mat().also { alignedScratch = it }
                Imgproc.resize(
                    activeMat,
                    aligned,
                    Size(outDims.width.toDouble(), outDims.height.toDouble()),
                    0.0,
                    0.0,
                    Imgproc.INTER_CUBIC
                )
                activeMat = aligned
            }

            // Zero-copy single-pass GPU compute shader (CAT16 WB + 4-basis 33^3 3D LUT + skin shield + IGN dither)
            var wroteToBitmap = false
            if (useSinglePassGpuColorShader) {
                val sharpness = if (shouldRunNeuralSr) {
                    (params.sharpnessAmount * 0.30f + params.edgeEnhancementAmount * 0.25f).coerceIn(0.05f, 0.28f)
                } else {
                    (params.sharpnessAmount + params.edgeEnhancementAmount * 0.35f + params.deblurStrength * 0.25f)
                        .coerceIn(0.12f, 0.65f)
                }
                val gradeUniforms = colorLutEngine.computeFrameUniforms(
                    srcBgr = activeMat,
                    params = params,
                    sharpness = sharpness,
                    frameIndex = frameIndex,
                    isSceneCut = isSceneCut
                )
                val w = activeMat.cols()
                val h = activeMat.rows()
                val inGpuRgba = onnxEngine.gpuProcessor.getReusableInputRgbaMat(w, h)
                if (inGpuRgba != null) {
                    Imgproc.cvtColor(activeMat, inGpuRgba, Imgproc.COLOR_BGR2RGBA)
                    wroteToBitmap = onnxEngine.gpuProcessor.enhanceBoundInputToBitmap(
                        w = w,
                        h = h,
                        outBitmap = reusableOutBitmap,
                        gradeUniforms = gradeUniforms
                    )
                }
                if (!wroteToBitmap) {
                    // CPU safety fallback if GLES failed mid-frame
                    colorEngine.applyFastColorEnhancementBgr(activeMat, params, applyToneLut = true)
                    applyFastUnsharpMask(activeMat, sharpness, params.edgeEnhancementAmount)
                }
            }

            if (!wroteToBitmap) {
                val rgbaMat = reusableRgbaMat?.takeIf { it.cols() == activeMat.cols() && it.rows() == activeMat.rows() }
                    ?: Mat(activeMat.rows(), activeMat.cols(), CvType.CV_8UC4).also {
                        reusableRgbaMat?.release()
                        reusableRgbaMat = it
                    }
                Imgproc.cvtColor(activeMat, rgbaMat, Imgproc.COLOR_BGR2RGBA)
                Utils.matToBitmap(rgbaMat, reusableOutBitmap)
            }
        } finally {
            ownedAiMat?.release()
        }

        return FrameProcessResult(
            usedAiDenoise = usedAiDenoise,
            dncnnInferenceMs = dncnnMs,
            usedAsyncDnCnnPrefetch = usedAsyncDnCnnHit,
            lightweightFallbackTriggered = usedFallback,
            fallbackReason = fallbackReason,
            activeAccelerationLabel = accelLabel,
            staticTilesReused = staticTilesReused,
            usedDuplicateFrameReuse = false,
            colorEnhanced = true
        )
    }

    private fun applyMergedTemporalStabilizeAndDenoise(
        bgr: Mat,
        alpha: Double,
        diffThreshold: Double,
        isSceneCut: Boolean
    ) {
        val prev = prevTemporalFrame
        if (isSceneCut || prev == null || prev.cols() != bgr.cols() || prev.rows() != bgr.rows()) {
            prevTemporalFrame?.release()
            prevTemporalFrame = bgr.clone()
            return
        }

        val diff = diffScratch ?: Mat().also { diffScratch = it }
        val grayDiff = grayDiffScratch ?: Mat().also { grayDiffScratch = it }
        val staticMask = staticMaskScratch ?: Mat().also { staticMaskScratch = it }
        val blended = blendScratch ?: Mat().also { blendScratch = it }

        Core.absdiff(bgr, prev, diff)
        Imgproc.cvtColor(diff, grayDiff, Imgproc.COLOR_BGR2GRAY)
        Imgproc.threshold(grayDiff, staticMask, diffThreshold, 255.0, Imgproc.THRESH_BINARY_INV)
        Core.addWeighted(bgr, 1.0 - alpha, prev, alpha, 0.0, blended)
        blended.copyTo(bgr, staticMask)
        bgr.copyTo(prev)
    }

    private data class FusedYCrCbOutcome(
        val appliedDnCnn: Boolean,
        val dncnnMs: Long,
        val usedAsyncPrefetchHit: Boolean
    )

    private fun applyFusedYCrCbMastering(
        bgr: Mat,
        params: AdaptiveAdjustmentParams,
        proxyStats: FrameColorStats?,
        isSceneCut: Boolean,
        allowDnCnn: Boolean,
        runHeavyFilters: Boolean,
        skipToneLutForGpuShader: Boolean,
        applyChromaInPass: Boolean,
        frameIndex: Int,
        prefetchedDnCnnToken: OnnxAiInferenceEngine.DnCnnPrefetchToken?,
        onDnCnnStageComplete: () -> Unit,
        logger: EngineDiagnosticsLogger?
    ): FusedYCrCbOutcome {
        val needDnCnn = allowDnCnn && params.useAiDenoise && onnxEngine.isDncnnReady
        val needChroma = applyChromaInPass && (params.vibranceGain > 0.015f || abs(params.saturationGain - 1f) > 0.01f)
        val needToneLut = !skipToneLutForGpuShader && (
            abs(params.brightnessShift) >= 0.4f ||
                abs(params.contrastGain - 1f) >= 0.01f ||
                abs(params.gamma - 1f) >= 0.01f ||
                params.shadowsLift >= 0.01f ||
                params.blacksCrush >= 0.01f ||
                params.whitesGain >= 0.01f ||
                params.exposureHighlightCompress >= 0.01f
            )

        if (!needDnCnn && !runHeavyFilters && !needToneLut && !needChroma) {
            onDnCnnStageComplete()
            return FusedYCrCbOutcome(appliedDnCnn = false, dncnnMs = 0L, usedAsyncPrefetchHit = false)
        }

        val ycrcb = ycrcbScratch ?: Mat().also { ycrcbScratch = it }
        val channels = ArrayList<Mat>(3)
        var usedDnCnn = false
        var usedAsyncHit = false
        var dncnnMs = 0L
        var stageNotified = false
        try {
            Imgproc.cvtColor(bgr, ycrcb, Imgproc.COLOR_BGR2YCrCb)
            Core.split(ycrcb, channels)
            val yChan = channels[0]

            // Real DnCNN Neural Luminance Denoising (runs on 100% of frames; zero-copy Slot 0 or prefetched Slot 1)
            if (needDnCnn) {
                val td0 = System.currentTimeMillis()
                val outcome = onnxEngine.denoiseLuminanceYWithDnCnnWithPrefetch(
                    yChan = yChan,
                    strength = params.dncnnStrength,
                    isSceneCut = isSceneCut,
                    frameIndex = frameIndex,
                    prefetchedToken = prefetchedDnCnnToken,
                    logger = logger
                )
                dncnnMs = System.currentTimeMillis() - td0
                usedDnCnn = outcome.first
                usedAsyncHit = outcome.second
            }
            // Release Slot 1 immediately so next frame's DnCNN overlaps with Tone LUT, Chroma, Face AI, SR, & Encode!
            onDnCnnStageComplete()
            stageNotified = true

            if (runHeavyFilters) {
                val fw = yChan.cols()
                val fh = yChan.rows()
                val hw = maxOf(fw / 2, 8)
                val hh = maxOf(fh / 2, 8)
                val halfSize = Size(hw.toDouble(), hh.toDouble())
                val fullSize = Size(fw.toDouble(), fh.toDouble())

                if (params.deblockingStrength > 0.28f) {
                    // Half-res (4:2:0 native!) edge-preserving bilateral chroma deblocking: ~4x faster on CPU
                    val cSmallA = chromaSmallA ?: Mat().also { chromaSmallA = it }
                    val cSmallB = chromaSmallB ?: Mat().also { chromaSmallB = it }
                    Imgproc.resize(channels[1], cSmallA, halfSize, 0.0, 0.0, Imgproc.INTER_LINEAR)
                    Imgproc.bilateralFilter(cSmallA, cSmallB, 5, 18.0, 10.0)
                    Imgproc.resize(cSmallB, channels[1], fullSize, 0.0, 0.0, Imgproc.INTER_LINEAR)

                    Imgproc.resize(channels[2], cSmallA, halfSize, 0.0, 0.0, Imgproc.INTER_LINEAR)
                    Imgproc.bilateralFilter(cSmallA, cSmallB, 5, 18.0, 10.0)
                    Imgproc.resize(cSmallB, channels[2], fullSize, 0.0, 0.0, Imgproc.INTER_LINEAR)
                }

                if (params.dehazingStrength > 0.02f) {
                    // Reuse 48x48 proxy minLuma instead of scanning 2M+ pixels with Core.minMaxLoc
                    val minVal = proxyStats?.minLuma?.toDouble() ?: Core.minMaxLoc(yChan).minVal
                    val blackLift = (minVal * params.dehazingStrength * 0.40).coerceIn(0.0, 8.0)
                    if (blackLift > 0.5) {
                        val scale = 255.0 / (255.0 - blackLift)
                        yChan.convertTo(yChan, CvType.CV_8UC1, scale, -blackLift * scale)
                    }
                }

                // Only run CLAHE when frame actually has low/flat contrast, and run it at half-res (~4x faster)
                val needsClahe = params.claheClipLimit > 0.22 && (proxyStats == null || proxyStats.contrastStd < 52f)
                if (needsClahe) {
                    val clahe = getOrCreateClahe(params.claheClipLimit)
                    val lSmall = lumaSmallScratch ?: Mat().also { lumaSmallScratch = it }
                    val lClahe = lumaSmallClahe ?: Mat().also { lumaSmallClahe = it }
                    val lUp = lumaUpScratch ?: Mat().also { lumaUpScratch = it }
                    Imgproc.resize(yChan, lSmall, halfSize, 0.0, 0.0, Imgproc.INTER_LINEAR)
                    clahe.apply(lSmall, lClahe)
                    Imgproc.resize(lClahe, lUp, fullSize, 0.0, 0.0, Imgproc.INTER_LINEAR)
                    Core.addWeighted(lUp, 0.16, yChan, 0.84, 0.0, yChan)
                }
            }

            if (needToneLut) {
                val lut = getOrCreateToneLut(params)
                Core.LUT(yChan, lut, yChan)
            }

            if (needChroma) {
                colorEngine.applyChromaVibranceOnYCrCb(ycrcb, channels[1], channels[2], params)
            }

            if (runHeavyFilters && params.flickerReductionAlpha > 0.01f) {
                // Reuse 48x48 proxy channel means instead of 3 full-frame Core.mean() scans
                val currentMean = proxyStats?.avgLuma?.toDouble() ?: Core.mean(yChan).`val`[0]
                val prev = prevLumaMean
                if (prev == null || isSceneCut) {
                    prevLumaMean = currentMean
                } else {
                    val targetMean = prev * params.flickerReductionAlpha + currentMean * (1.0 - params.flickerReductionAlpha)
                    val delta = (targetMean - currentMean).coerceIn(-5.0, 5.0)
                    if (abs(delta) > 0.35) {
                        yChan.convertTo(yChan, CvType.CV_8UC1, 1.0, delta)
                    }
                    prevLumaMean = targetMean
                }
                val crMean = proxyStats?.meanCr?.toDouble() ?: Core.mean(channels[1]).`val`[0]
                val cbMean = proxyStats?.meanCb?.toDouble() ?: Core.mean(channels[2]).`val`[0]
                val (smoothCr, smoothCb) = colorLutEngine.smoothChromaMeans(crMean, cbMean, isSceneCut)
                val deltaCr = (smoothCr - crMean).coerceIn(-2.5, 2.5)
                val deltaCb = (smoothCb - cbMean).coerceIn(-2.5, 2.5)
                if (abs(deltaCr) > 0.25) channels[1].convertTo(channels[1], CvType.CV_8UC1, 1.0, deltaCr)
                if (abs(deltaCb) > 0.25) channels[2].convertTo(channels[2], CvType.CV_8UC1, 1.0, deltaCb)
            }

            Core.merge(channels, ycrcb)
            Imgproc.cvtColor(ycrcb, bgr, Imgproc.COLOR_YCrCb2BGR)
        } finally {
            if (!stageNotified) {
                onDnCnnStageComplete()
            }
            channels.forEach { it.release() }
        }
        return FusedYCrCbOutcome(appliedDnCnn = usedDnCnn, dncnnMs = dncnnMs, usedAsyncPrefetchHit = usedAsyncHit)
    }

    private fun getOrCreateClahe(clipLimit: Double): CLAHE {
        val existing = cachedClahe
        if (existing != null && abs(cachedClaheClip - clipLimit) < 0.005) {
            return existing
        }
        return Imgproc.createCLAHE(clipLimit, Size(8.0, 8.0)).also {
            cachedClahe = it
            cachedClaheClip = clipLimit
        }
    }

    private fun getOrCreateToneLut(params: AdaptiveAdjustmentParams): Mat {
        val key = buildString {
            append(params.gamma).append('|')
            append(params.contrastGain).append('|')
            append(params.brightnessShift).append('|')
            append(params.exposureHighlightCompress).append('|')
            append(params.shadowsLift).append('|')
            append(params.whitesGain).append('|')
            append(params.blacksCrush)
        }
        val existing = toneLutMat
        if (existing != null && cachedLutKey == key) {
            return existing
        }
        val lut = existing ?: Mat(1, 256, CvType.CV_8UC1).also { toneLutMat = it }
        lut.put(0, 0, buildToneLutArray(params))
        cachedLutKey = key
        return lut
    }

    private fun applyFastUnsharpMask(bgr: Mat, sharpnessAmount: Float, edgeEnhanceAmount: Float) {
        val totalAmount = (sharpnessAmount + edgeEnhanceAmount * 0.35f).coerceIn(0.05f, 0.42f)
        val blurred = blurScratch ?: Mat().also { blurScratch = it }
        Imgproc.GaussianBlur(bgr, blurred, Size(0.0, 0.0), 1.0)
        Core.addWeighted(bgr, 1.0 + totalAmount, blurred, -totalAmount.toDouble(), 0.0, bgr)
    }

    companion object {

        fun buildToneLutArray(params: AdaptiveAdjustmentParams): ByteArray {
            val lutData = ByteArray(256)
            val invGamma = params.gamma.toDouble().coerceIn(0.80, 1.25)
            val shadowsAmt = params.shadowsLift.toDouble().coerceIn(0.0, 0.25)
            val blacksAmt = params.blacksCrush.toDouble().coerceIn(0.0, 0.15)
            val whitesAmt = params.whitesGain.toDouble().coerceIn(0.0, 0.20)
            val hlCompress = params.exposureHighlightCompress.toDouble().coerceIn(0.0, 0.40)

            var prevOut = 0
            for (i in 0..255) {
                var v = (i / 255.0).pow(invGamma) * 255.0

                if (blacksAmt > 0.001 && i < 64) {
                    val weight = ((64.0 - i) / 64.0).pow(1.6)
                    v -= weight * blacksAmt * 28.0
                }

                if (shadowsAmt > 0.001) {
                    val dist = (i - 64.0) / 36.0
                    val weight = exp(-0.5 * dist * dist) * (i / 24.0).coerceAtMost(1.0)
                    v += weight * shadowsAmt * 95.0
                }

                v = ((v - 128.0) * params.contrastGain.toDouble()) + 128.0 + params.brightnessShift.toDouble()

                if (whitesAmt > 0.001) {
                    val dist = (i - 192.0) / 30.0
                    val taper = ((255.0 - i) / 28.0).coerceIn(0.0, 1.0)
                    val weight = exp(-0.5 * dist * dist) * taper
                    v += weight * whitesAmt * 75.0
                }

                if (hlCompress > 0.005 && v > 195.0) {
                    val excess = v - 195.0
                    v = 195.0 + excess * (1.0 - hlCompress)
                }

                val clamped = v.roundToInt().coerceIn(prevOut, 255)
                prevOut = clamped
                lutData[i] = clamped.toByte()
            }
            return lutData
        }

        fun buildSaturationLutArray(satGain: Float): ByteArray {
            val lutData = ByteArray(256)
            val gainMinusOne = (satGain - 1f).toDouble()
            for (s in 0..255) {
                val norm = s / 255.0
                val rolloff = 1.0 - norm.pow(1.55)
                val out = (s * (1.0 + gainMinusOne * rolloff)).roundToInt().coerceIn(0, 255)
                lutData[s] = out.toByte()
            }
            return lutData
        }
    }
}
