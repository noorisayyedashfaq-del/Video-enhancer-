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
    private var prevEnhancedRgbaMat: Mat? = null

    // Persistent temporal & reusable scratch Mats (eliminates per-frame native heap churn)
    private var workMatScratch: Mat? = null
    private var prevDenoisedFrame: Mat? = null
    private var prevLumaMean: Double? = null
    private var reusableRgbaMat: Mat? = null
    private var ycrcbScratch: Mat? = null
    private var chromaDenoiseScratch: Mat? = null
    private var diffScratch: Mat? = null
    private var grayDiffScratch: Mat? = null
    private var staticMaskScratch: Mat? = null
    private var blendScratch: Mat? = null
    private var blurScratch: Mat? = null
    private var claheOutScratch: Mat? = null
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
        prevEnhancedRgbaMat?.release(); prevEnhancedRgbaMat = null
        workMatScratch?.release(); workMatScratch = null
        prevDenoisedFrame?.release(); prevDenoisedFrame = null
        prevLumaMean = null
        reusableRgbaMat?.release(); reusableRgbaMat = null
        ycrcbScratch?.release(); ycrcbScratch = null
        chromaDenoiseScratch?.release(); chromaDenoiseScratch = null
        diffScratch?.release(); diffScratch = null
        grayDiffScratch?.release(); grayDiffScratch = null
        staticMaskScratch?.release(); staticMaskScratch = null
        blendScratch?.release(); blendScratch = null
        blurScratch?.release(); blurScratch = null
        claheOutScratch?.release(); claheOutScratch = null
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
        // Enable unified single-pass GLES 3.1 3D LUT color grading shader on ALL modes (both SR and non-SR)
        val useSinglePassGpuColorShader = onnxEngine.isGlesGpuReady

        var shaderHandledInPlace = false

        try {
            // 1. Temporal Micro-Jitter Stabilization & Motion-Masked Denoise
            if (params.enableSmoothness && !isSceneCut) {
                motionEngine.stabilizeTemporalMicroJitter(activeMat, params.motionSmoothStrength, isSceneCut)
            }
            if (runHeavyCpuPreFilters && params.denoiseStrength >= 0.45f) {
                if (!isSceneCut) {
                    applyTemporalMotionStabilizedDenoise(activeMat, params.denoiseStrength)
                } else {
                    val prev = prevDenoisedFrame
                    if (prev == null || prev.cols() != activeMat.cols() || prev.rows() != activeMat.rows()) {
                        prevDenoisedFrame?.release()
                        prevDenoisedFrame = activeMat.clone()
                    } else {
                        activeMat.copyTo(prev)
                    }
                }
            }

            // 2. Single-Pass Fused YCrCb Mastering: White Balance + Mandatory Every-Frame DnCNN (Y) + Tone LUT (Y) + Skin-Protected Vibrance (Cr/Cb)
            val allowDnCnnNow = params.useAiDenoise && onnxEngine.isDncnnReady && (speedDecision?.allowDnCnn ?: true)
            if (!useSinglePassGpuColorShader) {
                colorEngine.applyWhiteBalanceBgr(activeMat, params)
            }
            val ycrcbOutcome = applyFusedYCrCbMastering(
                bgr = activeMat,
                params = params,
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

            val rgbaMat = reusableRgbaMat?.takeIf { it.cols() == activeMat.cols() && it.rows() == activeMat.rows() }
                ?: Mat(activeMat.rows(), activeMat.cols(), CvType.CV_8UC4).also {
                    reusableRgbaMat?.release()
                    reusableRgbaMat = it
                }
            Imgproc.cvtColor(activeMat, rgbaMat, Imgproc.COLOR_BGR2RGBA)

            // Zero-conversion single-pass GPU compute shader (CAT16 WB + 4-basis 33^3 3D LUT + skin shield + IGN dither)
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
                val gpuOk = onnxEngine.gpuProcessor.enhanceRgbaInPlace(
                    rgba = rgbaMat,
                    sharpness = sharpness,
                    contrast = gradeUniforms.contrast,
                    saturation = gradeUniforms.saturation,
                    vibrance = gradeUniforms.vibrance,
                    brightnessShift = params.brightnessShift,
                    wbR = params.wbGainR,
                    wbB = params.wbGainB,
                    highlightCompress = gradeUniforms.highlightCompress,
                    gradeUniforms = gradeUniforms
                )
                shaderHandledInPlace = gpuOk
                if (!gpuOk) {
                    // CPU safety fallback if GLES failed mid-frame
                    colorEngine.applyFastColorEnhancementBgr(activeMat, params, applyToneLut = true)
                    applyFastUnsharpMask(activeMat, sharpness, params.edgeEnhancementAmount)
                    Imgproc.cvtColor(activeMat, rgbaMat, Imgproc.COLOR_BGR2RGBA)
                }
            }

            Utils.matToBitmap(rgbaMat, reusableOutBitmap)

            // Zero-copy buffer swap instead of cloning/copying 4K RGBA bytes every frame
            val oldPrev = prevEnhancedRgbaMat
            prevEnhancedRgbaMat = rgbaMat
            reusableRgbaMat = oldPrev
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

    private fun applyTemporalMotionStabilizedDenoise(bgr: Mat, strength: Float) {
        val prev = prevDenoisedFrame
        if (prev == null || prev.cols() != bgr.cols() || prev.rows() != bgr.rows()) {
            prevDenoisedFrame?.release()
            prevDenoisedFrame = bgr.clone()
            return
        }

        val diff = diffScratch ?: Mat().also { diffScratch = it }
        val grayDiff = grayDiffScratch ?: Mat().also { grayDiffScratch = it }
        val staticMask = staticMaskScratch ?: Mat().also { staticMaskScratch = it }
        val blended = blendScratch ?: Mat().also { blendScratch = it }

        Core.absdiff(bgr, prev, diff)
        Imgproc.cvtColor(diff, grayDiff, Imgproc.COLOR_BGR2GRAY)
        Imgproc.threshold(grayDiff, staticMask, 14.0, 255.0, Imgproc.THRESH_BINARY_INV)
        val alpha = (0.06 + strength * 0.12).coerceIn(0.06, 0.18)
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
                if (params.deblockingStrength > 0.28f) {
                    // Edge-preserving bilateral chroma smoothing avoids color bleeding vs destructive medianBlur
                    val chromaTmp = chromaDenoiseScratch ?: Mat().also { chromaDenoiseScratch = it }
                    Imgproc.bilateralFilter(channels[1], chromaTmp, 5, 18.0, 12.0)
                    chromaTmp.copyTo(channels[1])
                    Imgproc.bilateralFilter(channels[2], chromaTmp, 5, 18.0, 12.0)
                    chromaTmp.copyTo(channels[2])
                }

                if (params.dehazingStrength > 0.02f) {
                    val minVal = Core.minMaxLoc(yChan).minVal
                    val blackLift = (minVal * params.dehazingStrength * 0.40).coerceIn(0.0, 8.0)
                    if (blackLift > 0.5) {
                        val scale = 255.0 / (255.0 - blackLift)
                        yChan.convertTo(yChan, CvType.CV_8UC1, scale, -blackLift * scale)
                    }
                }

                if (params.claheClipLimit > 0.22) {
                    val clahe = getOrCreateClahe(params.claheClipLimit)
                    val claheOut = claheOutScratch ?: Mat().also { claheOutScratch = it }
                    clahe.apply(yChan, claheOut)
                    Core.addWeighted(claheOut, 0.16, yChan, 0.84, 0.0, yChan)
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
                val currentMean = Core.mean(yChan).`val`[0]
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
                // Temporal chroma mean stabilization (Cr/Cb) prevents subtle warm/cool flicker across frames
                val crMean = Core.mean(channels[1]).`val`[0]
                val cbMean = Core.mean(channels[2]).`val`[0]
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
