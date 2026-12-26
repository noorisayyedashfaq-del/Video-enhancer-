package com.example.engine

import android.graphics.Bitmap
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES31
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Offscreen OpenGL ES 3.1 Compute Shader processor (backed by Vulkan/Adreno/Mali GPU drivers
 * on Android 7+/10+) for hardware-accelerated contrast/unsharp detail/saturation enhancement.
 * Probed safely once; gracefully disables itself if running in a headless JVM environment.
 */
class GlesGpuImageProcessor {

    private var eglDisplay: EGLDisplay? = null
    private var eglContext: EGLContext? = null
    private var eglSurface: EGLSurface? = null
    private var computeProgram: Int = 0
    private var texIn: Int = 0
    private var texOut: Int = 0
    private val basisLutTextures = IntArray(ColorGradingLutMath.BASIS_COUNT)
    private var allocatedTexW: Int = 0
    private var allocatedTexH: Int = 0
    private var uWidthLoc: Int = -1
    private var uHeightLoc: Int = -1
    private var uSharpnessLoc: Int = -1
    private var uContrastLoc: Int = -1
    private var uSaturationLoc: Int = -1
    private var uVibranceLoc: Int = -1
    private var uBrightnessLoc: Int = -1
    private var uWbMatrixLoc: Int = -1
    private var uLutWeightsLoc: Int = -1
    private val uLutSamplerLocs = IntArray(ColorGradingLutMath.BASIS_COUNT) { -1 }
    private var uShadowsLiftLoc: Int = -1
    private var uBrillianceLoc: Int = -1
    private var uBlacksCrushLoc: Int = -1
    private var uWhitesGainLoc: Int = -1
    private var uHighlightCompressLoc: Int = -1
    private var uSkinProtectLoc: Int = -1
    private var uDitherStrengthLoc: Int = -1
    private var uFrameSeedLoc: Int = -1

    private var initialized = false
    private val probeFailed = AtomicBoolean(false)
    private var rgbaScratchMat: Mat? = null
    private var inPixelBuf: ByteBuffer? = null
    private var outPixelBuf: ByteBuffer? = null
    private var inBufMatWrap: Mat? = null
    private var outBufMatWrap: Mat? = null
    private var bufWrapW: Int = 0
    private var bufWrapH: Int = 0
    private var fboIds = IntArray(1)
    private var eglBoundThreadId: Long = -1L

    val isAvailable: Boolean get() = initialized && !probeFailed.get()

    @Synchronized
    fun ensureInitialized(logger: EngineDiagnosticsLogger? = null): Boolean {
        if (initialized) return true
        if (probeFailed.get()) return false

        return try {
            val display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
            if (display == null || display == EGL14.EGL_NO_DISPLAY) {
                probeFailed.set(true)
                return false
            }
            val version = IntArray(2)
            if (!EGL14.eglInitialize(display, version, 0, version, 1)) {
                probeFailed.set(true)
                return false
            }
            eglDisplay = display

            val configAttribs = intArrayOf(
                EGL14.EGL_RENDERABLE_TYPE, 0x0040, // EGL_OPENGL_ES3_BIT_KHR
                EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_ALPHA_SIZE, 8,
                EGL14.EGL_NONE
            )
            val configs = arrayOfNulls<EGLConfig>(1)
            val numConfigs = IntArray(1)
            if (!EGL14.eglChooseConfig(display, configAttribs, 0, configs, 0, 1, numConfigs, 0) || numConfigs[0] <= 0) {
                release()
                probeFailed.set(true)
                return false
            }
            val config = configs[0] ?: run {
                release()
                probeFailed.set(true)
                return false
            }

            val contextAttribs = intArrayOf(
                EGL14.EGL_CONTEXT_CLIENT_VERSION, 3,
                EGL14.EGL_NONE
            )
            val ctx = EGL14.eglCreateContext(display, config, EGL14.EGL_NO_CONTEXT, contextAttribs, 0)
            if (ctx == null || ctx == EGL14.EGL_NO_CONTEXT) {
                release()
                probeFailed.set(true)
                return false
            }
            eglContext = ctx

            val pbufferAttribs = intArrayOf(
                EGL14.EGL_WIDTH, 16,
                EGL14.EGL_HEIGHT, 16,
                EGL14.EGL_NONE
            )
            val surface = EGL14.eglCreatePbufferSurface(display, config, pbufferAttribs, 0)
            if (surface == null || surface == EGL14.EGL_NO_SURFACE) {
                release()
                probeFailed.set(true)
                return false
            }
            eglSurface = surface

            if (!EGL14.eglMakeCurrent(display, surface, surface, ctx)) {
                release()
                probeFailed.set(true)
                return false
            }

            val prog = createComputeProgram(COMPUTE_SHADER_SOURCE)
            if (prog == 0) {
                release()
                probeFailed.set(true)
                return false
            }
            computeProgram = prog
            uWidthLoc = GLES31.glGetUniformLocation(prog, "uWidth")
            uHeightLoc = GLES31.glGetUniformLocation(prog, "uHeight")
            uSharpnessLoc = GLES31.glGetUniformLocation(prog, "uSharpness")
            uContrastLoc = GLES31.glGetUniformLocation(prog, "uContrast")
            uSaturationLoc = GLES31.glGetUniformLocation(prog, "uSaturation")
            uVibranceLoc = GLES31.glGetUniformLocation(prog, "uVibrance")
            uBrightnessLoc = GLES31.glGetUniformLocation(prog, "uBrightness")
            uWbMatrixLoc = GLES31.glGetUniformLocation(prog, "uWbMatrix")
            uLutWeightsLoc = GLES31.glGetUniformLocation(prog, "uLutWeights")
            for (i in 0 until ColorGradingLutMath.BASIS_COUNT) {
                uLutSamplerLocs[i] = GLES31.glGetUniformLocation(prog, "uLut$i")
            }
            uShadowsLiftLoc = GLES31.glGetUniformLocation(prog, "uShadowsLift")
            uBrillianceLoc = GLES31.glGetUniformLocation(prog, "uBrilliance")
            uBlacksCrushLoc = GLES31.glGetUniformLocation(prog, "uBlacksCrush")
            uWhitesGainLoc = GLES31.glGetUniformLocation(prog, "uWhitesGain")
            uHighlightCompressLoc = GLES31.glGetUniformLocation(prog, "uHighlightCompress")
            uSkinProtectLoc = GLES31.glGetUniformLocation(prog, "uSkinProtect")
            uDitherStrengthLoc = GLES31.glGetUniformLocation(prog, "uDitherStrength")
            uFrameSeedLoc = GLES31.glGetUniformLocation(prog, "uFrameSeed")

            val textures = IntArray(2)
            GLES31.glGenTextures(2, textures, 0)
            texIn = textures[0]
            texOut = textures[1]
            uploadBasis3dLuts()
            GLES31.glGenFramebuffers(1, fboIds, 0)
            allocatedTexW = 0
            allocatedTexH = 0

            // Detach from init thread so processing thread can bind it smoothly
            EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
            eglBoundThreadId = -1L
            initialized = true
            logger?.info("GLES 3.1 GPU Compute shader + 4x 33^3 basis 3D LUTs initialized successfully")
            true
        } catch (t: Throwable) {
            logger?.info("GLES 3.1 GPU compute unavailable (${t.message}); using native SIMD OpenCV")
            release()
            probeFailed.set(true)
            false
        }
    }

    /**
     * Detaches the EGL context from the calling thread (call once at end of video processing
     * or when tearing down a worker thread; avoids per-frame eglMakeCurrent thrashing).
     */
    @Synchronized
    fun detachThreadContext() {
        val disp = eglDisplay
        if (disp != null && disp != EGL14.EGL_NO_DISPLAY && eglBoundThreadId == Thread.currentThread().id) {
            try {
                EGL14.eglMakeCurrent(disp, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
            } catch (_: Throwable) {
            }
            eglBoundThreadId = -1L
        }
    }

    private fun bindContextIfNeeded(): Boolean {
        val disp = eglDisplay ?: return false
        val surf = eglSurface ?: return false
        val ctx = eglContext ?: return false
        val tid = Thread.currentThread().id
        if (eglBoundThreadId == tid) return true
        val ok = EGL14.eglMakeCurrent(disp, surf, surf, ctx)
        if (ok) {
            eglBoundThreadId = tid
        } else {
            eglBoundThreadId = -1L
        }
        return ok
    }

    /**
     * Benchmarks GLES 3.1 compute + glReadPixels round-trip latency at 640x360 RGBA
     * so drivers with catastrophic synchronous readback stalls are caught and bypassed.
     * Returns duration in ms or null if unsupported.
     */
    @Synchronized
    fun benchmarkMs(): Long? {
        if (!ensureInitialized()) return null
        val w = 640
        val h = 360
        val testMat = Mat(h, w, org.opencv.core.CvType.CV_8UC4)
        return try {
            testMat.setTo(org.opencv.core.Scalar(90.0, 120.0, 150.0, 255.0))
            // Warmup (allocates textures + compiles driver pipeline)
            if (!enhanceRgbaInPlace(testMat, sharpness = 0.25f, contrast = 1.08f, saturation = 1.06f)) {
                return null
            }
            val t0 = System.nanoTime()
            val ok = enhanceRgbaInPlace(testMat, sharpness = 0.25f, contrast = 1.08f, saturation = 1.06f)
            if (!ok) null else ((System.nanoTime() - t0) / 1_000_000L).coerceAtLeast(1L)
        } catch (_: Throwable) {
            null
        } finally {
            testMat.release()
            detachThreadContext()
        }
    }

    @Synchronized
    fun enhanceBgrInPlace(
        bgr: Mat,
        sharpness: Float,
        contrast: Float,
        saturation: Float,
        vibrance: Float = 0.25f,
        brightnessShift: Float = 0f,
        wbR: Float = 1f,
        wbB: Float = 1f,
        highlightCompress: Float = 0.06f,
        gradeUniforms: ColorGradeUniforms? = null
    ): Boolean {
        if (!initialized || probeFailed.get()) return false
        val w = bgr.cols()
        val h = bgr.rows()
        if (w < 16 || h < 16) return false

        val rgba = rgbaScratchMat?.takeIf { it.cols() == w && it.rows() == h }
            ?: Mat(h, w, org.opencv.core.CvType.CV_8UC4).also {
                rgbaScratchMat?.release()
                rgbaScratchMat = it
            }
        Imgproc.cvtColor(bgr, rgba, Imgproc.COLOR_BGR2RGBA)
        val ok = enhanceRgbaInPlace(
            rgba = rgba,
            sharpness = sharpness,
            contrast = contrast,
            saturation = saturation,
            vibrance = vibrance,
            brightnessShift = brightnessShift,
            wbR = wbR,
            wbB = wbB,
            highlightCompress = highlightCompress,
            gradeUniforms = gradeUniforms
        )
        if (ok) {
            Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)
        }
        return ok
    }

    private fun ensureDirectBuffers(w: Int, h: Int): Boolean {
        val neededBytes = w * h * 4
        if (inPixelBuf == null || inPixelBuf!!.capacity() < neededBytes) {
            inPixelBuf = ByteBuffer.allocateDirect(neededBytes).order(ByteOrder.nativeOrder())
            inBufMatWrap?.release(); inBufMatWrap = null
        }
        if (outPixelBuf == null || outPixelBuf!!.capacity() < neededBytes) {
            outPixelBuf = ByteBuffer.allocateDirect(neededBytes).order(ByteOrder.nativeOrder())
            outBufMatWrap?.release(); outBufMatWrap = null
        }
        if (bufWrapW != w || bufWrapH != h || inBufMatWrap == null || outBufMatWrap == null) {
            inBufMatWrap?.release()
            outBufMatWrap?.release()
            inBufMatWrap = Mat(h, w, org.opencv.core.CvType.CV_8UC4, inPixelBuf!!)
            outBufMatWrap = Mat(h, w, org.opencv.core.CvType.CV_8UC4, outPixelBuf!!)
            bufWrapW = w
            bufWrapH = h
        }
        return true
    }

    /**
     * Returns an off-heap CV_8UC4 Mat backed directly by the GPU upload buffer so callers can
     * run `Imgproc.cvtColor(bgr, inRgbaMat, COLOR_BGR2RGBA)` straight into GPU staging memory
     * without an extra full-frame `rgba.copyTo(...)`.
     */
    @Synchronized
    fun getReusableInputRgbaMat(w: Int, h: Int): Mat? {
        if (!initialized || probeFailed.get() || w < 16 || h < 16) return null
        return try {
            ensureDirectBuffers(w, h)
            inBufMatWrap
        } catch (_: Throwable) {
            null
        }
    }

    /**
     * Runs the GLES 3.1 compute shader on pixels already written into [getReusableInputRgbaMat],
     * reads the result straight into [outPixelBuf], and writes directly into [outBitmap] via
     * OpenCV's native `Utils.matToBitmap` (eliminates both full-frame RGBA staging copies).
     */
    @Synchronized
    fun enhanceBoundInputToBitmap(
        w: Int,
        h: Int,
        outBitmap: Bitmap,
        gradeUniforms: ColorGradeUniforms
    ): Boolean {
        if (!initialized || probeFailed.get() || w < 16 || h < 16) return false
        if (outBitmap.width != w || outBitmap.height != h) return false
        if (bufWrapW != w || bufWrapH != h || inPixelBuf == null || outBufMatWrap == null) return false
        val ok = runComputeShaderAndReadback(w, h, gradeUniforms)
        if (!ok) return false
        return try {
            Utils.matToBitmap(outBufMatWrap!!, outBitmap)
            true
        } catch (_: Throwable) {
            false
        }
    }

    /**
     * Zero-conversion GLES 3.1 compute shader enhancement directly on a CV_8UC4 RGBA Mat.
     * Executes linear-light CAT16 WB, smooth tone curve, hardware-trilinear 3D LUT blending,
     * continuous skin-shielded vibrance, soft gamut compression, and IGN dithering in 1 pass.
     * Reuses immutable glTexStorage2D / glTexStorage3D textures and keeps EGL context sticky on thread.
     */
    @Synchronized
    fun enhanceRgbaInPlace(
        rgba: Mat,
        sharpness: Float,
        contrast: Float,
        saturation: Float,
        vibrance: Float = 0.25f,
        brightnessShift: Float = 0f,
        wbR: Float = 1f,
        wbB: Float = 1f,
        highlightCompress: Float = 0.06f,
        gradeUniforms: ColorGradeUniforms? = null
    ): Boolean {
        if (!initialized || probeFailed.get()) return false
        val w = rgba.cols()
        val h = rgba.rows()
        if (w < 16 || h < 16) return false

        val u = gradeUniforms ?: ColorGradeUniforms(
            wbMatrixColMajor = ColorGradingLutMath.computeCat16WbMatrixColMajor(wbR, 1f, wbB),
            lutWeights = floatArrayOf(1f, 0f, 0f, 0f),
            sharpness = sharpness,
            contrast = contrast,
            saturation = saturation,
            vibrance = vibrance,
            brightness = brightnessShift / 255f,
            highlightCompress = highlightCompress
        )

        return try {
            ensureDirectBuffers(w, h)
            // Direct native C++ Mat -> off-heap DirectByteBuffer copy (no JVM ByteArray bounce)
            rgba.copyTo(inBufMatWrap!!)
            val ok = runComputeShaderAndReadback(w, h, u)
            if (ok) {
                outBufMatWrap!!.copyTo(rgba)
            }
            ok
        } catch (_: Throwable) {
            false
        }
    }

    private fun runComputeShaderAndReadback(
        w: Int,
        h: Int,
        u: ColorGradeUniforms
    ): Boolean {
        val inBuf = inPixelBuf ?: return false
        val outBuf = outPixelBuf ?: return false
        val neededBytes = w * h * 4

        return try {
            if (!bindContextIfNeeded()) {
                return false
            }

            inBuf.position(0)
            inBuf.limit(neededBytes)

            if (w != allocatedTexW || h != allocatedTexH) {
                if (texIn != 0 || texOut != 0) {
                    GLES31.glDeleteTextures(2, intArrayOf(texIn, texOut), 0)
                }
                val textures = IntArray(2)
                GLES31.glGenTextures(2, textures, 0)
                texIn = textures[0]
                texOut = textures[1]

                GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, texIn)
                GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MIN_FILTER, GLES31.GL_NEAREST)
                GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MAG_FILTER, GLES31.GL_NEAREST)
                GLES31.glTexStorage2D(GLES31.GL_TEXTURE_2D, 1, GLES31.GL_RGBA8, w, h)

                GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, texOut)
                GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MIN_FILTER, GLES31.GL_NEAREST)
                GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MAG_FILTER, GLES31.GL_NEAREST)
                GLES31.glTexStorage2D(GLES31.GL_TEXTURE_2D, 1, GLES31.GL_RGBA8, w, h)

                GLES31.glBindFramebuffer(GLES31.GL_FRAMEBUFFER, fboIds[0])
                GLES31.glFramebufferTexture2D(GLES31.GL_FRAMEBUFFER, GLES31.GL_COLOR_ATTACHMENT0, GLES31.GL_TEXTURE_2D, texOut, 0)
                GLES31.glBindFramebuffer(GLES31.GL_FRAMEBUFFER, 0)

                allocatedTexW = w
                allocatedTexH = h
            }

            GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, texIn)
            GLES31.glTexSubImage2D(
                GLES31.GL_TEXTURE_2D, 0, 0, 0, w, h,
                GLES31.GL_RGBA, GLES31.GL_UNSIGNED_BYTE, inBuf
            )

            GLES31.glUseProgram(computeProgram)
            GLES31.glUniform1i(uWidthLoc, w)
            GLES31.glUniform1i(uHeightLoc, h)
            GLES31.glUniform1f(uSharpnessLoc, u.sharpness.coerceIn(0f, 0.90f))
            GLES31.glUniform1f(uContrastLoc, u.contrast.coerceIn(0.90f, 1.35f))
            GLES31.glUniform1f(uSaturationLoc, u.saturation.coerceIn(0.85f, 1.35f))
            if (uVibranceLoc >= 0) GLES31.glUniform1f(uVibranceLoc, u.vibrance.coerceIn(0f, 0.75f))
            if (uBrightnessLoc >= 0) GLES31.glUniform1f(uBrightnessLoc, u.brightness.coerceIn(-0.08f, 0.08f))
            if (uWbMatrixLoc >= 0) {
                val wbMat = if (u.wbMatrixColMajor.size == 9) u.wbMatrixColMajor else ColorGradeUniforms.IDENTITY_MAT3
                GLES31.glUniformMatrix3fv(uWbMatrixLoc, 1, false, wbMat, 0)
            }
            if (uLutWeightsLoc >= 0) {
                val lw = u.lutWeights
                GLES31.glUniform4f(
                    uLutWeightsLoc,
                    lw.getOrElse(0) { 1f },
                    lw.getOrElse(1) { 0f },
                    lw.getOrElse(2) { 0f },
                    lw.getOrElse(3) { 0f }
                )
            }
            if (uShadowsLiftLoc >= 0) GLES31.glUniform1f(uShadowsLiftLoc, u.shadowsLift.coerceIn(0f, 0.25f))
            if (uBrillianceLoc >= 0) GLES31.glUniform1f(uBrillianceLoc, u.brilliance.coerceIn(0f, 0.28f))
            if (uBlacksCrushLoc >= 0) GLES31.glUniform1f(uBlacksCrushLoc, u.blacksCrush.coerceIn(0f, 0.16f))
            if (uWhitesGainLoc >= 0) GLES31.glUniform1f(uWhitesGainLoc, u.whitesGain.coerceIn(0f, 0.22f))
            if (uHighlightCompressLoc >= 0) GLES31.glUniform1f(uHighlightCompressLoc, u.highlightCompress.coerceIn(0f, 0.36f))
            if (uSkinProtectLoc >= 0) GLES31.glUniform1f(uSkinProtectLoc, u.skinToneProtection.coerceIn(0f, 1f))
            if (uDitherStrengthLoc >= 0) GLES31.glUniform1f(uDitherStrengthLoc, u.ditherStrength.coerceIn(0f, 1.5f / 255f))
            if (uFrameSeedLoc >= 0) GLES31.glUniform1f(uFrameSeedLoc, u.frameSeed)

            for (i in 0 until ColorGradingLutMath.BASIS_COUNT) {
                if (basisLutTextures[i] != 0 && uLutSamplerLocs[i] >= 0) {
                    GLES31.glActiveTexture(GLES31.GL_TEXTURE0 + i)
                    GLES31.glBindTexture(GLES31.GL_TEXTURE_3D, basisLutTextures[i])
                    GLES31.glUniform1i(uLutSamplerLocs[i], i)
                }
            }
            GLES31.glActiveTexture(GLES31.GL_TEXTURE0)

            GLES31.glBindImageTexture(0, texIn, 0, false, 0, GLES31.GL_READ_ONLY, GLES31.GL_RGBA8)
            GLES31.glBindImageTexture(1, texOut, 0, false, 0, GLES31.GL_WRITE_ONLY, GLES31.GL_RGBA8)

            val groupsX = (w + 15) / 16
            val groupsY = (h + 15) / 16
            GLES31.glDispatchCompute(groupsX, groupsY, 1)
            GLES31.glMemoryBarrier(GLES31.GL_FRAMEBUFFER_BARRIER_BIT or GLES31.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT)

            GLES31.glBindFramebuffer(GLES31.GL_FRAMEBUFFER, fboIds[0])
            outBuf.position(0)
            outBuf.limit(neededBytes)
            GLES31.glReadPixels(0, 0, w, h, GLES31.GL_RGBA, GLES31.GL_UNSIGNED_BYTE, outBuf)
            GLES31.glBindFramebuffer(GLES31.GL_FRAMEBUFFER, 0)
            true
        } catch (_: Throwable) {
            try {
                EGL14.eglMakeCurrent(eglDisplay, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
            } catch (_: Throwable) {
            }
            eglBoundThreadId = -1L
            false
        }
    }

    private fun createComputeProgram(source: String): Int {
        val shader = GLES31.glCreateShader(GLES31.GL_COMPUTE_SHADER)
        if (shader == 0) return 0
        GLES31.glShaderSource(shader, source)
        GLES31.glCompileShader(shader)
        val compiled = IntArray(1)
        GLES31.glGetShaderiv(shader, GLES31.GL_COMPILE_STATUS, compiled, 0)
        if (compiled[0] == 0) {
            GLES31.glDeleteShader(shader)
            return 0
        }
        val program = GLES31.glCreateProgram()
        if (program == 0) {
            GLES31.glDeleteShader(shader)
            return 0
        }
        GLES31.glAttachShader(program, shader)
        GLES31.glLinkProgram(program)
        GLES31.glDeleteShader(shader)
        val linked = IntArray(1)
        GLES31.glGetProgramiv(program, GLES31.GL_LINK_STATUS, linked, 0)
        if (linked[0] == 0) {
            GLES31.glDeleteProgram(program)
            return 0
        }
        return program
    }

    @Synchronized
    fun release() {
        try {
            rgbaScratchMat?.release()
            rgbaScratchMat = null
            inBufMatWrap?.release(); inBufMatWrap = null
            outBufMatWrap?.release(); outBufMatWrap = null
            bufWrapW = 0
            bufWrapH = 0
            inPixelBuf = null
            outPixelBuf = null
            val disp = eglDisplay
            if (disp != null && disp != EGL14.EGL_NO_DISPLAY) {
                val ctx = eglContext
                val surf = eglSurface
                if (ctx != null && ctx != EGL14.EGL_NO_CONTEXT && surf != null && surf != EGL14.EGL_NO_SURFACE) {
                    EGL14.eglMakeCurrent(disp, surf, surf, ctx)
                    if (computeProgram != 0) GLES31.glDeleteProgram(computeProgram)
                    if (texIn != 0 || texOut != 0) GLES31.glDeleteTextures(2, intArrayOf(texIn, texOut), 0)
                    if (basisLutTextures.any { it != 0 }) {
                        GLES31.glDeleteTextures(basisLutTextures.size, basisLutTextures, 0)
                    }
                    if (fboIds[0] != 0) GLES31.glDeleteFramebuffers(1, fboIds, 0)
                }
                EGL14.eglMakeCurrent(disp, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
                if (surf != null && surf != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(disp, surf)
                if (ctx != null && ctx != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(disp, ctx)
                EGL14.eglTerminate(disp)
            }
        } catch (_: Throwable) {
        } finally {
            eglDisplay = null
            eglContext = null
            eglSurface = null
            computeProgram = 0
            texIn = 0
            texOut = 0
            basisLutTextures.fill(0)
            allocatedTexW = 0
            allocatedTexH = 0
            fboIds[0] = 0
            eglBoundThreadId = -1L
            initialized = false
        }
    }

    private fun uploadBasis3dLuts() {
        val size = ColorGradingLutMath.LUT_SIZE
        val byteLen = size * size * size * 4
        val uploadBuf = ByteBuffer.allocateDirect(byteLen).order(ByteOrder.nativeOrder())
        GLES31.glGenTextures(ColorGradingLutMath.BASIS_COUNT, basisLutTextures, 0)
        for (i in 0 until ColorGradingLutMath.BASIS_COUNT) {
            val lutBytes = ColorGradingLutMath.generateBasisLutRgba8(i)
            uploadBuf.clear()
            uploadBuf.put(lutBytes)
            uploadBuf.flip()

            GLES31.glBindTexture(GLES31.GL_TEXTURE_3D, basisLutTextures[i])
            GLES31.glTexParameteri(GLES31.GL_TEXTURE_3D, GLES31.GL_TEXTURE_MIN_FILTER, GLES31.GL_LINEAR)
            GLES31.glTexParameteri(GLES31.GL_TEXTURE_3D, GLES31.GL_TEXTURE_MAG_FILTER, GLES31.GL_LINEAR)
            GLES31.glTexParameteri(GLES31.GL_TEXTURE_3D, GLES31.GL_TEXTURE_WRAP_S, GLES31.GL_CLAMP_TO_EDGE)
            GLES31.glTexParameteri(GLES31.GL_TEXTURE_3D, GLES31.GL_TEXTURE_WRAP_T, GLES31.GL_CLAMP_TO_EDGE)
            GLES31.glTexParameteri(GLES31.GL_TEXTURE_3D, GLES31.GL_TEXTURE_WRAP_R, GLES31.GL_CLAMP_TO_EDGE)
            GLES31.glTexStorage3D(GLES31.GL_TEXTURE_3D, 1, GLES31.GL_RGBA8, size, size, size)
            GLES31.glTexSubImage3D(
                GLES31.GL_TEXTURE_3D, 0,
                0, 0, 0,
                size, size, size,
                GLES31.GL_RGBA, GLES31.GL_UNSIGNED_BYTE,
                uploadBuf
            )
        }
        GLES31.glBindTexture(GLES31.GL_TEXTURE_3D, 0)
    }

    companion object {
        /** Max acceptable 640x360 compute+glReadPixels round-trip ms before falling back to SIMD OpenCV. */
        const val MAX_FAST_640x360_MS = 35L

        private const val COMPUTE_SHADER_SOURCE = """
            #version 310 es
            precision highp float;
            layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
            layout(rgba8, binding = 0) uniform readonly highp image2D uInput;
            layout(rgba8, binding = 1) uniform writeonly highp image2D uOutput;
            uniform highp sampler3D uLut0;
            uniform highp sampler3D uLut1;
            uniform highp sampler3D uLut2;
            uniform highp sampler3D uLut3;
            uniform int uWidth;
            uniform int uHeight;
            uniform float uSharpness;
            uniform float uContrast;
            uniform float uSaturation;
            uniform float uVibrance;
            uniform float uBrightness;
            uniform mat3 uWbMatrix;
            uniform vec4 uLutWeights;
            uniform float uShadowsLift;
            uniform float uBrilliance;
            uniform float uBlacksCrush;
            uniform float uWhitesGain;
            uniform float uHighlightCompress;
            uniform float uSkinProtect;
            uniform float uDitherStrength;
            uniform float uFrameSeed;

            shared vec3 sTile[18][18];

            vec3 srgbToLinear(vec3 c) {
                vec3 lo = c / 12.92;
                vec3 hi = pow(max((c + 0.055) / 1.055, vec3(0.0)), vec3(2.4));
                return mix(lo, hi, step(vec3(0.04045), c));
            }

            vec3 linearToSrgb(vec3 c) {
                vec3 x = clamp(c, 0.0, 1.0);
                vec3 lo = x * 12.92;
                vec3 hi = 1.055 * pow(max(x, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
                return mix(lo, hi, step(vec3(0.0031308), x));
            }

            vec3 softGamutCompress(vec3 rgb, float luma) {
                float peak = max(rgb.r, max(rgb.g, rgb.b));
                if (peak > 1.0) {
                    float t = clamp((1.0 - luma) / max(peak - luma, 0.0001), 0.0, 1.0);
                    rgb = mix(vec3(luma), rgb, t);
                }
                float minC = min(rgb.r, min(rgb.g, rgb.b));
                if (minC < 0.0) {
                    float t = clamp(luma / max(luma - minC, 0.0001), 0.0, 1.0);
                    rgb = mix(vec3(luma), rgb, t);
                }
                return clamp(rgb, 0.0, 1.0);
            }

            float interleavedGradientNoise(vec2 p) {
                return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
            }

            void main() {
                ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
                ivec2 lid = ivec2(gl_LocalInvocationID.xy);
                int maxX = uWidth - 1;
                int maxY = uHeight - 1;
                ivec2 cPos = ivec2(clamp(pos.x, 0, maxX), clamp(pos.y, 0, maxY));

                // Cooperative shared-memory tile load (cuts global imageLoad reads ~5x per pixel)
                sTile[lid.y + 1][lid.x + 1] = imageLoad(uInput, cPos).rgb;
                if (lid.y == 0) sTile[0][lid.x + 1] = imageLoad(uInput, ivec2(cPos.x, max(cPos.y - 1, 0))).rgb;
                if (lid.y == 15) sTile[17][lid.x + 1] = imageLoad(uInput, ivec2(cPos.x, min(cPos.y + 1, maxY))).rgb;
                if (lid.x == 0) sTile[lid.y + 1][0] = imageLoad(uInput, ivec2(max(cPos.x - 1, 0), cPos.y)).rgb;
                if (lid.x == 15) sTile[lid.y + 1][17] = imageLoad(uInput, ivec2(min(cPos.x + 1, maxX), cPos.y)).rgb;
                barrier();

                if (pos.x >= uWidth || pos.y >= uHeight) return;

                vec3 c = sTile[lid.y + 1][lid.x + 1];
                vec3 resSrgb = c;
                if (uSharpness > 0.002) {
                    vec3 n = sTile[lid.y][lid.x + 1];
                    vec3 s = sTile[lid.y + 2][lid.x + 1];
                    vec3 w = sTile[lid.y + 1][lid.x];
                    vec3 e = sTile[lid.y + 1][lid.x + 2];

                    // 1. Halo-clamped directional detail sharpening / deblurring
                    vec3 minN = min(c, min(min(n, s), min(w, e)));
                    vec3 maxN = max(c, max(max(n, s), max(w, e)));
                    vec3 blur = (n + s + w + e) * 0.25;
                    resSrgb = clamp(c + (c - blur) * uSharpness, minN, maxN);
                }

                // 2. Linear-light CAT16 3x3 white balance matrix
                vec3 lin = max(uWbMatrix * srgbToLinear(resSrgb), vec3(0.0));

                // 3. Smooth linear-light tone sculpting + soft highlight shoulder (ACES-Reinhard hybrid)
                float lumIn = max(dot(lin, vec3(0.2126, 0.7152, 0.0722)), 0.0001);
                float lumSrgb = linearToSrgb(vec3(min(lumIn, 1.0))).x;
                float lumOut = lumSrgb;

                if (uBlacksCrush > 0.001 && lumOut < 0.25) {
                    float bw = pow((0.25 - lumOut) / 0.25, 1.6);
                    lumOut -= bw * uBlacksCrush * 0.11;
                }
                if (uShadowsLift > 0.001) {
                    float sDist = (lumOut - 0.25) / 0.15;
                    float sw = exp(-0.5 * sDist * sDist) * clamp(lumOut / 0.09, 0.0, 1.0);
                    lumOut += sw * uShadowsLift * 0.36;
                }
                if (uBrilliance > 0.001) {
                    float mw = clamp(4.0 * lumOut * (1.0 - lumOut), 0.0, 1.0);
                    lumOut += uBrilliance * 0.13 * mw;
                }
                lumOut = ((lumOut - 0.5) * uContrast + 0.5) + uBrightness;
                if (uWhitesGain > 0.001) {
                    float wDist = (lumOut - 0.75) / 0.12;
                    float taper = clamp((1.0 - lumOut) / 0.11, 0.0, 1.0);
                    lumOut += exp(-0.5 * wDist * wDist) * taper * uWhitesGain * 0.28;
                }
                if (lumOut > 0.76 && uHighlightCompress > 0.001) {
                    float excess = lumOut - 0.76;
                    float k = uHighlightCompress * 1.45;
                    lumOut = 0.76 + excess / (1.0 + k * excess * 3.0);
                }
                lumOut = clamp(lumOut, 0.0, 1.0);
                float targetLin = srgbToLinear(vec3(lumOut)).x;
                lin = max(lin * (targetLin / lumIn), vec3(0.0));
                vec3 res = linearToSrgb(clamp(lin, 0.0, 1.0));

                // 4. Adaptive 4-basis hardware-trilinear 33x33x33 3D LUT blending (skip zero-weight fetches)
                vec3 lutCoord = (res * 32.0 + 0.5) / 33.0;
                vec3 graded = vec3(0.0);
                float wSum = 0.0;
                if (uLutWeights.x > 0.004) { graded += texture(uLut0, lutCoord).rgb * uLutWeights.x; wSum += uLutWeights.x; }
                if (uLutWeights.y > 0.004) { graded += texture(uLut1, lutCoord).rgb * uLutWeights.y; wSum += uLutWeights.y; }
                if (uLutWeights.z > 0.004) { graded += texture(uLut2, lutCoord).rgb * uLutWeights.z; wSum += uLutWeights.z; }
                if (uLutWeights.w > 0.004) { graded += texture(uLut3, lutCoord).rgb * uLutWeights.w; wSum += uLutWeights.w; }
                if (wSum > 0.001) {
                    graded /= wSum;
                    res = clamp(mix(res, graded, 0.90), 0.0, 1.0);
                }

                // 5. Coupled selective Vibrance + Saturation with continuous smoothstep skin-tone shield
                float luma = dot(res, vec3(0.299, 0.587, 0.114));
                float maxC = max(res.r, max(res.g, res.b));
                float minC = min(res.r, min(res.g, res.b));
                float localSat = (maxC > 0.0001) ? clamp((maxC - minC) / maxC, 0.0, 1.0) : 0.0;

                float cr = (res.r - luma) * 0.713 + 0.5;
                float cb = (res.b - luma) * 0.564 + 0.5;
                float dCr = (cr - 0.595) / 0.075;
                float dCb = (cb - 0.405) / 0.095;
                float skinDist = sqrt(dCr * dCr + dCb * dCb);
                float coreSkin = 1.0 - smoothstep(0.75, 1.65, skinDist);
                float lumOk = smoothstep(0.08, 0.20, luma) * (1.0 - smoothstep(0.86, 0.98, luma));
                float skinShield = mix(1.0, 1.0 - coreSkin * lumOk * 0.72, uSkinProtect);

                float vibTerm = uVibrance * pow(1.0 - localSat, 1.25);
                float satTerm = (uSaturation - 1.0) * (1.0 - 0.55 * localSat * localSat);
                float chromaGain = 1.0 + (vibTerm + satTerm) * skinShield;

                res = softGamutCompress(mix(vec3(luma), res, chromaGain), luma);

                // 6. +/-0.5 LSB Interleaved Gradient Noise dithering to prevent 8-bit sky/gradient banding
                float ign = interleavedGradientNoise(vec2(pos) + vec2(uFrameSeed * 3.17, uFrameSeed * 1.93)) - 0.5;
                res = clamp(res + ign * uDitherStrength, 0.0, 1.0);

                imageStore(uOutput, pos, vec4(res, 1.0));
            }
        """
    }
}
