package com.example

import android.graphics.BitmapFactory
import androidx.core.content.ContextCompat

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import androidx.test.core.app.ApplicationProvider
import com.example.ads.AdGateDecision
import com.example.ads.AdGatePolicy
import com.example.ads.AdManager
import com.example.engine.EnhancementProfileRepository
import com.example.model.EnhancementMode
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class ExampleRobolectricTest {

    @Test
    fun `app name and bundled offline AI assets and preset tile profiles are present`() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        assertEquals("ClearKit", context.getString(R.string.app_name))
        assertTrue(ContextCompat.getDrawable(context, R.drawable.splash_background) != null)
        assertTrue(ContextCompat.getDrawable(context, R.drawable.ic_launcher_foreground) != null)
        val logoRes = context.resources.openRawResource(R.drawable.video_enhancer_logo).use {
            BitmapFactory.decodeStream(it)
        }
        assertTrue("Video Enhancer logo bitmap must decode cleanly", logoRes != null && logoRes.width > 0)

        val requiredAssets = listOf(
            "ai_models/realesrgan/realesr_general_x4v3.onnx",
            "ai_models/denoise/clearkit-denoise-v1.onnx",
            "processing/enhancement_profiles.json",
            "configuration/device_profiles.json"
        )
        for (asset in requiredAssets) {
            val bytes = context.assets.open(asset).use { it.readBytes() }
            assertTrue("Asset $asset should be non-empty", bytes.isNotEmpty())
        }

        // Verify YuNet face detection model has been completely removed from bundled assets
        val aiModelDirs = context.assets.list("ai_models")?.toList().orEmpty()
        assertFalse("face_enhancement directory must be removed", aiModelDirs.contains("face_enhancement"))
        val yunetRemoved = runCatching {
            context.assets.open("ai_models/face_enhancement/face_detection_yunet_2023mar.onnx").close()
        }.isFailure
        assertTrue("YuNet ONNX asset must not exist in APK assets", yunetRemoved)

        // Verify all four enhancement presets load with exact colour, AI, and tile config
        val profiles = EnhancementProfileRepository(context).loadProfiles()
        assertEquals(4, profiles.size)

        val c1 = profiles.getValue(EnhancementMode.HD)
        assertEquals("HD", c1.displayName)
        assertFalse(c1.preserveOriginalResolution)
        assertEquals(1024, c1.targetLongEdge)
        assertEquals(576, c1.targetShortEdge)
        assertEquals(1024, c1.maxOutputLongEdge)
        assertEquals(1.0f, c1.targetScaleFactor, 0.01f)
        assertTrue(c1.useTiledInference)
        assertEquals(192, c1.aiTileSize)
        assertEquals(1, c1.targetTilesPerFrame)
        assertEquals(42f, c1.aiStrengthPercent, 0.01f)
        assertEquals(30f, c1.dncnnStrengthPercent, 0.01f)

        val c2 = profiles.getValue(EnhancementMode.HD_PLUS)
        assertEquals("HD+", c2.displayName)
        assertFalse(c2.preserveOriginalResolution)
        assertEquals(1152, c2.targetLongEdge)
        assertEquals(648, c2.targetShortEdge)
        assertEquals(2.0f, c2.targetScaleFactor, 0.01f)
        assertEquals(1152, c2.maxOutputLongEdge)
        assertEquals(192, c2.aiTileSize)
        assertEquals(2, c2.targetTilesPerFrame)
        assertEquals(66f, c2.aiStrengthPercent, 0.01f)
        assertEquals(52f, c2.dncnnStrengthPercent, 0.01f)

        val c3 = profiles.getValue(EnhancementMode.FHD)
        assertEquals("FHD", c3.displayName)
        assertFalse(c3.preserveOriginalResolution)
        assertEquals(1440, c3.targetLongEdge)
        assertEquals(810, c3.targetShortEdge)
        assertEquals(3.0f, c3.targetScaleFactor, 0.01f)
        assertEquals(1440, c3.maxOutputLongEdge)
        assertEquals(224, c3.aiTileSize)
        assertEquals(3, c3.targetTilesPerFrame)
        assertEquals(82f, c3.aiStrengthPercent, 0.01f)
        assertEquals(72f, c3.dncnnStrengthPercent, 0.01f)

        val c4 = profiles.getValue(EnhancementMode.TWO_K)
        assertEquals("2K", c4.displayName)
        assertFalse(c4.preserveOriginalResolution)
        assertEquals(1920, c4.targetLongEdge)
        assertEquals(1080, c4.targetShortEdge)
        assertEquals(4.0f, c4.targetScaleFactor, 0.01f)
        assertEquals(1920, c4.maxOutputLongEdge)
        assertEquals(256, c4.aiTileSize)
        assertEquals(4, c4.targetTilesPerFrame)
        assertEquals(94f, c4.aiStrengthPercent, 0.01f)
        assertEquals(88f, c4.dncnnStrengthPercent, 0.01f)
        assertEquals(0f, c4.temperatureShift, 0.01f)
        assertEquals(0f, c4.hueShift, 0.01f)
    }

    @Test
    fun `admob manifest metadata permissions test unit id and ad gate rules are properly configured`() {
        val context = ApplicationProvider.getApplicationContext<Context>()

        assertEquals("ca-app-pub-3940256099942544/1033173712", AdManager.TEST_INTERSTITIAL_AD_UNIT_ID)

        // Verify INTERNET and ACCESS_NETWORK_STATE permissions are declared
        val packageInfo = context.packageManager.getPackageInfo(
            context.packageName,
            PackageManager.GET_PERMISSIONS
        )
        val permissions = packageInfo.requestedPermissions?.toList().orEmpty()
        assertTrue(permissions.contains(Manifest.permission.INTERNET))
        assertTrue(permissions.contains(Manifest.permission.ACCESS_NETWORK_STATE))

        // Verify APPLICATION_ID meta-data in AndroidManifest
        val appInfo = context.packageManager.getApplicationInfo(
            context.packageName,
            PackageManager.GET_META_DATA
        )
        assertEquals(
            "ca-app-pub-3940256099942544~3347511713",
            appInfo.metaData?.getString("com.google.android.gms.ads.APPLICATION_ID")
        )

        // Verify exact user-facing Ad flow & dialog messages
        assertEquals(
            "An Ad will display while your task being processed",
            context.getString(R.string.ad_notice_line_1)
        )
        assertEquals(
            "First watch the Ad, then processing will start",
            context.getString(R.string.ad_notice_line_2)
        )
        assertEquals(
            "Ad is loading, please tap again",
            context.getString(R.string.ad_loading_toast)
        )
        assertEquals(
            "Internet Required",
            context.getString(R.string.internet_required_title)
        )
        assertEquals(
            "To enhance video you need to watch a small Ad first. Please turn on Internet.",
            context.getString(R.string.internet_required_message)
        )

        // Verify gate policy blocks execution when offline or ad not loaded
        assertEquals(
            AdGateDecision.SHOW_INTERNET_DIALOG,
            AdGatePolicy.evaluate(isInternetAvailable = false, isAdLoaded = false)
        )
        assertEquals(
            AdGateDecision.SHOW_INTERNET_DIALOG,
            AdGatePolicy.evaluate(isInternetAvailable = false, isAdLoaded = true)
        )
        assertEquals(
            AdGateDecision.SHOW_AD_LOADING_TOAST,
            AdGatePolicy.evaluate(isInternetAvailable = true, isAdLoaded = false)
        )
        assertEquals(
            AdGateDecision.SHOW_AD_THEN_EXECUTE,
            AdGatePolicy.evaluate(isInternetAvailable = true, isAdLoaded = true)
        )
    }
}
