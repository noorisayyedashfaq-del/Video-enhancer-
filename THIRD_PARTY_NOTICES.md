# Third-Party Notices and License Audit (`THIRD_PARTY_NOTICES.md`)

**Application:** ClearKit (`com.aistudio.luminasr.k7m4x`)  
**Audit Date:** 2026-11-29  
**Scope:** Complete forensic license and attribution inventory across source code (`app/src/main/java/`), Android manifest and resources (`app/src/main/res/`), bundled assets (`app/src/main/assets/`), workspace media (`public/assets/`), Gradle build plugins and `releaseRuntimeClasspath` dependencies (`145` resolved artifacts), native `.so` binaries (`arm64-v8a`, `armeabi-v7a`, `x86_64`), statically linked C/C++ subcomponents, and `debugUnitTestRuntimeClasspath` test/debug dependencies (`58` additional artifacts).  
**Preserved Existing License Files:** `LICENSE-DNCNN.txt`, `LICENSE-REALESRGAN.txt`, and `THIRD_PARTY_LICENSES.md` remain unmodified in the project root.

---

## Executive Audit Summary

| Audit Metric | Count | Notes |
| --- | ---: | --- |
| **Total distinct third-party components identified** | **251** | `145` release Maven artifacts + `3` AI models (`3` model files + `1` metadata JSON) + `1` standalone NDK STL binary (`libc++_shared.so`) + `15` OpenCV statically linked native subcomponents + `13` ONNX Runtime Android statically linked native subcomponents + `4` bundled `.ttf` fonts + `5` bundled/workspace image assets + `7` Gradle build plugins + `58` test/debug-only Maven artifacts. *(Embedded sub-notices inside Google proprietary AAR `third_party_licenses.txt`—`84` unique keys—and Android OS platform APIs are also documented below.)* |
| **Total licenses verified** | **246** | Verified from local Maven POMs, embedded JAR/AAR `LICENSE`/`third_party_licenses.txt` notices, TTF `name` tables, ONNX weight forensics, binary build strings, and official upstream repositories. |
| **Components with `UNVERIFIED` licenses** | **5** | `img_video_comparison.webp` (identical to `public/assets/aistudio/video_enhancement_comparison_525605bf.webp`), `video_enhancer_logo.webp`, `ic_launcher-playstore.png`, `public/assets/aistudio/file_0000000097fc8211b844a95889728659_ace157c1.png`, and `public/assets/aistudio/IMG-20261125-WA5934_e6313875.jpg`. None carry embedded authorship or license metadata. |
| **Components requiring additional commercial authorization / special compliance** | **11** | `11` proprietary Google Play Services / AdMob / UMP / Play HSDP AARs governed by the **Android Software Development Kit License Agreement** (plus Google AdMob/Play Store policies and device CTS compatibility). *(DnCNN has been re-exported locally from MIT `cszn/KAIR` `dncnn_25.pth` with no Qualcomm AI Hub artifact used.)* |

### Critical Legal & Compliance Issues Before Google Play Store Publication

1. **No In-App Third-Party Notices Screen or Bundled Asset:** `THIRD_PARTY_NOTICES.md` exists only in the source root and is not packaged into `assets/` or rendered inside the Android UI. Apache-2.0 §4(d), MIT, BSD-2/3-Clause, MPL-2.0 (`Eigen` in ONNX Runtime), `libjpeg-turbo` / IJG (*"This software is based in part on the work of the Independent JPEG Group"*), `libpng`, `libtiff`, `zlib`, SIL OFL 1.1, and Google's embedded `third_party_licenses.txt` require retaining notices in binary distributions/documentation or in-app displays.
2. **DnCNN Provenance Resolved (`dncnn.onnx`):** Exported locally from KAIR `dncnn_25.pth` (MIT), no Qualcomm AI Hub artifact used (`dncnn.data` deleted; `0` occurrences of `qualcomm`/`aihub`/`qairt` in `dncnn.onnx`).
3. **AdMob Test Application ID in `AndroidManifest.xml`:** `app/src/main/AndroidManifest.xml` currently declares Google's sample test App ID `ca-app-pub-3940256099942544~3347511713` (and check `AdManager.kt` ad unit IDs). Production release requires a real AdMob App ID, AdMob program policy compliance, and Google Play Data Safety / UMP GDPR consent configuration.
4. **Unverified Bundled & Workspace Artwork (`UNVERIFIED`):** `app/src/main/res/drawable-nodpi/img_video_comparison.webp`, `video_enhancer_logo.webp`, and `app/src/main/ic_launcher-playstore.png` are packaged into the app/Play listing without documented license provenance; `public/assets/aistudio/IMG-20261125-WA5934_e6313875.jpg` and `file_0000000097fc8211b844a95889728659_ace157c1.png` are in workspace `public/` without license documentation. Confirm original authorship/commercial clearance before release.
5. **Mozilla Public License 2.0 (`Eigen` inside `libonnxruntime.so`):** `libonnxruntime.so` compiles `Eigen` (MPL-2.0). Commercial closed-source Android apps may bundle unmodified Eigen under MPL-2.0 §3.3 ("Larger Work"), provided recipients are informed how to obtain the Eigen/MPL-2.0 Covered Software source code and MPL-2.0 notices are preserved.
6. **Intel ITT Dual License Election (`libopencv_java4.so`):** `3rdparty/ittnotify` in OpenCV 4.12.0 is dual-licensed `GPL-2.0-only OR BSD-3-Clause`. Proprietary distribution **must** rely on the **BSD-3-Clause** election and retain Intel's copyright notice and disclaimer.

---

## 1. AI Models and ONNX Model Files

All bundled models reside under `app/src/main/assets/ai_models/`.

| Component & Version | Bundled Files & SHA-256 | Original Developer / Copyright Holder | Official Source Repository | Verified License | Commercial & Closed-Source Distribution |
| --- | --- | --- | --- | --- | --- |
| **DnCNN** (`dncnn_25.pth` / KAIR `v1.0`) | `app/src/main/assets/ai_models/denoise/dncnn.onnx` (`a27a3212f4583c19441b538820e5c00523cd080934fb289d0db2e9972d54d588`)<br>`app/src/main/assets/ai_models/denoise/metadata.json` (`63849d7c4b43b2d0b8ad0d7188e6d3879e674bc1872e6eb15294292f8d336235`) | Kai Zhang (`Copyright (c) 2019 Kai Zhang`) | `https://github.com/cszn/KAIR` (`v1.0/dncnn_25.pth`, SHA-256 `0451a70de9b672ae037270498fbb1c17a1c1c4403785df586ff65df5b858e5b0`) | **MIT License** *(Exported locally from KAIR `dncnn_25.pth` (MIT), no Qualcomm AI Hub artifact used; 34/34 FP32 tensors verified)* | **Yes** — Commercial & closed-source distribution permitted under MIT License; retain copyright and MIT notice. |
| **Real-ESRGAN** (`realesr-general-x4v3`, `v0.2.5.0`) | `app/src/main/assets/ai_models/realesrgan/realesr_general_x4v3.onnx` (`3b55a4d0ce37e1812d5306911890cd0b1f174a4adcb7bdd4ed6a6f6318b14be1`) | Xintao Wang (`Copyright (c) 2021, Xintao Wang`) | `https://github.com/xinntao/Real-ESRGAN` (`v0.2.5.0/realesr-general-x4v3.pth`, SHA-256 `8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292`) | **BSD 3-Clause License** *(101/101 tensors, `1,213,296` params verified against FP16 + `1e-7` clamp)* | **Yes** — Commercial and closed-source distribution permitted; must retain copyright notice, 3 conditions, disclaimer, and no-endorsement clause. |
| **ClearKit Adaptive 3D LUT Color Engine** *(First-Party)* | `app/src/main/java/com/example/engine/ColorGradingLutEngine.kt`, `GlesGpuImageProcessor.kt` (no external weights or dataset files) | ClearKit (First-Party Implementation) | Internal codebase (zero third-party pretrained weights) | **Proprietary / First-Party** (uses standard IEC 61966-2-1 sRGB & published CAT16 colorimetry math) | **Yes** — 100% first-party, zero third-party license or dataset burden. |

---

## 2. Machine Learning Frameworks and Runtimes

| Component & Version | Artifacts / Usage | Original Developer / Copyright Holder | Official Source Repository | Verified License | Commercial & Closed-Source Distribution |
| --- | --- | --- | --- | --- | --- |
| **Microsoft ONNX Runtime for Android** (`1.20.0`) | `com.microsoft.onnxruntime:onnxruntime-android:1.20.0`, `libonnxruntime.so`, `libonnxruntime4j_jni.so` (used in `OnnxAiInferenceEngine.kt`) | Microsoft Corporation (`Copyright (c) Microsoft Corporation`) | `https://github.com/microsoft/onnxruntime` (`https://microsoft.github.io/onnxruntime/`) | **MIT License** + `ThirdPartyNotices.txt` | **Yes** — Closed-source allowed; must include MIT notice and applicable `ThirdPartyNotices.txt` attributions (note **Eigen MPL-2.0** below). |
| **Android NNAPI (OS Runtime)** | `libneuralnetworks.so` (`NEEDED` in `libonnxruntime.so`, dynamically provided by Android OS) | Google LLC / Android Open Source Project | `https://developer.android.com/ndk/guides/neuralnetworks` | Android Platform / **Apache-2.0** & **Android SDK License** | **Yes** — System-provided runtime; not bundled in APK. |

### Verified Statically Linked C/C++ Subcomponents Inside `libonnxruntime.so` (`onnxruntime-android:1.20.0`)

Verified via ELF symbol/string inspection of `jni/arm64-v8a/libonnxruntime.so` cross-checked against the official ONNX Runtime `1.20.0` `ThirdPartyNotices.txt`:

| # | Subcomponent | Copyright Holder / Developer | Official Source | Verified License | Distribution Notes |
| ---: | --- | --- | --- | --- | --- |
| 1 | **ONNX (Open Neural Network Exchange)** | Facebook, Inc. and Microsoft Corporation | `https://github.com/onnx/onnx` | **Apache License 2.0** | Retain Apache-2.0 notice. |
| 2 | **Protocol Buffers (`protobuf`)** | Google Inc. (`Copyright 2008 Google Inc.`) | `https://github.com/protocolbuffers/protobuf` | **BSD 3-Clause License** | Retain BSD-3-Clause copyright & disclaimer. |
| 3 | **Abseil C++ (`abseil-cpp`)** | The Abseil Authors / Google LLC | `https://github.com/abseil/abseil-cpp` | **Apache License 2.0** | Retain Apache-2.0 notice. |
| 4 | **Google RE2 (`re2`)** | The RE2 Authors (`Copyright (c) 2009 The RE2 Authors`) | `https://github.com/google/re2` | **BSD 3-Clause License** | Retain BSD-3-Clause copyright & disclaimer. |
| 5 | **FlatBuffers** | Google Inc. | `https://github.com/google/flatbuffers` | **Apache License 2.0** | Retain Apache-2.0 notice. |
| 6 | **Eigen** | Eigen Authors | `https://gitlab.com/libeigen/eigen` | **Mozilla Public License Version 2.0 (MPL-2.0)** | Weak file-level copyleft. Closed-source Larger Work allowed unmodified; provide MPL-2.0 notice & source availability info (`Eigen`). |
| 7 | **google/nsync** | Google Inc. | `https://github.com/google/nsync` | **Apache License 2.0** | Retain Apache-2.0 notice. |
| 8 | **pytorch/cpuinfo** | Google LLC (`2019`), Facebook Inc. (`2017-2018`), Georgia Tech (`2012-2017`), Marat Dukhan (`2010-2012`) | `https://github.com/pytorch/cpuinfo` | **BSD 2-Clause "Simplified" License** | Retain BSD-2-Clause copyright & disclaimer. |
| 9 | **google/XNNPACK** | Facebook, Inc. (`2019+`) & Google LLC (`2019`) | `https://github.com/google/XNNPACK` | **BSD 3-Clause License** | Retain BSD-3-Clause copyright & disclaimer. |
| 10 | **nlohmann/json** | Niels Lohmann (`Copyright (c) 2013-2019 Niels Lohmann`) | `https://github.com/nlohmann/json` | **MIT License** | Retain MIT notice. |
| 11 | **dcleblanc/SafeInt** | Microsoft (`Copyright (c) 2018 Microsoft`) | `https://github.com/dcleblanc/SafeInt` | **MIT License** | Retain MIT notice. |
| 12 | **Microsoft GSL** | Microsoft Corporation (`Copyright (c) 2015 Microsoft Corporation`) | `https://github.com/microsoft/GSL` | **MIT License** | Retain MIT notice. |
| 13 | **HowardHinnant/date** | Howard Hinnant et al. (per-file authors) | `https://github.com/HowardHinnant/date` | **MIT License** | Retain MIT notice. |

*(Note: Official ONNX Runtime `1.20.0` `ThirdPartyNotices.txt` covers additional optional EPs/bindings such as `Intel MKL`, `RapidJSON` [JSON License], `Boost`, `PyTorch`, `TVM`, `TensorRT`, etc. that are NOT compiled into `onnxruntime-android`'s `libonnxruntime.so`, as confirmed by binary string scan.)*

---

## 3. Image and Video Processing Engines

| Component & Version | Files / Modules Used | Original Developer / Copyright Holder | Official Source Repository | Verified License | Commercial & Closed-Source Distribution |
| --- | --- | --- | --- | --- | --- |
| **OpenCV for Android (`4.12.0`)** | `org.opencv:opencv:4.12.0`, `libopencv_java4.so` (used in `OpenCvFrameProcessor.kt`, `MotionSmoothnessEngine.kt`, `ColorEnhancementEngine.kt`, etc.) | OpenCV Team / OpenCV Foundation | `https://github.com/opencv/opencv` (`https://opencv.org/`) | **Apache License 2.0** (+ 15 statically linked/HAL 3rdparty notices below) | **Yes** — Commercial & closed-source permitted; must retain Apache-2.0 and all bundled 3rdparty codec/HAL notices (`IJG`, `libpng`, `libtiff`, `BSD`, `zlib`). |
| **AndroidX Media3 (`1.6.1`)** | `media3-exoplayer`, `media3-ui`, `media3-common`, `media3-container`, `media3-database`, `media3-datasource`, `media3-decoder`, `media3-extractor` | The Android Open Source Project / Google LLC | `https://github.com/androidx/media` | **Apache License 2.0** | **Yes** — Closed-source allowed; retain Apache-2.0 notice. |
| **ClearKit Custom Shaders & Media Pipeline** | `GlesGpuImageProcessor.kt` (GLES 3.1 compute), `FastVideoFrameDecoder.kt`, `HardwareVideoEncoder.kt`, `AndroidMediaToolkit.kt` | First-party project code utilizing Android OS `MediaCodec` / `MediaExtractor` / `MediaMuxer` / `OpenGL ES 3.1` / `EGL` | Local project (`app/src/main/java/com/example/engine/`) | First-party code + **Android SDK License Agreement** (OS APIs) | Android OS APIs run on device; subject to Android SDK License Agreement (`compatible implementations`). |

### Verified 3rdparty Native Subcomponents Inside `libopencv_java4.so` (`opencv:4.12.0`)

Verified directly from the embedded `cv::getBuildInformation()` configuration banner in `jni/arm64-v8a/libopencv_java4.so` and `opencv/opencv` tag `4.12.0`:

| # | Subcomponent & Version | Copyright Holder / Developer | Official Source | Verified License | Distribution Notes |
| ---: | --- | --- | --- | --- | --- |
| 1 | **NVIDIA Carotene (`0.0.1` / `tegra_hal`)** | NVIDIA Corporation (`Copyright (C) 2015, NVIDIA Corporation`) | `https://github.com/opencv/opencv/tree/4.12.0/hal/carotene` | **BSD 3-Clause License** | Retain BSD-3-Clause notice. |
| 2 | **Arm KleidiCV (`0.5.0`)** | Arm Limited | `https://gitlab.arm.com/kleidi/kleidicv` | **Apache License 2.0** | Retain Apache-2.0 notice. |
| 3 | **oneAPI Threading Building Blocks (`oneTBB v2022.1`, interface `12150`)** | Intel Corporation / oneAPI Contributors | `https://github.com/oneapi-src/oneTBB` | **Apache License 2.0** | Retain Apache-2.0 notice. |
| 4 | **Intel ITT API (`ittnotify 3.25.4`)** | Intel Corporation (`Copyright (C) 2005-2019 Intel Corporation`) | `https://github.com/opencv/opencv/tree/4.12.0/3rdparty/ittnotify` | **Dual: `GPL-2.0-only OR BSD-3-Clause`** | Closed-source distribution **must elect BSD-3-Clause** and retain notice. |
| 5 | **libjpeg-turbo (`3.1.0-70`)** | Independent JPEG Group (`1991-2020`, Thomas G. Lane, Guido Vollbeding); D. R. Commander (`2009-2024`); Viktor Szathmáry (`2015`) | `https://github.com/libjpeg-turbo/libjpeg-turbo` | **IJG License + Modified BSD 3-Clause + zlib License** | **Mandatory attribution:** Documentation/notices must state: *"This software is based in part on the work of the Independent JPEG Group."* |
| 6 | **libwebp (`decoder 0x0209`, `encoder 0x020f`, `demux 0x0107`)** | Google Inc. (`Copyright (c) 2010, Google Inc.`) | `https://github.com/opencv/opencv/tree/4.12.0/3rdparty/libwebp` | **BSD 3-Clause License** | Retain BSD-3-Clause notice. |
| 7 | **libpng (`1.6.43`)** | The PNG Reference Library Authors (`1995-2024`), Cosmin Truta (`2018-2024`), Glenn Randers-Pehrson (`2000-2018`), Andreas Dilger, Guy Eric Schalnat / Group 42 | `https://github.com/opencv/opencv/tree/4.12.0/3rdparty/libpng` | **PNG Reference Library License v2** | Permissive; retain copyright notice, disclaimer, and origin statement. |
| 8 | **libtiff (`4.6.0`)** | Sam Leffler (`1988-1997`), Silicon Graphics, Inc. (`1991-1997`) | `https://github.com/opencv/opencv/tree/4.12.0/3rdparty/libtiff` | **libtiff License (BSD-like)** | Retain copyright & permission notice; no advertising endorsement using author/SGI names. |
| 9 | **OpenJPEG (`2.5.3`)** | UCL Belgium (`2002-2014`), Benoit Macq, Antonin Descampe, CNES, CS Systemes d'Information, et al. | `https://github.com/opencv/opencv/tree/4.12.0/3rdparty/openjpeg` | **BSD 2-Clause License** | Retain BSD-2-Clause notice. |
| 10 | **OpenEXR / IlmImf (`2.3.0`)** | Industrial Light & Magic (`Copyright (c) 2006, Industrial Light & Magic, a division of Lucasfilm Entertainment Company Ltd.`) | `https://github.com/opencv/opencv/tree/4.12.0/3rdparty/openexr` | **BSD 3-Clause License** | Retain BSD-3-Clause notice. |
| 11 | **Protocol Buffers (`3.19.1`)** | Google Inc. (`Copyright 2008 Google Inc.`) | `https://github.com/opencv/opencv/tree/4.12.0/3rdparty/protobuf` | **BSD 3-Clause License** | Retain BSD-3-Clause notice. |
| 12 | **FlatBuffers (`23.5.9`)** | Google Inc. | `https://github.com/opencv/opencv/tree/4.12.0/3rdparty/flatbuffers` | **Apache License 2.0** | Retain Apache-2.0 notice. |
| 13 | **ADE (`v0.1.2e`)** | OpenCV ADE Contributors | `https://github.com/opencv/ade` | **Apache License 2.0** | Retain Apache-2.0 notice. |
| 14 | **Android NDK `cpufeatures`** | The Android Open Source Project (`Copyright (C) 2016`) | `https://github.com/opencv/opencv/tree/4.12.0/3rdparty/cpufeatures` | **Apache License 2.0** | Retain Apache-2.0 notice. |
| 15 | **zlib (`1.3.0.1` header/linkage reference; dynamically linked to Android OS `libz.so`)** | Jean-loup Gailly & Mark Adler (`(C) 1995-2022`) | `https://github.com/opencv/opencv/tree/4.12.0/3rdparty/zlib` | **zlib License** | Permissive; do not misrepresent origin. |

---

## 4. Native Libraries (`.so`) and Proprietary SDKs

### 4.1 Bundled Native Shared Libraries in Release/Debug APK

The APK (`abiFilters = ["arm64-v8a", "armeabi-v7a", "x86_64"]`) packages `5` `.so` libraries per ABI (`15` `.so` entries total):

| Shared Library | Source Maven Artifact | License | Notes |
| --- | --- | --- | --- |
| `libopencv_java4.so` | `org.opencv:opencv:4.12.0` | **Apache License 2.0** (+ 15 OpenCV 3rdparty notices in §3) | OpenCV Java bindings + native C++ modules |
| `libc++_shared.so` | Bundled from `org.opencv:opencv:4.12.0` AAR (built with Android NDK `27.2.12479018` LLVM `libc++`/`libc++abi`) | **Apache License v2.0 with LLVM Exceptions** (+ UIUC/NCSA & MIT legacy notice) | `pickFirsts.add("lib/**/libc++_shared.so")` in `app/build.gradle.kts` |
| `libonnxruntime.so` | `com.microsoft.onnxruntime:onnxruntime-android:1.20.0` | **MIT License** (+ ORT `ThirdPartyNotices.txt` in §2) | Native C/C++ ONNX inference engine |
| `libonnxruntime4j_jni.so` | `com.microsoft.onnxruntime:onnxruntime-android:1.20.0` | **MIT License** | ONNX Runtime JNI bridge |
| `libandroidx.graphics.path.so` | `androidx.graphics:graphics-path:1.0.1` | **Apache License 2.0** | Jetpack Graphics Path native helper |

### 4.2 Proprietary Google SDKs (`Android Software Development Kit License`)

`11` Google AAR dependencies in `releaseRuntimeClasspath` declare the proprietary **Android Software Development Kit License** (`https://developer.android.com/studio/terms.html`), NOT Apache-2.0/MIT:

- `com.google.android.gms:play-services-ads:25.5.0` (AdMob SDK)
- `com.google.android.gms:play-services-ads-api:25.5.0`
- `com.google.android.gms:play-services-ads-identifier:18.0.0`
- `com.google.android.gms:play-services-appset:16.0.1`
- `com.google.android.gms:play-services-base:18.0.0`
- `com.google.android.gms:play-services-basement:18.9.0`
- `com.google.android.gms:play-services-measurement-base:20.1.2`
- `com.google.android.gms:play-services-measurement-sdk-api:20.1.2`
- `com.google.android.gms:play-services-tasks:18.2.0`
- `com.google.android.ump:user-messaging-platform:4.0.0` (Google UMP Consent SDK)
- `com.google.android.play:hsdp:2.0.1`

**Commercial Restrictions:** Proprietary; permitted solely for developing/distributing apps for **compatible implementations of Android** (passing Android CTS), no decompilation/reverse-engineering (§3.4), and subject to Google Play Developer Distribution Agreement, Google AdMob Policies, and privacy/consent obligations (§4.3).

**Embedded `third_party_licenses.txt` Notices Inside These 11 Release AARs (`84` unique keys):**
- **BSD 3-Clause:** `JSR 305` (`Copyright (c) 2007-2009, JSR305 expert group`), `Protocol Buffers` & `Protocol Buffers for Java` (`Copyright 2008 Google Inc.`), `chrome_sync` (`The Chromium Authors`), `kotlin` (bundled BSD-3-Clause snippet attributed to Google Inc.).
- **MIT License:** `Animal Sniffer` (`Copyright (c) 2008 Kohsuke Kawaguchi and codehaus.org`), `Checker Framework Annotations`, `Checker Framework Utilities`, `checker_framework_util` (`Copyright 2004-present by the Checker Framework developers`).
- **Apache License 2.0:** `48` `AndroidX *` modules, `Conscrypt`, `Dagger`, `Error Prone`, `ExoPlayer`, `Google Auto`, `Gson`, `Guava JDK5`, `Guava JDK7`, `HighwayHash`, `J2ObjC`, `JSR 250`, `JSR 330`, `JSpecify`, `Jakarta Inject`, `JsInterop Annotations`, `Kotlin`, `Kotlin coroutines`, `SafeParcelable library`, `Tink`, `Volley`, `android_build`, `apksig`, `archive_patcher`, `customtabsclient`, `gsfclient`, `java_annotations`, `kotlinx_atomicfu`, `kotlinx_serialization`, `mobiledatadownload`, `mp4parser`, `p2putils`.
- **Android SDK Terms:** `Android SDK Platforms`.

---

## 5. Complete Release Runtime Maven Dependencies (`145` Resolved Artifacts)

Resolved via `gradle :app:dependencies --configuration releaseRuntimeClasspath` and verified directly from Gradle cache POMs and parent POMs:

| # | Maven Coordinate | Developer / Copyright Holder | Official Repository / URL | Verified License | Commercial & Closed-Source Status |
| ---: | --- | --- | --- | --- | --- |
| 1 | `androidx.activity:activity:1.10.1` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/activity#1.10.1 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 2 | `androidx.activity:activity-compose:1.10.1` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/activity#1.10.1 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 3 | `androidx.activity:activity-ktx:1.10.1` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/activity#1.10.1 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 4 | `androidx.annotation:annotation:1.8.1` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/annotation#1.8.1 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 5 | `androidx.annotation:annotation-experimental:1.4.1` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/annotation#1.4.1 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 6 | `androidx.annotation:annotation-jvm:1.8.1` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/annotation#1.8.1 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 7 | `androidx.appcompat:appcompat-resources:1.4.1` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/appcompat#1.4.1 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 8 | `androidx.arch.core:core-common:2.2.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/arch-core#2.2.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 9 | `androidx.arch.core:core-runtime:2.2.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/arch-core#2.2.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 10 | `androidx.autofill:autofill:1.0.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 11 | `androidx.browser:browser:1.8.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/browser#1.8.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 12 | `androidx.collection:collection:1.4.2` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/collection#1.4.2 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 13 | `androidx.collection:collection-jvm:1.4.2` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/collection#1.4.2 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 14 | `androidx.collection:collection-ktx:1.4.2` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/collection#1.4.2 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 15 | `androidx.compose.animation:animation:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-animation#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 16 | `androidx.compose.animation:animation-android:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-animation#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 17 | `androidx.compose.animation:animation-core:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-animation#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 18 | `androidx.compose.animation:animation-core-android:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-animation#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 19 | `androidx.compose.foundation:foundation:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-foundation#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 20 | `androidx.compose.foundation:foundation-android:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-foundation#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 21 | `androidx.compose.foundation:foundation-layout:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-foundation#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 22 | `androidx.compose.foundation:foundation-layout-android:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-foundation#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 23 | `androidx.compose.material3:material3:1.3.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-material3#1.3.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 24 | `androidx.compose.material3:material3-android:1.3.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-material3#1.3.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 25 | `androidx.compose.material:material-icons-core:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-material#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 26 | `androidx.compose.material:material-icons-core-android:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-material#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 27 | `androidx.compose.material:material-icons-extended:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-material#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 28 | `androidx.compose.material:material-icons-extended-android:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-material#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 29 | `androidx.compose.material:material-ripple:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-material#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 30 | `androidx.compose.material:material-ripple-android:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-material#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 31 | `androidx.compose.runtime:runtime:1.7.1` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-runtime#1.7.1 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 32 | `androidx.compose.runtime:runtime-android:1.7.1` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-runtime#1.7.1 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 33 | `androidx.compose.runtime:runtime-saveable:1.7.1` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-runtime#1.7.1 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 34 | `androidx.compose.runtime:runtime-saveable-android:1.7.1` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-runtime#1.7.1 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 35 | `androidx.compose.ui:ui:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 36 | `androidx.compose.ui:ui-android:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 37 | `androidx.compose.ui:ui-geometry:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 38 | `androidx.compose.ui:ui-geometry-android:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 39 | `androidx.compose.ui:ui-graphics:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 40 | `androidx.compose.ui:ui-graphics-android:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 41 | `androidx.compose.ui:ui-text:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 42 | `androidx.compose.ui:ui-text-android:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 43 | `androidx.compose.ui:ui-tooling-preview:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 44 | `androidx.compose.ui:ui-tooling-preview-android:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 45 | `androidx.compose.ui:ui-unit:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 46 | `androidx.compose.ui:ui-unit-android:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 47 | `androidx.compose.ui:ui-util:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 48 | `androidx.compose.ui:ui-util-android:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 49 | `androidx.compose:compose-bom:2024.09.00` | The Android Open Source Project | https://developer.android.com/jetpack | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 50 | `androidx.concurrent:concurrent-futures:1.1.0` | The Android Open Source Project | https://developer.android.com/topic/libraries/architecture/index.html | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 51 | `androidx.core:core:1.18.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/core#1.18.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 52 | `androidx.core:core-ktx:1.18.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/core#1.18.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 53 | `androidx.core:core-viewtree:1.0.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/core#1.0.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 54 | `androidx.customview:customview:1.0.0` | The Android Open Source Project | http://developer.android.com/tools/extras/support-library.html | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 55 | `androidx.customview:customview-poolingcontainer:1.0.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/customview#1.0.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 56 | `androidx.datastore:datastore:1.0.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/datastore#1.0.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 57 | `androidx.datastore:datastore-core:1.0.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/datastore#1.0.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 58 | `androidx.emoji2:emoji2:1.3.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/emoji2#1.3.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 59 | `androidx.exifinterface:exifinterface:1.3.6` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/exifinterface#1.3.6 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 60 | `androidx.fragment:fragment:1.1.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 61 | `androidx.graphics:graphics-path:1.0.1` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/graphics#1.0.1 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 62 | `androidx.interpolator:interpolator:1.0.0` | The Android Open Source Project | http://developer.android.com/tools/extras/support-library.html | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 63 | `androidx.lifecycle:lifecycle-common:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 64 | `androidx.lifecycle:lifecycle-common-java8:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 65 | `androidx.lifecycle:lifecycle-common-jvm:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 66 | `androidx.lifecycle:lifecycle-livedata:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 67 | `androidx.lifecycle:lifecycle-livedata-core:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 68 | `androidx.lifecycle:lifecycle-livedata-core-ktx:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 69 | `androidx.lifecycle:lifecycle-process:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 70 | `androidx.lifecycle:lifecycle-runtime:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 71 | `androidx.lifecycle:lifecycle-runtime-android:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 72 | `androidx.lifecycle:lifecycle-runtime-compose:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 73 | `androidx.lifecycle:lifecycle-runtime-compose-android:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 74 | `androidx.lifecycle:lifecycle-runtime-ktx:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 75 | `androidx.lifecycle:lifecycle-runtime-ktx-android:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 76 | `androidx.lifecycle:lifecycle-service:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 77 | `androidx.lifecycle:lifecycle-viewmodel:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 78 | `androidx.lifecycle:lifecycle-viewmodel-android:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 79 | `androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 80 | `androidx.lifecycle:lifecycle-viewmodel-compose-android:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 81 | `androidx.lifecycle:lifecycle-viewmodel-ktx:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 82 | `androidx.lifecycle:lifecycle-viewmodel-savedstate:2.8.7` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/lifecycle#2.8.7 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 83 | `androidx.loader:loader:1.0.0` | The Android Open Source Project | http://developer.android.com/tools/extras/support-library.html | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 84 | `androidx.media3:media3-common:1.6.1` | The Android Open Source Project | https://github.com/androidx/media | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 85 | `androidx.media3:media3-container:1.6.1` | The Android Open Source Project | https://github.com/androidx/media | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 86 | `androidx.media3:media3-database:1.6.1` | The Android Open Source Project | https://github.com/androidx/media | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 87 | `androidx.media3:media3-datasource:1.6.1` | The Android Open Source Project | https://github.com/androidx/media | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 88 | `androidx.media3:media3-decoder:1.6.1` | The Android Open Source Project | https://github.com/androidx/media | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 89 | `androidx.media3:media3-exoplayer:1.6.1` | The Android Open Source Project | https://github.com/androidx/media | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 90 | `androidx.media3:media3-extractor:1.6.1` | The Android Open Source Project | https://github.com/androidx/media | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 91 | `androidx.media3:media3-ui:1.6.1` | The Android Open Source Project | https://github.com/androidx/media | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 92 | `androidx.privacysandbox.ads:ads-adservices:1.0.0-beta05` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/privacysandbox-ads#1.0.0-beta05 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 93 | `androidx.privacysandbox.ads:ads-adservices-java:1.0.0-beta05` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/privacysandbox-ads#1.0.0-beta05 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 94 | `androidx.profileinstaller:profileinstaller:1.4.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/profileinstaller#1.4.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 95 | `androidx.recyclerview:recyclerview:1.3.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/recyclerview#1.3.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 96 | `androidx.room:room-common:2.2.5` | The Android Open Source Project | https://developer.android.com/topic/libraries/architecture/index.html | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 97 | `androidx.room:room-runtime:2.2.5` | The Android Open Source Project | https://developer.android.com/topic/libraries/architecture/index.html | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 98 | `androidx.savedstate:savedstate:1.2.1` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/savedstate#1.2.1 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 99 | `androidx.savedstate:savedstate-ktx:1.2.1` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/savedstate#1.2.1 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 100 | `androidx.sqlite:sqlite:2.1.0` | The Android Open Source Project | https://developer.android.com/topic/libraries/architecture/index.html | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 101 | `androidx.sqlite:sqlite-framework:2.1.0` | The Android Open Source Project | https://developer.android.com/topic/libraries/architecture/index.html | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 102 | `androidx.startup:startup-runtime:1.1.1` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/startup#1.1.1 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 103 | `androidx.tracing:tracing:1.2.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/tracing#1.2.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 104 | `androidx.vectordrawable:vectordrawable:1.1.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 105 | `androidx.vectordrawable:vectordrawable-animated:1.1.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 106 | `androidx.versionedparcelable:versionedparcelable:1.1.1` | The Android Open Source Project | http://developer.android.com/tools/extras/support-library.html | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 107 | `androidx.viewpager:viewpager:1.0.0` | The Android Open Source Project | http://developer.android.com/tools/extras/support-library.html | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 108 | `androidx.webkit:webkit:1.12.1` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/webkit#1.12.1 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 109 | `androidx.work:work-runtime:2.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/work#2.7.0 | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 110 | `com.google.android.gms:play-services-ads:25.5.0` | Google LLC | https://maven.google.com/ (Google Mobile Ads SDK) | **Android SDK License (Proprietary)** | Restricted: Android-compatible devices only; AdMob & Play Store terms apply |
| 111 | `com.google.android.gms:play-services-ads-api:25.5.0` | Google LLC | https://maven.google.com/ | **Android SDK License (Proprietary)** | Restricted: Android-compatible devices only; AdMob & Play Store terms apply |
| 112 | `com.google.android.gms:play-services-ads-identifier:18.0.0` | Google LLC | https://maven.google.com/ | **Android SDK License (Proprietary)** | Restricted: Android-compatible devices only |
| 113 | `com.google.android.gms:play-services-appset:16.0.1` | Google LLC | https://maven.google.com/ | **Android SDK License (Proprietary)** | Restricted: Android-compatible devices only |
| 114 | `com.google.android.gms:play-services-base:18.0.0` | Google LLC | https://maven.google.com/ | **Android SDK License (Proprietary)** | Restricted: Android-compatible devices only |
| 115 | `com.google.android.gms:play-services-basement:18.9.0` | Google LLC | https://maven.google.com/ | **Android SDK License (Proprietary)** | Restricted: Android-compatible devices only |
| 116 | `com.google.android.gms:play-services-measurement-base:20.1.2` | Google LLC | https://maven.google.com/ | **Android SDK License (Proprietary)** | Restricted: Android-compatible devices only |
| 117 | `com.google.android.gms:play-services-measurement-sdk-api:20.1.2` | Google LLC | https://maven.google.com/ | **Android SDK License (Proprietary)** | Restricted: Android-compatible devices only |
| 118 | `com.google.android.gms:play-services-tasks:18.2.0` | Google LLC | https://maven.google.com/ | **Android SDK License (Proprietary)** | Restricted: Android-compatible devices only |
| 119 | `com.google.android.play:hsdp:2.0.1` | Google LLC | https://maven.google.com/ | **Android SDK License (Proprietary)** | Restricted: Android-compatible devices only |
| 120 | `com.google.android.ump:user-messaging-platform:4.0.0` | Google LLC | https://maven.google.com/ | **Android SDK License (Proprietary)** | Restricted: Android-compatible devices only |
| 121 | `com.google.code.findbugs:jsr305:3.0.2` | FindBugs / JSR-305 Expert Group | http://findbugs.sourceforge.net/ | Apache License 2.0 (POM); BSD-3-Clause (Google AAR notice) | Yes (closed-source allowed; retain notice) |
| 122 | `com.google.errorprone:error_prone_annotations:2.28.0` | Google LLC | https://github.com/google/error-prone | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 123 | `com.google.guava:failureaccess:1.0.2` | Google LLC / The Guava Authors | https://github.com/google/guava | Apache License 2.0 (via `guava-parent`) | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 124 | `com.google.guava:guava:33.3.1-android` | Google LLC / The Guava Authors | https://github.com/google/guava | Apache License 2.0 (via `guava-parent`) | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 125 | `com.google.guava:listenablefuture:9999.0-empty-to-avoid-conflict-with-guava` | Google LLC / The Guava Authors | https://github.com/google/guava | Apache License 2.0 (via `guava-parent`) | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 126 | `com.google.j2objc:j2objc-annotations:3.0.0` | Google LLC / Tom Ball | https://github.com/google/j2objc/ | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 127 | `com.microsoft.onnxruntime:onnxruntime-android:1.20.0` | Microsoft Corporation | https://github.com/microsoft/onnxruntime | **MIT License** (+ `ThirdPartyNotices.txt`) | Yes (closed-source allowed; retain MIT + `ThirdPartyNotices.txt` incl. MPL-2.0 Eigen) |
| 128 | `org.checkerframework:checker-qual:3.43.0` | Checker Framework developers | https://github.com/typetools/checker-framework | **MIT License** (`META-INF/LICENSE.txt`) | Yes (closed-source allowed; retain MIT notice) |
| 129 | `org.jetbrains.kotlin:kotlin-bom:1.8.0` | JetBrains s.r.o. / JetBrains Team | https://github.com/JetBrains/kotlin | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 130 | `org.jetbrains.kotlin:kotlin-stdlib:2.2.10` | JetBrains s.r.o. / JetBrains Team | https://github.com/JetBrains/kotlin | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 131 | `org.jetbrains.kotlin:kotlin-stdlib-common:2.2.10` | JetBrains s.r.o. / JetBrains Team | https://github.com/JetBrains/kotlin | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 132 | `org.jetbrains.kotlin:kotlin-stdlib-jdk7:1.8.20` | JetBrains s.r.o. / JetBrains Team | https://github.com/JetBrains/kotlin | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 133 | `org.jetbrains.kotlin:kotlin-stdlib-jdk8:1.8.20` | JetBrains s.r.o. / JetBrains Team | https://github.com/JetBrains/kotlin | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 134 | `org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2` | JetBrains s.r.o. / JetBrains Team | https://github.com/Kotlin/kotlinx.coroutines | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 135 | `org.jetbrains.kotlinx:kotlinx-coroutines-bom:1.10.2` | JetBrains s.r.o. / JetBrains Team | https://github.com/Kotlin/kotlinx.coroutines | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 136 | `org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.2` | JetBrains s.r.o. / JetBrains Team | https://github.com/Kotlin/kotlinx.coroutines | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 137 | `org.jetbrains.kotlinx:kotlinx-coroutines-core-jvm:1.10.2` | JetBrains s.r.o. / JetBrains Team | https://github.com/Kotlin/kotlinx.coroutines | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 138 | `org.jetbrains.kotlinx:kotlinx-serialization-bom:1.8.0` | JetBrains s.r.o. / JetBrains Team | https://github.com/Kotlin/kotlinx.serialization | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 139 | `org.jetbrains.kotlinx:kotlinx-serialization-core:1.8.0` | JetBrains s.r.o. / JetBrains Team | https://github.com/Kotlin/kotlinx.serialization | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 140 | `org.jetbrains.kotlinx:kotlinx-serialization-core-jvm:1.8.0` | JetBrains s.r.o. / JetBrains Team | https://github.com/Kotlin/kotlinx.serialization | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 141 | `org.jetbrains.kotlinx:kotlinx-serialization-json:1.8.0` | JetBrains s.r.o. / JetBrains Team | https://github.com/Kotlin/kotlinx.serialization | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 142 | `org.jetbrains.kotlinx:kotlinx-serialization-json-jvm:1.8.0` | JetBrains s.r.o. / JetBrains Team | https://github.com/Kotlin/kotlinx.serialization | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 143 | `org.jetbrains:annotations:23.0.0` | JetBrains s.r.o. / JetBrains Team | https://github.com/JetBrains/java-annotations | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 144 | `org.jspecify:jspecify:1.0.0` | JSpecify Authors / Google | https://github.com/jspecify/jspecify/ | Apache License 2.0 | Yes (closed-source allowed; retain Apache-2.0 notice) |
| 145 | `org.opencv:opencv:4.12.0` | OpenCV Team | https://github.com/opencv/opencv | Apache License 2.0 (+ 3rdparty native notices) | Yes (closed-source allowed; retain Apache-2.0 + §3 native notices) |

---

## 6. Bundled Fonts, Image Assets, and Other Project Components

### 6.1 Bundled Typography Fonts (`4` `.ttf` files in APK)

| Font File | Name & Version | Copyright Holder | Official Repository | Verified License | Distribution Notes |
| --- | --- | --- | --- | --- | --- |
| `app/src/main/res/font/inter.ttf` | **Inter** (`Version 4.001;git-66647c0bb`) | `Copyright 2016 The Inter Project Authors` | `https://github.com/rsms/inter` | **SIL Open Font License 1.1** | Free to bundle & distribute commercially; cannot sell font files standalone; retain copyright & OFL 1.1 text. |
| `app/src/main/res/font/jetbrains_mono.ttf` | **JetBrains Mono** (`Version 2.211`) | `Copyright 2020 The JetBrains Mono Project Authors` | `https://github.com/JetBrains/JetBrainsMono` | **SIL Open Font License 1.1** | Free to bundle & distribute commercially; cannot sell font files standalone; retain copyright & OFL 1.1 text. |
| `app/src/main/res/font/space_grotesk.ttf` | **Space Grotesk Light** (`Version 2.000`) | `Copyright 2020 The Space Grotesk Project Authors` | `https://github.com/floriankarsten/space-grotesk` | **SIL Open Font License 1.1** | Free to bundle & distribute commercially; cannot sell font files standalone; retain copyright & OFL 1.1 text. |
| `res/font/roboto_medium_numbers.ttf` *(bundled via `androidx.media3:media3-ui:1.6.1` AAR)* | **Roboto Medium** (`Version 2.137; 2017`) | `Copyright 2011 Google Inc. All Rights Reserved.` | `https://github.com/androidx/media` | **Apache License 2.0** | Distributed under Media3's Apache-2.0 license. |

### 6.2 Bundled and Workspace Image / Artwork Assets (`5` Components — `UNVERIFIED`)

| Asset Path | SHA-256 (prefix) & Format | In APK? | License Status | Audit Finding |
| --- | --- | :---: | --- | --- |
| `app/src/main/res/drawable-nodpi/img_video_comparison.webp` *(identical to `public/assets/aistudio/video_enhancement_comparison_525605bf.webp`)* | `525605bfe52b8bbb...`, WebP `1536x768` | Yes | **`UNVERIFIED`** | Used in `VideoEnhancerScreen.kt` UI; no copyright/license record exists in repository. |
| `app/src/main/res/drawable-nodpi/video_enhancer_logo.webp` | `5be1143163ea61e8...`, WebP `512x512` | Yes | **`UNVERIFIED`** | Used in launcher icon, splash screen, and foreground notification; no authorship/license metadata. |
| `app/src/main/ic_launcher-playstore.png` | `248003607ffc4fd2...`, PNG `512x512` | Play Listing | **`UNVERIFIED`** | Contains `date:create`/`date:modify` PNG `tEXt` timestamps (`2026-11-18`) only; no license file. |
| `public/assets/aistudio/file_0000000097fc8211b844a95889728659_ace157c1.png` | `ace157c1cf3af14b...`, PNG `1254x1254` | No | **`UNVERIFIED`** | Workspace asset only; no embedded metadata or license file. |
| `public/assets/aistudio/IMG-20261125-WA5934_e6313875.jpg` | `e6313875a9fffa80...`, JPEG `2208x1056` | No | **`UNVERIFIED`** | Workspace asset only (WhatsApp filename pattern); no embedded license file. |

### 6.3 Development-Only Workspace Assets (`.dncnn_training/`)

- `.dncnn_training/` is excluded from the Android APK. Its `cc0_manifest.json` lists training photographs sourced from Wikimedia Commons declared as **CC0 1.0 Universal** (`http://creativecommons.org/publicdomain/zero/1.0/deed.en`).

---

## 7. Build-Time Plugins and Debug/Test-Only Dependencies (Not Shipped in Release APK)

### 7.1 Gradle Build Plugins (`7` Components)

| Plugin Artifact | Developer / Organization | Official Repository / URL | Verified License |
| --- | --- | --- | --- |
| `com.android.tools.build:gradle:9.1.1` | The Android Open Source Project | https://developer.android.com/studio/build | Apache License 2.0 |
| `org.jetbrains.kotlin.plugin.compose:2.2.10` | JetBrains s.r.o. | https://kotlinlang.org/ | Apache License 2.0 |
| `org.jetbrains.kotlin.plugin.serialization:2.2.10` | JetBrains s.r.o. | https://kotlinlang.org/ | Apache License 2.0 |
| `com.google.devtools.ksp:symbol-processing-gradle-plugin:2.3.5` | Google LLC | https://goo.gle/ksp | Apache License 2.0 |
| `com.google.android.libraries.mapsplatform.secrets-gradle-plugin:2.0.1` | Google LLC | https://github.com/google/secrets-gradle-plugin | Apache License 2.0 |
| `com.google.gms:google-services:4.5.0` | Google LLC | https://developers.google.com/android/guides/google-services-plugin | Apache License 2.0 |
| `org.gradle.toolchains:foojay-resolver:1.0.0` | Gradle, Inc. / Foojay | https://github.com/gradle/foojay-toolchains | Apache License 2.0 |

### 7.2 Test and Debug-Only Maven Artifacts (`58` Resolved Artifacts Not in Release APK)

Resolved via `gradle :app:dependencies --configuration debugUnitTestRuntimeClasspath` minus `releaseRuntimeClasspath`:

| # | Maven Coordinate | Developer / Organization | Official Repository / URL | Verified License | Scope |
| ---: | --- | --- | --- | --- | --- |
| 1 | `androidx.compose.material:material-android:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-material#1.7.0 | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 2 | `androidx.compose.material:material:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-material#1.7.0 | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 3 | `androidx.compose.ui:ui-test-android:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 4 | `androidx.compose.ui:ui-test-junit4-android:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 5 | `androidx.compose.ui:ui-test-junit4:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 6 | `androidx.compose.ui:ui-test-manifest:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 7 | `androidx.compose.ui:ui-test:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 8 | `androidx.compose.ui:ui-tooling-android:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 9 | `androidx.compose.ui:ui-tooling-data-android:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 10 | `androidx.compose.ui:ui-tooling-data:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 11 | `androidx.compose.ui:ui-tooling:1.7.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/compose-ui#1.7.0 | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 12 | `androidx.concurrent:concurrent-futures-ktx:1.2.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/concurrent#1.2.0 | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 13 | `androidx.concurrent:concurrent-futures:1.2.0` | The Android Open Source Project | https://developer.android.com/jetpack/androidx/releases/concurrent#1.2.0 | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 14 | `androidx.test.espresso:espresso-core:3.5.0` | The Android Open Source Project | https://developer.android.com/testing | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 15 | `androidx.test.espresso:espresso-idling-resource:3.7.0` | The Android Open Source Project | https://developer.android.com/testing | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 16 | `androidx.test.ext:junit:1.3.0` | The Android Open Source Project | https://developer.android.com/testing | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 17 | `androidx.test.services:storage:1.6.0` | The Android Open Source Project | https://developer.android.com/testing | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 18 | `androidx.test:annotation:1.0.1` | The Android Open Source Project | https://developer.android.com/testing | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 19 | `androidx.test:core:1.7.0` | The Android Open Source Project | https://developer.android.com/testing | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 20 | `androidx.test:monitor:1.8.0` | The Android Open Source Project | https://developer.android.com/testing | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 21 | `androidx.test:runner:1.5.0` | The Android Open Source Project | https://developer.android.com/testing | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 22 | `com.almworks.sqlite4java:sqlite4java:1.0.392` | ALM Works | http://code.google.com/p/sqlite4java | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 23 | `com.google.auto.value:auto-value-annotations:1.11.0` | Google LLC | https://github.com/google/auto/tree/main/value | Apache License 2.0 (POM header) | Test/Debug-only (excluded from release APK) |
| 24 | `com.google.code.findbugs:jsr305:2.0.2` | FindBugs / JSR-305 Expert Group | http://findbugs.sourceforge.net/ | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 25 | `com.google.errorprone:error_prone_annotation:2.41.0` | Google LLC | https://github.com/google/error-prone | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 26 | `com.google.errorprone:error_prone_annotations:2.36.0` | Google LLC | https://github.com/google/error-prone | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 27 | `com.google.guava:failureaccess:1.0.3` | Google LLC | https://github.com/google/guava | Apache License 2.0 (`guava-parent`) | Test/Debug-only (excluded from release APK) |
| 28 | `com.google.guava:guava:33.4.8-jre` | Google LLC | https://github.com/google/guava | Apache License 2.0 (`guava-parent`) | Test/Debug-only (excluded from release APK) |
| 29 | `com.google.testparameterinjector:test-parameter-injector:1.18` | Google LLC | https://github.com/google/TestParameterInjector | Apache License 2.0 (POM header) | Test/Debug-only (excluded from release APK) |
| 30 | `com.ibm.icu:icu4j:77.1` | Unicode, Inc. / ICU Project | https://icu.unicode.org/ | **Unicode-3.0** | Test/Debug-only (excluded from release APK) |
| 31 | `com.squareup:javawriter:2.1.1` | Square, Inc. | http://github.com/square/javawriter/ | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 32 | `javax.annotation:javax.annotation-api:1.3.2` | Oracle / GlassFish Community | http://jcp.org/en/jsr/detail?id=250 | **CDDL + GPLv2 with classpath exception** | Test/Debug-only (excluded from release APK) |
| 33 | `javax.inject:javax.inject:1` | JSR-330 Expert Group | http://code.google.com/p/atinject/ | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 34 | `junit:junit:4.13.2` | JUnit | http://junit.org | **Eclipse Public License 1.0 (EPL-1.0)** | Test/Debug-only (excluded from release APK) |
| 35 | `org.bouncycastle:bcprov-jdk18on:1.81` | Legion of the Bouncy Castle Inc. | https://www.bouncycastle.org/download/bouncy-castle-java/ | **Bouncy Castle Licence (MIT-style)** | Test/Debug-only (excluded from release APK) |
| 36 | `org.conscrypt:conscrypt-openjdk-uber:2.5.2` | The Conscrypt Project / Google LLC | https://conscrypt.org/ | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 37 | `org.hamcrest:hamcrest-core:1.3` | Hamcrest | https://github.com/hamcrest/JavaHamcrest | **BSD 3-Clause (`hamcrest-parent`)** | Test/Debug-only (excluded from release APK) |
| 38 | `org.hamcrest:hamcrest-integration:1.3` | Hamcrest | https://github.com/hamcrest/JavaHamcrest | **BSD 3-Clause (`hamcrest-parent`)** | Test/Debug-only (excluded from release APK) |
| 39 | `org.hamcrest:hamcrest-library:1.3` | Hamcrest | https://github.com/hamcrest/JavaHamcrest | **BSD 3-Clause (`hamcrest-parent`)** | Test/Debug-only (excluded from release APK) |
| 40 | `org.jetbrains.kotlinx:kotlinx-coroutines-test-jvm:1.10.2` | JetBrains s.r.o. | https://github.com/Kotlin/kotlinx.coroutines | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 41 | `org.jetbrains.kotlinx:kotlinx-coroutines-test:1.10.2` | JetBrains s.r.o. | https://github.com/Kotlin/kotlinx.coroutines | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 42 | `org.ow2.asm:asm-commons:9.8` | OW2 Consortium | http://asm.ow2.io/ | **BSD 3-Clause** | Test/Debug-only (excluded from release APK) |
| 43 | `org.ow2.asm:asm-tree:9.8` | OW2 Consortium | http://asm.ow2.io/ | **BSD 3-Clause** | Test/Debug-only (excluded from release APK) |
| 44 | `org.ow2.asm:asm:9.8` | OW2 Consortium | http://asm.ow2.io/ | **BSD 3-Clause** | Test/Debug-only (excluded from release APK) |
| 45 | `org.robolectric:annotations:4.16.1` | Robolectric / Google LLC | https://robolectric.org | **MIT License** | Test/Debug-only (excluded from release APK) |
| 46 | `org.robolectric:junit:4.16.1` | Robolectric / Google LLC | https://robolectric.org | **MIT License** | Test/Debug-only (excluded from release APK) |
| 47 | `org.robolectric:nativeruntime-dist-compat:1.0.18` | Robolectric / Google LLC | https://source.android.com/ | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
| 48 | `org.robolectric:nativeruntime:4.16.1` | Robolectric / Google LLC | https://robolectric.org | **MIT License** | Test/Debug-only (excluded from release APK) |
| 49 | `org.robolectric:pluginapi:4.16.1` | Robolectric / Google LLC | https://robolectric.org | **MIT License** | Test/Debug-only (excluded from release APK) |
| 50 | `org.robolectric:plugins-maven-dependency-resolver:4.16.1` | Robolectric / Google LLC | https://robolectric.org | **MIT License** | Test/Debug-only (excluded from release APK) |
| 51 | `org.robolectric:resources:4.16.1` | Robolectric / Google LLC | https://robolectric.org | **MIT License** | Test/Debug-only (excluded from release APK) |
| 52 | `org.robolectric:robolectric:4.16.1` | Robolectric / Google LLC | https://robolectric.org | **MIT License** | Test/Debug-only (excluded from release APK) |
| 53 | `org.robolectric:sandbox:4.16.1` | Robolectric / Google LLC | https://robolectric.org | **MIT License** | Test/Debug-only (excluded from release APK) |
| 54 | `org.robolectric:shadowapi:4.16.1` | Robolectric / Google LLC | https://robolectric.org | **MIT License** | Test/Debug-only (excluded from release APK) |
| 55 | `org.robolectric:shadows-framework:4.16.1` | Robolectric / Google LLC | https://robolectric.org | **MIT License** | Test/Debug-only (excluded from release APK) |
| 56 | `org.robolectric:utils-reflector:4.16.1` | Robolectric / Google LLC | https://robolectric.org | **MIT License** | Test/Debug-only (excluded from release APK) |
| 57 | `org.robolectric:utils:4.16.1` | Robolectric / Google LLC | https://robolectric.org | **MIT License** | Test/Debug-only (excluded from release APK) |
| 58 | `org.yaml:snakeyaml:2.4` | SnakeYAML Authors | https://bitbucket.org/snakeyaml/snakeyaml | Apache License 2.0 | Test/Debug-only (excluded from release APK) |
---

## 8. Complete Verbatim License Texts, Copyright Notices, Conditions, and Disclaimers

All license texts below were verified directly from the project's bundled artifacts, Maven POM/AAR metadata, ONNX Runtime `1.20.0` `ThirdPartyNotices.txt`, OpenCV `4.12.0` `3rdparty/` source headers, font metadata tables, and official upstream repositories.

---

### 8.1 Apache License, Version 2.0

Applies to: **AndroidX & Jetpack libraries**, **AndroidX Media3 (`1.6.1`)**, **OpenCV (`4.12.0`)**, **Google Guava (`33.3.1-android`)**, **Error Prone**, **J2ObjC Annotations**, **JSpecify (`1.0.0`)**, **Kotlin & `kotlinx-coroutines` / `kotlinx-serialization`**, **JetBrains Annotations**, **OpenCV `KleidiCV`, `oneTBB`, `ADE`, `FlatBuffers`, `cpufeatures`**, **ONNX Runtime subcomponents `ONNX`, `abseil-cpp`, `FlatBuffers`, `nsync`**, **Android NDK `cpufeatures`**, **Gradle Build Plugins (`7`)**, and **Google AAR Apache-2.0 embedded modules**.

```text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

---

### 8.2 Apache License v2.0 with LLVM Exceptions (`libc++_shared.so`)

Applies to: **`libc++_shared.so`** (Android NDK `27.2.12479018` LLVM `libc++` / `libc++abi`, bundled via `org.opencv:opencv:4.12.0`). Governed by the Apache License 2.0 (Section 8.1) plus the following LLVM Exceptions and Legacy LLVM Notices from `llvm-project/libcxx/LICENSE.TXT`:

```text
---- LLVM Exceptions to the Apache 2.0 License ----

As an exception, if, as a result of your compiling your source code, portions
of this Software are embedded into an Object form of such source code, you
may redistribute such embedded portions in such Object form without complying
with the conditions of Sections 4(a), 4(b) and 4(d) of the License.

In addition, if you combine or link compiled forms of this Software with
software that is licensed under the GPLv2 ("Combined Software") and if a
court of competent jurisdiction determines that the patent provision (Section
3), the indemnity provision (Section 9) or other Section of the License
conflicts with the conditions of the GPLv2, you may retroactively and
prospectively choose to deem waived or otherwise exclude such Section(s) of
the License, but only in their entirety and only with respect to the Combined
Software.

==============================================================================
Software from third parties included in the LLVM Project:
==============================================================================
The LLVM Project contains third party software which is under different license
terms. All such code will be identified clearly using at least one of two
mechanisms:

1) It will be in a separate directory tree with its own `LICENSE.txt` or
   `LICENSE` file at the top containing the specific license and restrictions
   which apply to that software, or
2) It will contain specific license and restriction terms at the top of every
   file.

==============================================================================
Legacy LLVM License (https://llvm.org/docs/DeveloperPolicy.html#legacy):
==============================================================================
The libc++ library is dual licensed under both the University of Illinois
"BSD-Like" license and the MIT license.  As a user of this code you may choose
to use it under either license.  As a contributor, you agree to allow your code
to be used under both.

Full text of the relevant licenses is included below.

==============================================================================
University of Illinois/NCSA
Open Source License

Copyright (c) 2009-2019 by the contributors listed in CREDITS.TXT

All rights reserved.

Developed by:

    LLVM Team

    University of Illinois at Urbana-Champaign

    http://llvm.org

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal with
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

    * Redistributions of source code must retain the above copyright notice,
      this list of conditions and the following disclaimers.

    * Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimers in the
      documentation and/or other materials provided with the distribution.

    * Neither the names of the LLVM Team, University of Illinois at
      Urbana-Champaign, nor the names of its contributors may be used to
      endorse or promote products derived from this Software without specific
      prior written permission.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH THE
SOFTWARE.

==============================================================================

Copyright (c) 2009-2014 by the contributors listed in CREDITS.TXT

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

---

### 8.3 MIT License and Component Copyright Notices

Applies to:
- **KAIR / DnCNN (`dncnn.onnx`)** — `Copyright (c) 2019 Kai Zhang` *(Exported locally from KAIR `dncnn_25.pth` (MIT), no Qualcomm AI Hub artifact used.)*
- **Microsoft ONNX Runtime (`com.microsoft.onnxruntime:onnxruntime-android:1.20.0`)** — `Copyright (c) Microsoft Corporation`
- **Checker Framework (`org.checkerframework:checker-qual:3.43.0`)** — `Copyright 2004-present by the Checker Framework developers`
- **Animal Sniffer** *(embedded inside Google AAR `third_party_licenses.txt`)* — `Copyright (c) 2008 Kohsuke Kawaguchi and codehaus.org`
- **nlohmann/json** *(inside `libonnxruntime.so`)* — `Copyright (c) 2013-2019 Niels Lohmann`
- **dcleblanc/SafeInt** *(inside `libonnxruntime.so`)* — `Copyright (c) 2018 Microsoft`
- **Microsoft GSL** *(inside `libonnxruntime.so`)* — `Copyright (c) 2015 Microsoft Corporation. All rights reserved.`
- **HowardHinnant/date** *(inside `libonnxruntime.so`)* — per-file MIT notices (`HowardHinnant/date`)
- **Robolectric (`4.16.1`, test-only)** — `The MIT License` (`Copyright (c) 2010 Xtreme Labs and Pivotal Labs` / Robolectric contributors)

**Canonical MIT License Text (KAIR DnCNN, Microsoft ONNX Runtime, and MIT subcomponents):**

```text
MIT License

Copyright (c) 2019 Kai Zhang
Copyright (c) Microsoft Corporation
Copyright (c) 2013-2019 Niels Lohmann
Copyright (c) 2018 Microsoft
Copyright (c) 2015 Microsoft Corporation
Copyright 2004-present by the Checker Framework developers
Copyright (c) 2008 Kohsuke Kawaguchi and codehaus.org

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

**Additional Verbatim Header — `HowardHinnant/date` (from ONNX Runtime `1.20.0` `ThirdPartyNotices.txt`):**

```text
HowardHinnant/date

The source code in this project is released using the MIT License. There is no
global license for the project because each file is licensed individually with
different author names and/or dates.
If you contribute to this project, please add your name to the license of each
file you modify.  If you have already contributed to this project and forgot to
add your name to the license, please feel free to submit a new P/R to add your
name to the license in each file you modified.
For convenience, here is a copy of the MIT license found in each file except
without author names or dates:

The MIT License (MIT)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

### 8.4 BSD 3-Clause License and Component Notices

#### 8.4.1 Real-ESRGAN (`xinntao/Real-ESRGAN` — `realesr_general_x4v3.onnx`)

```text
BSD 3-Clause License

Copyright (c) 2021, Xintao Wang
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

#### 8.4.3 Protocol Buffers (`protobuf`) — Inside `libonnxruntime.so`, `libopencv_java4.so`, and Google AARs

```text
Copyright 2008 Google Inc.  All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above
copyright notice, this list of conditions and the following disclaimer
in the documentation and/or other materials provided with the
distribution.
    * Neither the name of Google Inc. nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Code generated by the Protocol Buffer compiler is owned by the owner
of the input file used when generating it.  This code is not
standalone and requires a support library to be linked with it.  This
support library is itself covered by the above license.
```

#### 8.4.4 Google `re2` (Inside `libonnxruntime.so`)

```text
Copyright (c) 2009 The RE2 Authors. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

   * Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
   * Redistributions in binary form must reproduce the above
copyright notice, this list of conditions and the following disclaimer
in the documentation and/or other materials provided with the
distribution.
   * Neither the name of Google Inc. nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

#### 8.4.5 `google/XNNPACK` (Inside `libonnxruntime.so`)

```text
BSD License

For XNNPACK software

Copyright (c) Facebook, Inc. and its affiliates. All rights reserved.
Copyright 2019 Google LLC

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

 * Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

 * Neither the name Facebook nor the names of its contributors may be used to
   endorse or promote products derived from this software without specific
   prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

#### 8.4.6 NVIDIA Carotene (`opencv/hal/carotene` Inside `libopencv_java4.so`)

```text
License Agreement
For Open Source Computer Vision Library
(3-clause BSD License)

Copyright (C) 2014-2015, NVIDIA Corporation, all rights reserved.
Third party copyrights are property of their respective owners.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

  * Redistributions of source code must retain the above copyright notice,
    this list of conditions and the following disclaimer.

  * Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution.

  * Neither the names of the copyright holders nor the names of the contributors
    may be used to endorse or promote products derived from this software
    without specific prior written permission.

This software is provided by the copyright holders and contributors "as is" and
any express or implied warranties, including, but not limited to, the implied
warranties of merchantability and fitness for a particular purpose are disclaimed.
In no event shall copyright holders or contributors be liable for any direct,
indirect, incidental, special, exemplary, or consequential damages
(including, but not limited to, procurement of substitute goods or services;
loss of use, data, or profits; or business interruption) however caused
and on any theory of liability, whether in contract, strict liability,
or tort (including negligence or otherwise) arising in any way out of
the use of this software, even if advised of the possibility of such damage.
```

#### 8.4.7 `libwebp` (Inside `libopencv_java4.so`)

```text
Copyright (c) 2010, Google Inc. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

  * Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.

  * Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in
    the documentation and/or other materials provided with the
    distribution.

  * Neither the name of Google nor the names of its contributors may
    be used to endorse or promote products derived from this software
    without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

#### 8.4.8 OpenEXR / IlmImf `2.3.0` (Inside `libopencv_java4.so`)

```text
Copyright (c) 2006, Industrial Light & Magic, a division of Lucasfilm
Entertainment Company Ltd.  Portions contributed and copyright held by
others as indicated.  All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above
      copyright notice, this list of conditions and the following
      disclaimer.
    * Redistributions in binary form must reproduce the above
      copyright notice, this list of conditions and the following
      disclaimer in the documentation and/or other materials provided with
      the distribution.
    * Neither the name of Industrial Light & Magic nor the names of
      any other contributors to this software may be used to endorse or
      promote products derived from this software without specific prior
      written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

#### 8.4.9 Intel ITT API (`3rdparty/ittnotify` `3.25.4` Inside `libopencv_java4.so`) & JSR-305 (`com.google.code.findbugs:jsr305:3.0.2`)

- **Intel ITT (`3rdparty/ittnotify`)** is dual-licensed under `SPDX-License-Identifier: GPL-2.0-only OR BSD-3-Clause` (`Copyright (C) 2005-2019 Intel Corporation`). For closed-source Android distribution, this project relies on the **BSD-3-Clause** election:

```text
Copyright (C) 2005-2019 Intel Corporation

SPDX-License-Identifier: GPL-2.0-only OR BSD-3-Clause

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

- **JSR 305** (`Copyright (c) 2007-2009, JSR305 expert group` — embedded Google AAR `third_party_licenses.txt` BSD 3-Clause notice; POM declares Apache License 2.0):

```text
Copyright (c) 2007-2009, JSR305 expert group
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice,
  this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.
* Neither the name of the JSR305 expert group nor the names of its
  contributors may be used to endorse or promote products derived from this
  software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

---

### 8.5 BSD 2-Clause License (`OpenJPEG 2.5.3` & `pytorch/cpuinfo`)

#### 8.5.1 OpenJPEG `2.5.3` (Inside `libopencv_java4.so`)

```text
The copyright in this software is being made available under the 2-clauses
BSD License, included below. This software may be subject to other third
party and contributor rights, including patent rights, and no such rights
are granted under this license.

Copyright (c) 2002-2014, Universite catholique de Louvain (UCL), Belgium
Copyright (c) 2002-2014, Professor Benoit Macq
Copyright (c) 2003-2014, Antonin Descampe
Copyright (c) 2003-2009, Francois-Olivier Devaux
Copyright (c) 2005, Herve Drolon, FreeImage Team
Copyright (c) 2002-2003, Yannick Verschueren
Copyright (c) 2001-2003, David Janssens
Copyright (c) 2011-2012, Centre National d'Etudes Spatiales (CNES), France
Copyright (c) 2012, CS Systemes d'Information, France

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:
1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS `AS IS'
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

#### 8.5.2 `pytorch/cpuinfo` (Inside `libonnxruntime.so`)

```text
BSD 2-Clause "Simplified" License
https://github.com/pytorch/cpuinfo

Copyright (c) 2019 Google LLC
Copyright (c) 2017-2018 Facebook Inc.
Copyright (C) 2012-2017 Georgia Institute of Technology
Copyright (C) 2010-2012 Marat Dukhan
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

---

### 8.6 Mozilla Public License Version 2.0 (`Eigen` Inside `libonnxruntime.so`)

Unmodified Eigen source code is available at `https://gitlab.com/libeigen/eigen` (and Microsoft's ONNX Runtime source archive at `https://github.com/microsoft/onnxruntime`). Under MPL-2.0 §3.3, ClearKit may distribute the unmodified Covered Software (`Eigen` compiled into `libonnxruntime.so`) inside a proprietary Larger Work provided recipients receive this license text and source availability notice:

```text
Mozilla Public License Version 2.0
==================================

1. Definitions
--------------

1.1. "Contributor"
    means each individual or legal entity that creates, contributes to
    the creation of, or owns Covered Software.

1.2. "Contributor Version"
    means the combination of the Contributions of others (if any) used
    by a Contributor and that particular Contributor's Contribution.

1.3. "Contribution"
    means Covered Software of a particular Contributor.

1.4. "Covered Software"
    means Source Code Form to which the initial Contributor has attached
    the notice in Exhibit A, the Executable Form of such Source Code
    Form, and Modifications of such Source Code Form, in each case
    including portions thereof.

1.5. "Incompatible With Secondary Licenses"
    means

    (a) that the initial Contributor has attached the notice described
        in Exhibit B to the Covered Software; or

    (b) that the Covered Software was made available under the terms of
        version 1.1 or earlier of the License, but not also under the
        terms of a Secondary License.

1.6. "Executable Form"
    means any form of the work other than Source Code Form.

1.7. "Larger Work"
    means a work that combines Covered Software with other material, in
    a separate file or files, that is not Covered Software.

1.8. "License"
    means this document.

1.9. "Licensable"
    means having the right to grant, to the maximum extent possible,
    whether at the time of the initial grant or subsequently, any and
    all of the rights conveyed by this License.

1.10. "Modifications"
    means any of the following:

    (a) any file in Source Code Form that results from an addition to,
        deletion from, or modification of the contents of Covered
        Software; or

    (b) any new file in Source Code Form that contains any Covered
        Software.

1.11. "Patent Claims" of a Contributor
    means any patent claim(s), including without limitation, method,
    process, and apparatus claims, in any patent Licensable by such
    Contributor that would be infringed, but for the grant of the
    License, by the making, using, selling, offering for sale, having
    made, import, or transfer of either its Contributions or its
    Contributor Version.

1.12. "Secondary License"
    means either the GNU General Public License, Version 2.0, the GNU
    Lesser General Public License, Version 2.1, the GNU Affero General
    Public License, Version 3.0, or any later versions of those
    licenses.

1.13. "Source Code Form"
    means the form of the work preferred for making modifications.

1.14. "You" (or "Your")
    means an individual or a legal entity exercising rights under this
    License. For legal entities, "You" includes any entity that
    controls, is controlled by, or is under common control with You. For
    purposes of this definition, "control" means (a) the power, direct
    or indirect, to cause the direction or management of such entity,
    whether by contract or otherwise, or (b) ownership of more than
    fifty percent (50%) of the outstanding shares or beneficial
    ownership of such entity.

2. License Grants and Conditions
--------------------------------

2.1. Grants

Each Contributor hereby grants You a world-wide, royalty-free,
non-exclusive license:

(a) under intellectual property rights (other than patent or trademark)
    Licensable by such Contributor to use, reproduce, make available,
    modify, display, perform, distribute, and otherwise exploit its
    Contributions, either on an unmodified basis, with Modifications, or
    as part of a Larger Work; and

(b) under Patent Claims of such Contributor to make, use, sell, offer
    for sale, have made, import, and otherwise transfer either its
    Contributions or its Contributor Version.

2.2. Effective Date

The licenses granted in Section 2.1 with respect to any Contribution
become effective for each Contribution on the date the Contributor first
distributes such Contribution.

2.3. Limitations on Grant Scope

The licenses granted in this Section 2 are the only rights granted under
this License. No additional rights or licenses will be implied from the
distribution or licensing of Covered Software under this License.
Notwithstanding Section 2.1(b) above, no patent license is granted by a
Contributor:

(a) for any code that a Contributor has removed from Covered Software;
    or

(b) for infringements caused by: (i) Your and any other third party's
    modifications of Covered Software, or (ii) the combination of its
    Contributions with other software (except as part of its Contributor
    Version); or

(c) under Patent Claims infringed by Covered Software in the absence of
    its Contributions.

This License does not grant any rights in the trademarks, service marks,
or logos of any Contributor (except as may be necessary to comply with
the notice requirements in Section 3.4).

2.4. Subsequent Licenses

No Contributor makes additional grants as a result of Your choice to
distribute the Covered Software under a subsequent version of this
License (see Section 10.2) or under the terms of a Secondary License (if
permitted under the terms of Section 3.3).

2.5. Representation

Each Contributor represents that the Contributor believes its
Contributions are its original creation(s) or it has sufficient rights
to grant the rights to its Contributions conveyed by this License.

2.6. Fair Use

This License is not intended to limit any rights You have under
applicable copyright doctrines of fair use, fair dealing, or other
equivalents.

2.7. Conditions

Sections 3.1, 3.2, 3.3, and 3.4 are conditions of the licenses granted
in Section 2.1.

3. Responsibilities
-------------------

3.1. Distribution of Source Code Form

All distribution of Covered Software in Source Code Form, including any
Modifications that You create or to which You contribute, must be under
the terms of this License. You must inform recipients that the Source
Code Form of the Covered Software is governed by the terms of this
License, and how they can obtain a copy of this License. You may not
attempt to alter or restrict the recipients' rights in the Source Code
Form.

3.2. Distribution of Executable Form

If You distribute Covered Software in Executable Form then:

(a) such Covered Software must also be made available in Source Code
    Form, as described in Section 3.1, and You must inform recipients of
    the Executable Form how they can obtain a copy of such Source Code
    Form by reasonable means in a timely manner, at a charge no more
    than the cost of distribution to the recipient; and

(b) You may distribute such Executable Form under the terms of this
    License, or sublicense it under different terms, provided that the
    license for the Executable Form does not attempt to limit or alter
    the recipients' rights in the Source Code Form under this License.

3.3. Distribution of a Larger Work

You may create and distribute a Larger Work under terms of Your choice,
provided that You also comply with the requirements of this License for
the Covered Software. If the Larger Work is a combination of Covered
Software with a work governed by one or more Secondary Licenses, and the
Covered Software is not Incompatible With Secondary Licenses, this
License permits You to additionally distribute such Covered Software
under the terms of such Secondary License(s), so that the recipient of
the Larger Work may, at their option, further distribute the Covered
Software under the terms of either this License or such Secondary
License(s).

3.4. Notices

You may not remove or alter the substance of any license notices
(including copyright notices, patent notices, disclaimers of warranty,
or limitations of liability) contained within the Source Code Form of the
Covered Software, except that You may alter any license notices to the
extent required to remedy known factual inaccuracies.

3.5. Application of Additional Terms

You may not offer or impose any terms on any Covered Software that
alter or restrict the terms of this License or the recipients' rights
hereunder, except as expressly permitted in this License.

4. Inability to Comply Due to Statute or Regulation
---------------------------------------------------

If it is impossible for You to comply with any of the terms of this
License with respect to some or all of the Covered Software due to
statute, judicial order, or regulation then You must: (a) comply with
the terms of this License to the maximum extent possible; and (b)
describe the limitations and the code they affect. Such description must
be placed in a text file included with all distributions of the Covered
Software under this License. Except to the extent prohibited by statute
or regulation, such description must be sufficiently detailed for a
recipient of ordinary skill to be able to understand it.

5. Termination
--------------

5.1. The rights granted under this License will terminate automatically
if You fail to comply with any of its terms. However, if You become
compliant, then the rights granted under this License from a particular
Contributor are reinstated (a) provisionally, unless and until such
Contributor explicitly and finally terminates Your grants, and (b) on an
ongoing basis, if such Contributor fails to notify You of the
non-compliance by some reasonable means prior to 60 days after You have
come back into compliance. Moreover, Your grants from a particular
Contributor are reinstated on an ongoing basis if such Contributor
notifies You of the non-compliance by some reasonable means, this is the
first time You have received notice of non-compliance with this License
from such Contributor, and You become compliant prior to 30 days after
Your receipt of the notice.

5.2. If You initiate litigation against any entity by asserting a patent
infringement claim (excluding declaratory judgment actions,
counter-claims, and cross-claims) alleging that a Contributor Version
directly or indirectly infringes any patent, then the rights granted to
You by any and all Contributors for the Covered Software under Section
2.1 of this License shall terminate.

5.3. In the event of termination under Sections 5.1 or 5.2 above, all
end user license agreements (excluding distributors and resellers) which
have been validly granted by You or Your distributors under this License
prior to termination shall survive termination.

************************************************************************
*                                                                      *
*  6. Disclaimer of Warranty                                           *
*  -------------------------                                           *
*                                                                      *
*  Covered Software is provided under this License on an "as is"       *
*  basis, without warranty of any kind, either expressed, implied, or  *
*  statutory, including, without limitation, warranties that the       *
*  Covered Software is free of defects, merchantable, fit for a        *
*  particular purpose or non-infringing. The entire risk as to the     *
*  quality and performance of the Covered Software is with You.        *
*  Should any Covered Software prove defective in any respect, You     *
*  (not any Contributor) assume the cost of any necessary servicing,   *
*  repair, or correction. This disclaimer of warranty constitutes an   *
*  essential part of this License. No use of any Covered Software is   *
*  authorized under this License except under this disclaimer.         *
*                                                                      *
************************************************************************

************************************************************************
*                                                                      *
*  7. Limitation of Liability                                          *
*  --------------------------                                          *
*                                                                      *
*  Under no circumstances and under no legal theory, whether tort      *
*  (including negligence), contract, or otherwise, shall any           *
*  Contributor, or anyone who distributes Covered Software as          *
*  permitted above, be liable to You for any direct, indirect,         *
*  special, incidental, or consequential damages of any character      *
*  including, without limitation, damages for lost profits, loss of    *
*  goodwill, work stoppage, computer failure or malfunction, or any    *
*  and all other commercial damages or losses, even if such party      *
*  shall have been informed of the possibility of such damages. This   *
*  limitation of liability shall not apply to liability for death or   *
*  personal injury resulting from such party's negligence to the       *
*  extent applicable law prohibits such limitation. Some               *
*  jurisdictions do not allow the exclusion or limitation of           *
*  incidental or consequential damages, so this exclusion and          *
*  limitation may not apply to You.                                    *
*                                                                      *
************************************************************************

8. Litigation
-------------

Any litigation relating to this License may be brought only in the
courts of a jurisdiction where the defendant maintains its principal
place of business and such litigation shall be governed by laws of that
jurisdiction, without reference to its conflict-of-law provisions.
Nothing in this Section shall prevent a party's ability to bring
cross-claims or counter-claims.

9. Miscellaneous
----------------

This License represents the complete agreement concerning the subject
matter hereof. If any provision of this License is held to be
unenforceable, such provision shall be reformed only to the extent
necessary to make it enforceable. Any law or regulation which provides
that the language of a contract shall be construed against the drafter
shall not be used to construe this License against a Contributor.

10. Versions of the License
---------------------------

10.1. New Versions

Mozilla Foundation is the license steward. Except as provided in Section
10.3, no one other than the license steward has the right to modify or
publish new versions of this License. Each version will be given a
distinguishing version number.

10.2. Effect of New Versions

You may distribute the Covered Software under the terms of the version
of the License under which You originally received the Covered Software,
or under the terms of any subsequent version published by the license
steward.

10.3. Modified Versions

If you create software not governed by this License, and you want to
create a new license for such software, you may create and use a
modified version of this License if you rename the license and remove
any references to the name of the license steward (except to note that
such modified license differs from this License).

10.4. Distributing Source Code Form that is Incompatible With Secondary
Licenses

If You choose to distribute Source Code Form that is Incompatible With
Secondary Licenses under the terms of this version of the License, the
notice described in Exhibit B of this License must be attached.

Exhibit A - Source Code Form License Notice
-------------------------------------------

  This Source Code Form is subject to the terms of the Mozilla Public
  License, v. 2.0. If a copy of the MPL was not distributed with this
  file, You can obtain one at http://mozilla.org/MPL/2.0/.

If it is not possible or desirable to put the notice in a particular
file, then You may include the notice in a location (such as a LICENSE
file in a relevant directory) where a recipient would be likely to look
for such a notice.

You may add additional accurate notices of copyright ownership.

Exhibit B - "Incompatible With Secondary Licenses" Notice
---------------------------------------------------------

  This Source Code Form is "Incompatible With Secondary Licenses", as
  defined by the Mozilla Public License, v. 2.0.
```

---

### 8.7 `libjpeg-turbo` (`3.1.0-70` Inside `libopencv_java4.so`) — `LICENSE.md` & Independent JPEG Group (`IJG`) Terms

```text
libjpeg-turbo Licenses
======================

libjpeg-turbo is covered by two compatible BSD-style open source licenses:

- The IJG (Independent JPEG Group) License, which is listed in
  [README.ijg](README.ijg)

  This license applies to the libjpeg API library and associated programs,
  including any code inherited from libjpeg and any modifications to that
  code.  Note that the libjpeg-turbo SIMD source code bears the
  [zlib License](https://opensource.org/licenses/Zlib), but in the context of
  the overall libjpeg API library, the terms of the zlib License are subsumed
  by the terms of the IJG License.

- The Modified (3-clause) BSD License, which is listed below

  This license applies to the TurboJPEG API library and associated programs, as
  well as the build system.  Note that the TurboJPEG API library wraps the
  libjpeg API library, so in the context of the overall TurboJPEG API library,
  both the terms of the IJG License and the terms of the Modified (3-clause)
  BSD License apply.


Complying with the libjpeg-turbo Licenses
=========================================

This section provides a roll-up of the libjpeg-turbo licensing terms, to the
best of our understanding.  This is not a license in and of itself.  It is
intended solely for clarification.

1.  If you are distributing a modified version of the libjpeg-turbo source,
    then:
    1.  You cannot alter or remove any existing copyright or license notices
        from the source.

        **Origin**
        - Clause 1 of the IJG License
        - Clause 1 of the Modified BSD License
        - Clauses 1 and 3 of the zlib License

    2.  You must add your own copyright notice to the header of each source
        file you modified, so others can tell that you modified that file.  (If
        there is not an existing copyright header in that file, then you can
        simply add a notice stating that you modified the file.)

        **Origin**
        - Clause 1 of the IJG License
        - Clause 2 of the zlib License

    3.  You must include the IJG README file, and you must not alter any of the
        copyright or license text in that file.

        **Origin**
        - Clause 1 of the IJG License

2.  If you are distributing only libjpeg-turbo binaries without the source, or
    if you are distributing an application that statically links with
    libjpeg-turbo, then:
    1.  Your product documentation must include a message stating:

        This software is based in part on the work of the Independent JPEG
        Group.

        **Origin**
        - Clause 2 of the IJG license

    2.  If your binary distribution includes or uses the TurboJPEG API, then
        your product documentation must include the text of the Modified BSD
        License (see below.)

        **Origin**
        - Clause 2 of the Modified BSD License

3.  You cannot use the name of the IJG or The libjpeg-turbo Project or the
    contributors thereof in advertising, publicity, etc.

    **Origin**
    - IJG License
    - Clause 3 of the Modified BSD License

4.  The IJG and The libjpeg-turbo Project do not warrant libjpeg-turbo to be
    free of defects, nor do we accept any liability for undesirable
    consequences resulting from your use of the software.

    **Origin**
    - IJG License
    - Modified BSD License
    - zlib License


The Modified (3-clause) BSD License
===================================

Copyright (C)2009-2024 D. R. Commander.  All Rights Reserved.
Copyright (C)2015 Viktor Szathmáry.  All Rights Reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

- Redistributions of source code must retain the above copyright notice,
  this list of conditions and the following disclaimer.
- Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.
- Neither the name of the libjpeg-turbo Project nor the names of its
  contributors may be used to endorse or promote products derived from this
  software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS",
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.


Why Two Licenses?
=================

The zlib License could have been used instead of the Modified (3-clause) BSD
License, and since the IJG License effectively subsumes the distribution
conditions of the zlib License, this would have effectively placed
libjpeg-turbo binary distributions under the IJG License.  However, the IJG
License specifically refers to the Independent JPEG Group and does not extend
attribution and endorsement protections to other entities.  Thus, it was
desirable to choose a license that granted us the same protections for new code
that were granted to the IJG for code derived from their software.
```

**Independent JPEG Group (`README.ijg` — `LEGAL ISSUES`):**

```text
LEGAL ISSUES
============

In plain English:

1. We don't promise that this software works.  (But if you find any bugs,
   please let us know!)
2. You can use this software for whatever you want.  You don't have to pay us.
3. You may not pretend that you wrote this software.  If you use it in a
   program, you must acknowledge somewhere in your documentation that
   you've used the IJG code.

In legalese:

The authors make NO WARRANTY or representation, either express or implied,
with respect to this software, its quality, accuracy, merchantability, or
fitness for a particular purpose.  This software is provided "AS IS", and you,
its user, assume the entire risk as to its quality and accuracy.

This software is copyright (C) 1991-2020, Thomas G. Lane, Guido Vollbeding.
All Rights Reserved except as specified below.

Permission is hereby granted to use, copy, modify, and distribute this
software (or portions thereof) for any purpose, without fee, subject to these
conditions:
(1) If any part of the source code for this software is distributed, then this
README file must be included, with this copyright and no-warranty notice
unaltered; and any additions, deletions, or changes to the original files
must be clearly indicated in accompanying documentation.
(2) If only executable code is distributed, then the accompanying
documentation must state that "this software is based in part on the work of
the Independent JPEG Group".
(3) Permission for use of this software is granted only if the user accepts
full responsibility for any undesirable consequences; the authors accept
NO LIABILITY for damages of any kind.

These conditions apply to any software derived from or based on the IJG code,
not just to the unmodified library.  If you use our work, you ought to
acknowledge us.

Permission is NOT granted for the use of any IJG author's name or company name
in advertising or publicity relating to this software or products derived from
it.  This software may be referred to only as "the Independent JPEG Group's
software".

We specifically permit and encourage the use of this software as the basis of
commercial products, provided that all warranty or liability claims are
assumed by the product vendor.
```

> **Mandatory Attribution Statement:** This software is based in part on the work of the Independent JPEG Group.

---

### 8.8 `libpng` (`1.6.43` Inside `libopencv_java4.so`) — PNG Reference Library License

```text
COPYRIGHT NOTICE, DISCLAIMER, and LICENSE
=========================================

PNG Reference Library License version 2
---------------------------------------

 * Copyright (c) 1995-2024 The PNG Reference Library Authors.
 * Copyright (c) 2018-2024 Cosmin Truta.
 * Copyright (c) 2000-2002, 2004, 2006-2018 Glenn Randers-Pehrson.
 * Copyright (c) 1996-1997 Andreas Dilger.
 * Copyright (c) 1995-1996 Guy Eric Schalnat, Group 42, Inc.

The software is supplied "as is", without warranty of any kind,
express or implied, including, without limitation, the warranties
of merchantability, fitness for a particular purpose, title, and
non-infringement.  In no event shall the Copyright owners, or
anyone distributing the software, be liable for any damages or
other liability, whether in contract, tort or otherwise, arising
from, out of, or in connection with the software, or the use or
other dealings in the software, even if advised of the possibility
of such damage.

Permission is hereby granted to use, copy, modify, and distribute
this software, or portions hereof, for any purpose, without fee,
subject to the following restrictions:

 1. The origin of this software must not be misrepresented; you
    must not claim that you wrote the original software.  If you
    use this software in a product, an acknowledgment in the product
    documentation would be appreciated, but is not required.

 2. Altered source versions must be plainly marked as such, and must
    not be misrepresented as being the original software.

 3. This Copyright notice may not be removed or altered from any
    source or altered source distribution.


PNG Reference Library License version 1 (for libpng 0.5 through 1.6.35)
-----------------------------------------------------------------------

libpng versions 1.0.7, July 1, 2000, through 1.6.35, July 15, 2018 are
Copyright (c) 2000-2002, 2004, 2006-2018 Glenn Randers-Pehrson, are
derived from libpng-1.0.6, and are distributed according to the same
disclaimer and license as libpng-1.0.6 with the following individuals
added to the list of Contributing Authors:

    Simon-Pierre Cadieux
    Eric S. Raymond
    Mans Rullgard
    Cosmin Truta
    Gilles Vollant
    James Yu
    Mandar Sahastrabuddhe
    Google Inc.
    Vadim Barkov

and with the following additions to the disclaimer:

    There is no warranty against interference with your enjoyment of
    the library or against infringement.  There is no warranty that our
    efforts or the library will fulfill any of your particular purposes
    or needs.  This library is provided with all faults, and the entire
    risk of satisfactory quality, performance, accuracy, and effort is
    with the user.

Some files in the "contrib" directory and some configure-generated
files that are distributed with libpng have other copyright owners, and
are released under other open source licenses.

libpng versions 0.97, January 1998, through 1.0.6, March 20, 2000, are
Copyright (c) 1998-2000 Glenn Randers-Pehrson, are derived from
libpng-0.96, and are distributed according to the same disclaimer and
license as libpng-0.96, with the following individuals added to the list
of Contributing Authors:

    Tom Lane
    Glenn Randers-Pehrson
    Willem van Schaik

libpng versions 0.89, June 1996, through 0.96, May 1997, are
Copyright (c) 1996-1997 Andreas Dilger, are derived from libpng-0.88,
and are distributed according to the same disclaimer and license as
libpng-0.88, with the following individuals added to the list of
Contributing Authors:

    John Bowler
    Kevin Bracey
    Sam Bushell
    Magnus Holmgren
    Greg Roelofs
    Tom Tanner

Some files in the "scripts" directory have other copyright owners,
but are released under this license.

libpng versions 0.5, May 1995, through 0.88, January 1996, are
Copyright (c) 1995-1996 Guy Eric Schalnat, Group 42, Inc.

For the purposes of this copyright and license, "Contributing Authors"
is defined as the following set of individuals:

    Andreas Dilger
    Dave Martindale
    Guy Eric Schalnat
    Paul Schmidt
    Tim Wegner

The PNG Reference Library is supplied "AS IS".  The Contributing
Authors and Group 42, Inc. disclaim all warranties, expressed or
implied, including, without limitation, the warranties of
merchantability and of fitness for any purpose.  The Contributing
Authors and Group 42, Inc. assume no liability for direct, indirect,
incidental, special, exemplary, or consequential damages, which may
result from the use of the PNG Reference Library, even if advised of
the possibility of such damage.

Permission is hereby granted to use, copy, modify, and distribute this
source code, or portions hereof, for any purpose, without fee, subject
to the following restrictions:

 1. The origin of this software must not be misrepresented.

 2. Altered versions must be plainly marked as such and must not
    be misrepresented as being the original source.

 3. This Copyright notice may not be removed or altered from any
    source or altered source distribution.

The Contributing Authors and Group 42, Inc. specifically permit,
without fee, and encourage the use of this source code as a component
to supporting the PNG file format in commercial products.  If you use
this source code in a product, acknowledgment is not required but would
be appreciated.
```

---

### 8.9 `libtiff` License (`4.6.0` Inside `libopencv_java4.so`)

```text
Copyright (c) 1988-1997 Sam Leffler
Copyright (c) 1991-1997 Silicon Graphics, Inc.

Permission to use, copy, modify, distribute, and sell this software and
its documentation for any purpose is hereby granted without fee, provided
that (i) the above copyright notices and this permission notice appear in
all copies of the software and related documentation, and (ii) the names of
Sam Leffler and Silicon Graphics may not be used in any advertising or
publicity relating to the software without the specific, prior written
permission of Sam Leffler and Silicon Graphics.

THE SOFTWARE IS PROVIDED "AS-IS" AND WITHOUT WARRANTY OF ANY KIND,
EXPRESS, IMPLIED OR OTHERWISE, INCLUDING WITHOUT LIMITATION, ANY
WARRANTY OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.

IN NO EVENT SHALL SAM LEFFLER OR SILICON GRAPHICS BE LIABLE FOR
ANY SPECIAL, INCIDENTAL, INDIRECT OR CONSEQUENTIAL DAMAGES OF ANY KIND,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER OR NOT ADVISED OF THE POSSIBILITY OF DAMAGE, AND ON ANY THEORY OF
LIABILITY, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE
OF THIS SOFTWARE.
```

---

### 8.10 `zlib` License (`1.3.0.1` Referenced in OpenCV Build)

```text
Copyright notice:

 (C) 1995-2022 Jean-loup Gailly and Mark Adler

  This software is provided 'as-is', without any express or implied
  warranty.  In no event will the authors be held liable for any damages
  arising from the use of this software.

  Permission is granted to anyone to use this software for any purpose,
  including commercial applications, and to alter it and redistribute it
  freely, subject to the following restrictions:

  1. The origin of this software must not be misrepresented; you must not
     claim that you wrote the original software. If you use this software
     in a product, an acknowledgment in the product documentation would be
     appreciated but is not required.
  2. Altered source versions must be plainly marked as such, and must not be
     misrepresented as being the original software.
  3. This notice may not be removed or altered from any source distribution.

  Jean-loup Gailly        Mark Adler
  jloup@gzip.org          madler@alumni.caltech.edu
```

---

### 8.11 SIL Open Font License, Version 1.1 (`Inter`, `JetBrains Mono`, `Space Grotesk`)

Applies to:
- **`app/src/main/res/font/inter.ttf`** (`Version 4.001;git-66647c0bb`) — `Copyright 2016 The Inter Project Authors (https://github.com/rsms/inter)`
- **`app/src/main/res/font/jetbrains_mono.ttf`** (`Version 2.211`) — `Copyright 2020 The JetBrains Mono Project Authors (https://github.com/JetBrains/JetBrainsMono)` *(Reserved Font Name: JetBrains Mono)*
- **`app/src/main/res/font/space_grotesk.ttf`** (`Version 2.000`) — `Copyright 2020 The Space Grotesk Project Authors (https://github.com/floriankarsten/space-grotesk)`

```text
Copyright (c) 2016 The Inter Project Authors (https://github.com/rsms/inter)
Copyright (c) 2020 The JetBrains Mono Project Authors (https://github.com/JetBrains/JetBrainsMono)
Copyright (c) 2020 The Space Grotesk Project Authors (https://github.com/floriankarsten/space-grotesk)

This Font Software is licensed under the SIL Open Font License, Version 1.1.
This license is copied below, and is also available with a FAQ at:
http://scripts.sil.org/OFL


-----------------------------------------------------------
SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
-----------------------------------------------------------

PREAMBLE
The goals of the Open Font License (OFL) are to stimulate worldwide
development of collaborative font projects, to support the font creation
efforts of academic and linguistic communities, and to provide a free and
open framework in which fonts may be shared and improved in partnership
with others.

The OFL allows the licensed fonts to be used, studied, modified and
redistributed freely as long as they are not sold by themselves. The
fonts, including any derivative works, can be bundled, embedded,
redistributed and/or sold with any software provided that any reserved
names are not used by derivative works. The fonts and derivatives,
however, cannot be released under any other type of license. The
requirement for fonts to remain under this license does not apply
to any document created using the fonts or their derivatives.

DEFINITIONS
"Font Software" refers to the set of files released by the Copyright
Holder(s) under this license and clearly marked as such. This may
include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the
copyright statement(s).

"Original Version" refers to the collection of Font Software components as
distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting,
or substituting -- in part or in whole -- any of the components of the
Original Version, by changing formats or by porting the Font Software to a
new environment.

"Author" refers to any designer, engineer, programmer, technical
writer or other person who contributed to the Font Software.

PERMISSION AND CONDITIONS
Permission is hereby granted, free of charge, to any person obtaining
a copy of the Font Software, to use, study, copy, merge, embed, modify,
redistribute, and sell modified and unmodified copies of the Font
Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components,
in Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled,
redistributed and/or sold with any software, provided that each copy
contains the above copyright notice and this license. These can be
included either as stand-alone text files, human-readable headers or
in the appropriate machine-readable metadata fields within text or
binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font
Name(s) unless explicit written permission is granted by the corresponding
Copyright Holder. This restriction only applies to the primary font name as
presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
Software shall not be used to promote, endorse or advertise any
Modified Version, except to acknowledge the contribution(s) of the
Copyright Holder(s) and the Author(s) or with their explicit written
permission.

5) The Font Software, modified or unmodified, in part or in whole,
must be distributed entirely under this license, and must not be
distributed under any other license. The requirement for fonts to
remain under this license does not apply to any document created
using the Font Software.

TERMINATION
This license becomes null and void if any of the above conditions are
not met.

DISCLAIMER
THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR INABILITY
TO USE THE FONT SOFTWARE OR FROM OTHER DEALINGS IN THE FONT SOFTWARE.
```

---

### 8.12 Android Software Development Kit License Agreement (Google Mobile Ads SDK, UMP SDK, Play HSDP, and Android SDK APIs)

Applies to the `11` proprietary Google AARs listed in Section 4.2 (`com.google.android.gms:play-services-*`, `com.google.android.ump:user-messaging-platform:4.0.0`, `com.google.android.play:hsdp:2.0.1`) and Android SDK platform APIs.

```text
This is the Android Software Development Kit License Agreement

1. Introduction

1.1 The Android Software Development Kit (referred to in the License Agreement
as the "SDK" and specifically including the Android system files, packaged APIs,
and Google APIs add-ons) is licensed to you subject to the terms of the License
Agreement. The License Agreement forms a legally binding contract between you
and Google in relation to your use of the SDK.

1.2 "Android" means the Android software stack for devices, as made available
under the Android Open Source Project, which is located at the following URL:
https://source.android.com , as updated from time to time.

1.3 A "compatible implementation" means any Android device that (i) complies
with the Android Compatibility Definition document, which can be found at the
Android compatibility website (https://source.android.com/compatibility) and
which may be updated from time to time; and (ii) successfully passes the
Android Compatibility Test Suite (CTS).

1.4 "Google" means Google LLC, organized under the laws of the State of
Delaware, USA, and operating under the laws of the USA with principal place of
business at 1600 Amphitheatre Parkway, Mountain View, CA 94043, USA.

2. Accepting this License Agreement

2.1 In order to use the SDK, you must first agree to the License Agreement. You
may not use the SDK if you do not accept the License Agreement.

2.2 By clicking to accept and/or using this SDK, you hereby agree to the terms
of the License Agreement.

2.3 You may not use the SDK and may not accept the License Agreement if you are
a person barred from receiving the SDK under the laws of the United States or
other countries, including the country in which you are resident or from which
you use the SDK.

2.4 If you are agreeing to be bound by the License Agreement on behalf of your
employer or other entity, you represent and warrant that you have full legal
authority to bind your employer or such entity to the License Agreement. If you
do not have the requisite authority, you may not accept the License Agreement or
use the SDK on behalf of your employer or other entity.

3. SDK License from Google

3.1 Subject to the terms of the License Agreement, Google grants you a limited,
worldwide, royalty-free, non-assignable, non-exclusive, and non-sublicensable
license to use the SDK solely to develop applications for compatible
implementations of Android.

3.2 You may not use this SDK to develop applications for other platforms
(including non-compatible implementations of Android) or to develop another
SDK. You are of course free to develop applications for other platforms,
including non-compatible implementations of Android, provided that this SDK is
not used for that purpose.

3.3 You agree that Google or third parties own all legal right, title and
interest in and to the SDK, including any Intellectual Property Rights that
subsist in the SDK. "Intellectual Property Rights" means any and all rights under
patent law, copyright law, trade secret law, trademark law, and any and all other
proprietary rights. Google reserves all rights not expressly granted to you.

3.4 You may not use the SDK for any purpose not expressly permitted by the
License Agreement. Except to the extent required by applicable third party
licenses, you may not copy (except for backup purposes), modify, adapt,
redistribute, decompile, reverse engineer, disassemble, or create derivative
works of the SDK or any part of the SDK.

3.5 Use, reproduction and distribution of components of the SDK licensed under
an open source software license are governed solely by the terms of that open
source software license and not the License Agreement.

3.6 You agree that the form and nature of the SDK that Google provides may
change without prior notice to you and that future versions of the SDK may be
incompatible with applications developed on previous versions of the SDK. You
agree that Google may stop (permanently or temporarily) providing the SDK (or
any features within the SDK) to you or to users generally at Google's sole
discretion, without prior notice to you.

3.7 Nothing in the License Agreement gives you a right to use any of Google's
trade names, trademarks, service marks, logos, domain names, or other
distinctive brand features.

3.8 You agree that you will not remove, obscure, or alter any proprietary rights
notices (including copyright and trademark notices) that may be affixed to or
contained within the SDK.

4. Use of the SDK by You

4.1 Google agrees that it obtains no right, title or interest from you (or your
licensors) under the License Agreement in or to any software applications that
you develop using the SDK, including any intellectual property rights that
subsist in those applications.

4.2 You agree to use the SDK and write applications only for purposes that are
permitted by (a) the License Agreement and (b) any applicable law, regulation
or generally accepted practices or guidelines in the relevant jurisdictions
(including any laws regarding the export of data or software to and from the
United States or other relevant countries).

4.3 You agree that if you use the SDK to develop applications for general public
users, you will protect the privacy and legal rights of those users. If the
users provide you with user names, passwords, or other login information or
personal information, you must make the users aware that the information will
be available to your application, and you must provide legally adequate privacy
notice and protection for those users. If your application stores personal or
sensitive information provided by users, it must do so securely. If the user
provides your application with Google Account information, your application may
only use that information to access the user's Google Account when, and for the
limited purposes for which, the user has given you permission to do so.

4.4 You agree that you will not engage in any activity with the SDK, including
the development or distribution of an application, that interferes with,
disrupts, damages, or accesses in an unauthorized manner the servers, networks,
or other properties or services of any third party including, but not limited
to, Google or any mobile communications carrier.

4.5 You agree that you are solely responsible for (and that Google has no
responsibility to you or to any third party for) any data, content, or
resources that you create, transmit or display through Android and/or
applications for Android, and for the consequences of your actions (including
any loss or damage which Google may suffer) by doing so.

4.6 You agree that you are solely responsible for (and that Google has no
responsibility to you or to any third party for) any breach of your obligations
under the License Agreement, any applicable third party contract or Terms of
Service, or any applicable law or regulation, and for the consequences
(including any loss or damage which Google may suffer) of any such breach.

5. Your Developer Credentials

5.1 You agree that you are responsible for maintaining the confidentiality of
any developer credentials that may be issued to you by Google or which you may
choose yourself and that you will be solely responsible for all applications
that are developed under your developer credentials.

6. Privacy and Information

6.1 In order to continually innovate and improve the SDK, Google may collect
certain usage statistics from the software including but not limited to a
unique identifier, associated IP address, version number of the software, and
information on which tools and/or services in the SDK are being used and how
they are being used. Before any of this information is collected, the SDK will
notify you and seek your consent. If you withhold consent, the information will
not be collected.

6.2 The data collected is examined in the aggregate to improve the SDK and is
maintained in accordance with Google's Privacy Policy, which is located at the
following URL: https://policies.google.com/privacy

6.3 Anonymized and aggregated sets of the data may be shared with Google
partners to improve the SDK.

7. Third Party Applications

7.1 If you use the SDK to run applications developed by a third party or that
access data, content or resources provided by a third party, you agree that
Google is not responsible for those applications, data, content, or resources.
You understand that all data, content or resources which you may access through
such third party applications are the sole responsibility of the person from
which they originated and that Google is not liable for any loss or damage that
you may experience as a result of the use or access of any of those third party
applications, data, content, or resources.

7.2 You should be aware the data, content, and resources presented to you
through such third party application may be protected by intellectual property
rights which are owned by the providers (or by other persons or companies on
their behalf). You may not modify, rent, lease, loan, sell, distribute or
create derivative works based on these data, content, or resources (either in
whole or in part) unless you have been specifically given permission to do so by
the relevant owners.

7.3 You acknowledge that your use of such third party applications, data,
content, or resources may be subject to separate terms between you and the
relevant third party. In that case, the License Agreement does not affect your
legal relationship with these third parties.

8. Using Android APIs

8.1 Google Data APIs

8.1.1 If you use any API to retrieve data from Google, you acknowledge that the
data may be protected by intellectual property rights which are owned by Google
or those parties that provide the data (or by other persons or companies on
their behalf). Your use of any such API may be subject to additional Terms of
Service. You may not modify, rent, lease, loan, sell, distribute or create
derivative works based on this data (either in whole or in part) unless allowed
by the relevant Terms of Service.

8.1.2 If you use any API to retrieve a user's data from Google, you acknowledge
and agree that you will retrieve data only with the user's explicit consent and
only when, and for the limited purposes for which, the user has given you
permission to do so. If you use the Android Recognition Service API, documented
at the following URL:
https://developer.android.com/reference/android/speech/RecognitionService, as
updated from time to time, you acknowledge that the use of the API is subject to
the Data Processing Addendum for Products where Google is a Data Processor,
which is located at the following URL:
https://privacy.google.com/businesses/gdprprocessorterms/, as updated from time
to time. By clicking to accept, you hereby agree to the terms of the Data
Processing Addendum for Products where Google is a Data Processor.

9. Terminating this License Agreement

9.1 The License Agreement will continue to apply until terminated by either you
or Google as set out below.

9.2 If you want to terminate the License Agreement, you may do so by ceasing your
use of the SDK and any relevant developer credentials.

9.3 Google may at any time, terminate the License Agreement with you if:
(A) you have breached any provision of the License Agreement; or
(B) Google is required to do so by law; or
(C) the partner with whom Google offered certain parts of SDK (such as APIs)
    to you has terminated its relationship with Google or ceased to offer
    certain parts of the SDK to you; or
(D) Google decides to no longer provide the SDK or certain parts of the SDK to
    users in the country in which you are resident or from which you use the
    service, or the provision of the SDK or certain SDK services to you by
    Google is, in Google's sole discretion, no longer commercially viable.

9.4 When the License Agreement comes to an end, all of the legal rights,
obligations and liabilities that you and Google have benefited from, been
subject to (or which have accrued over time whilst the License Agreement has
been in force) or which are expressed to continue indefinitely, will be
unaffected by this cessation, and the provisions of paragraph 14.7 will continue
to apply to such rights, obligations and liabilities indefinitely.

10. DISCLAIMER OF WARRANTIES

10.1 YOU EXPRESSLY UNDERSTAND AND AGREE THAT YOUR USE OF THE SDK IS AT YOUR SOLE
RISK AND THAT THE SDK IS PROVIDED "AS IS" AND "AS AVAILABLE" WITHOUT WARRANTY
OF ANY KIND FROM GOOGLE.

10.2 YOUR USE OF THE SDK AND ANY MATERIAL DOWNLOADED OR OTHERWISE OBTAINED
THROUGH THE USE OF THE SDK IS AT YOUR OWN DISCRETION AND RISK AND YOU ARE SOLELY
RESPONSIBLE FOR ANY DAMAGE TO YOUR COMPUTER SYSTEM OR OTHER DEVICE OR LOSS OF
DATA THAT RESULTS FROM SUCH USE.

10.3 GOOGLE FURTHER EXPRESSLY DISCLAIMS ALL WARRANTIES AND CONDITIONS OF ANY
KIND, WHETHER EXPRESS OR IMPLIED, INCLUDING, BUT NOT LIMITED TO THE IMPLIED
WARRANTIES AND CONDITIONS OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE
AND NON-INFRINGEMENT.

11. LIMITATION OF LIABILITY

11.1 YOU EXPRESSLY UNDERSTAND AND AGREE THAT GOOGLE, ITS SUBSIDIARIES AND
AFFILIATES, AND ITS LICENSORS WILL NOT BE LIABLE TO YOU UNDER ANY THEORY OF
LIABILITY FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, CONSEQUENTIAL OR
EXEMPLARY DAMAGES THAT MAY BE INCURRED BY YOU, INCLUDING ANY LOSS OF DATA,
WHETHER OR NOT GOOGLE OR ITS REPRESENTATIVES HAVE BEEN ADVISED OF OR SHOULD HAVE
BEEN AWARE OF THE POSSIBILITY OF ANY SUCH LOSSES ARISING.

12. Indemnification

12.1 To the maximum extent permitted by law, you agree to defend, indemnify and
hold harmless Google, its affiliates and their respective directors, officers,
employees and agents from and against any and all claims, actions, suits or
proceedings, as well as any and all losses, liabilities, damages, costs and
expenses (including reasonable attorneys fees) arising out of or accruing from
(a) your use of the SDK, (b) any application you develop on the SDK that
infringes any copyright, trademark, trade secret, trade dress, patent or other
intellectual property right of any person or defames any person or violates
their rights of publicity or privacy, and (c) any non-compliance by you with
the License Agreement.

13. Changes to the License Agreement

13.1 Google may make changes to the License Agreement as it distributes new
versions of the SDK. When these changes are made, Google will make a new version
of the License Agreement available on the website where the SDK is made
available.

14. General Legal Terms

14.1 The License Agreement constitutes the whole legal agreement between you and
Google and governs your use of the SDK (excluding any services which Google may
provide to you under a separate written agreement), and completely replaces any
prior agreements between you and Google in relation to the SDK.

14.2 You agree that if Google does not exercise or enforce any legal right or
remedy which is contained in the License Agreement (or which Google has the
benefit of under any applicable law), this will not be taken to be a formal
waiver of Google's rights and that those rights or remedies will still be
available to Google.

14.3 If any court of law, having the jurisdiction to decide on this matter,
rules that any provision of the License Agreement is invalid, then that provision
will be removed from the License Agreement without affecting the rest of the
License Agreement. The remaining provisions of the License Agreement will continue
to be valid and enforceable.

14.4 You acknowledge and agree that each member of the group of companies of
which Google is the parent will be third party beneficiaries to the License
Agreement and that such other companies will be entitled to directly enforce,
and rely upon, any provision of the License Agreement that confers a benefit on
(or rights in favor of) them. Other than this, no other person or company will
be third party beneficiaries to the License Agreement.

14.5 EXPORT RESTRICTIONS. THE SDK IS SUBJECT TO UNITED STATES EXPORT LAWS AND
REGULATIONS. YOU MUST COMPLY WITH ALL DOMESTIC AND INTERNATIONAL EXPORT LAWS AND
REGULATIONS THAT APPLY TO THE SDK. THESE LAWS INCLUDE RESTRICTIONS ON
DESTINATIONS, END USERS AND END USE.

14.6 The rights granted in the License Agreement may not be assigned or
transferred by either you or Google without the prior written approval of the
other party. Neither you nor Google will be permitted to delegate their
responsibilities or obligations under the License Agreement without the prior
written approval of the other party.

14.7 The License Agreement, and your relationship with Google under the License
Agreement, will be governed by the laws of the State of California without
regard to its conflict of laws provisions. You and Google agree to submit to the
exclusive jurisdiction of the courts located within the county of Santa Clara,
California to resolve any legal matter arising from the License Agreement.
Notwithstanding this, you agree that Google will still be allowed to apply for
injunctive remedies (or an equivalent type of urgent legal relief) in any
jurisdiction.

April 28, 2026
```

---

### 8.13 Test and Debug-Only Non-Runtime Licenses Reference (Not Packaged in Release APK)

#### 8.13.1 Eclipse Public License — v 1.0 (`junit:junit:4.13.2`, Test-Only)

```text
Eclipse Public License - v 1.0

THE ACCOMPANYING PROGRAM IS PROVIDED UNDER THE TERMS OF THIS ECLIPSE
PUBLIC LICENSE ("AGREEMENT"). ANY USE, REPRODUCTION OR
DISTRIBUTION OF THE PROGRAM CONSTITUTES RECIPIENT'S ACCEPTANCE OF THIS
AGREEMENT.

1. DEFINITIONS

"Contribution" means:

a) in the case of the initial Contributor, the initial
code and documentation distributed under this Agreement, and
b) in the case of each subsequent Contributor:
i) changes to the Program, and
ii) additions to the Program;
where such changes and/or additions to the Program
originate from and are distributed by that particular Contributor. A
Contribution 'originates' from a Contributor if it was added to the
Program by such Contributor itself or anyone acting on such
Contributor's behalf. Contributions do not include additions to the
Program which: (i) are separate modules of software distributed in
conjunction with the Program under their own license agreement, and (ii)
are not derivative works of the Program.

"Contributor" means any person or entity that distributes
the Program.

"Licensed Patents" mean patent claims licensable by a
Contributor which are necessarily infringed by the use or sale of its
Contribution alone or when combined with the Program.

"Program" means the Contributions distributed in accordance
with this Agreement.

"Recipient" means anyone who receives the Program under
this Agreement, including all Contributors.

2. GRANT OF RIGHTS

a) Subject to the terms of this Agreement, each
Contributor hereby grants Recipient a non-exclusive, worldwide,
royalty-free copyright license to reproduce, prepare derivative works
of, publicly display, publicly perform, distribute and sublicense the
Contribution of such Contributor, if any, and such derivative works, in
source code and object code form.

b) Subject to the terms of this Agreement, each
Contributor hereby grants Recipient a non-exclusive, worldwide,
royalty-free patent license under Licensed Patents to make, use, sell,
offer to sell, import and otherwise transfer the Contribution of such
Contributor, if any, in source code and object code form. This patent
license shall apply to the combination of the Contribution and the
Program if, at the time the Contribution is added by the Contributor,
such addition of the Contribution causes such combination to be covered
by the Licensed Patents. The patent license shall not apply to any other
combinations which include the Contribution. No hardware per se is
licensed hereunder.

c) Recipient understands that although each Contributor
grants the licenses to its Contributions set forth herein, no assurances
are provided by any Contributor that the Program does not infringe the
patent or other intellectual property rights of any other entity. Each
Contributor disclaims any liability to Recipient for claims brought by
any other entity based on infringement of intellectual property rights
or otherwise. As a condition to exercising the rights and licenses
granted hereunder, each Recipient hereby assumes sole responsibility to
secure any other intellectual property rights needed, if any. For
example, if a third party patent license is required to allow Recipient
to distribute the Program, it is Recipient's responsibility to acquire
that license before distributing the Program.

d) Each Contributor represents that to its knowledge it
has sufficient copyright rights in its Contribution, if any, to grant
the copyright license set forth in this Agreement.

3. REQUIREMENTS

A Contributor may choose to distribute the Program in object code
form under its own license agreement, provided that:

a) it complies with the terms and conditions of this
Agreement; and
b) its license agreement:
i) effectively disclaims on behalf of all Contributors
all warranties and conditions, express and implied, including warranties
or conditions of title and non-infringement, and implied warranties or
conditions of merchantability and fitness for a particular purpose;
ii) effectively excludes on behalf of all Contributors
all liability for damages, including direct, indirect, special,
incidental and consequential damages, such as lost profits;
iii) states that any provisions which differ from this
Agreement are offered by that Contributor alone and not by any other
party; and
iv) states that source code for the Program is available
from such Contributor, and informs licensees how to obtain it in a
reasonable manner on or through a medium customarily used for software
exchange.

When the Program is made available in source code form:

a) it must be made available under this Agreement; and
b) a copy of this Agreement must be included with each
copy of the Program.

Contributors may not remove or alter any copyright notices contained
within the Program.

Each Contributor must identify itself as the originator of its
Contribution, if any, in a manner that reasonably allows subsequent
Recipients to identify the originator of the Contribution.

4. COMMERCIAL DISTRIBUTION

Commercial distributors of software may accept certain
responsibilities with respect to end users, business partners and the
like. While this license is intended to facilitate the commercial use of
the Program, the Contributor who includes the Program in a commercial
product offering should do so in a manner which does not create
potential liability for other Contributors. Therefore, if a Contributor
includes the Program in a commercial product offering, such Contributor
("Commercial Contributor") hereby agrees to defend and
indemnify every other Contributor ("Indemnified Contributor")
against any losses, damages and costs (collectively "Losses")
arising from claims, lawsuits and other legal actions brought by a third
party against the Indemnified Contributor to the extent caused by the
acts or omissions of such Commercial Contributor in connection with its
distribution of the Program in a commercial product offering. The
obligations in this section do not apply to any claims or Losses
relating to any actual or alleged intellectual property infringement. In
order to qualify, an Indemnified Contributor must: a) promptly notify
the Commercial Contributor in writing of such claim, and b) allow the
Commercial Contributor to control, and cooperate with the Commercial
Contributor in, the defense and any related settlement negotiations. The
Indemnified Contributor may participate in any such claim at its own
expense.

For example, a Contributor might include the Program in a commercial
product offering, Product X. That Contributor is then a Commercial
Contributor. If that Commercial Contributor then makes performance
claims, or offers warranties related to Product X, those performance
claims and warranties are such Commercial Contributor's responsibility
alone. Under this section, the Commercial Contributor would have to
defend claims against the other Contributors related to those
performance claims and warranties, and if a court requires any other
Contributor to pay any damages as a result, the Commercial Contributor
must pay those damages.

5. NO WARRANTY

EXCEPT AS EXPRESSLY SET FORTH IN THIS AGREEMENT, THE PROGRAM IS
PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS
OF ANY KIND, EITHER EXPRESS OR IMPLIED INCLUDING, WITHOUT LIMITATION,
ANY WARRANTIES OR CONDITIONS OF TITLE, NON-INFRINGEMENT, MERCHANTABILITY
OR FITNESS FOR A PARTICULAR PURPOSE. Each Recipient is solely
responsible for determining the appropriateness of using and
distributing the Program and assumes all risks associated with its
exercise of rights under this Agreement, including but not limited to
the risks and costs of program errors, compliance with applicable laws,
damage to or loss of data, programs or equipment, and unavailability or
interruption of operations.

6. DISCLAIMER OF LIABILITY

EXCEPT AS EXPRESSLY SET FORTH IN THIS AGREEMENT, NEITHER RECIPIENT
NOR ANY CONTRIBUTORS SHALL HAVE ANY LIABILITY FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING
WITHOUT LIMITATION LOST PROFITS), HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OR
DISTRIBUTION OF THE PROGRAM OR THE EXERCISE OF ANY RIGHTS GRANTED
HEREUNDER, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.

7. GENERAL

If any provision of this Agreement is invalid or unenforceable under
applicable law, it shall not affect the validity or enforceability of
the remainder of the terms of this Agreement, and without further action
by the parties hereto, such provision shall be reformed to the minimum
extent necessary to make such provision valid and enforceable.

If Recipient institutes patent litigation against any entity
(including a cross-claim or counterclaim in a lawsuit) alleging that the
Program itself (excluding combinations of the Program with other
software or hardware) infringes such Recipient's patent(s), then such
Recipient's rights granted under Section 2(b) shall terminate as of the
date such litigation is filed.

All Recipient's rights under this Agreement shall terminate if it
fails to comply with any of the material terms or conditions of this
Agreement and does not cure such failure in a reasonable period of time
after becoming aware of such noncompliance. If all Recipient's rights
under this Agreement terminate, Recipient agrees to cease use and
distribution of the Program as soon as reasonably practicable. However,
Recipient's obligations under this Agreement and any licenses granted by
Recipient relating to the Program shall continue and survive.

Everyone is permitted to copy and distribute copies of this
Agreement, but in order to avoid inconsistency the Agreement is
copyrighted and may only be modified in the following manner. The
Agreement Steward reserves the right to publish new versions (including
revisions) of this Agreement from time to time. No one other than the
Agreement Steward has the right to modify this Agreement. The Eclipse
Foundation is the initial Agreement Steward. The Eclipse Foundation may
assign the responsibility to serve as the Agreement Steward to a
suitable separate entity. Each new version of the Agreement will be
given a distinguishing version number. The Program (including
Contributions) may always be distributed subject to the version of the
Agreement under which it was received. In addition, after a new version
of the Agreement is published, Contributor may elect to distribute the
Program (including its Contributions) under the new version. Except as
expressly stated in Sections 2(a) and 2(b) above, Recipient receives no
rights or licenses to the intellectual property of any Contributor under
this Agreement, whether expressly, by implication, estoppel or
otherwise. All rights in the Program not expressly granted under this
Agreement are reserved.

This Agreement is governed by the laws of the State of New York and
the intellectual property laws of the United States of America. No party
to this Agreement will bring a legal action under this Agreement more
than one year after the cause of action arose. Each party waives its
rights to a jury trial in any resulting litigation.
```

#### 8.13.2 Bouncy Castle License (`org.bouncycastle:bcprov-jdk18on:1.81`, Test-Only)

```text
Bouncy Castle License

Copyright (c) 2000 - 2026 The Legion of the Bouncy Castle Inc. (https://www.bouncycastle.org)

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

#### 8.13.3 Unicode License v3 (`com.ibm.icu:icu4j:77.1`, Test-Only)

```text
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2026 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
```

#### 8.13.4 CDDL + GPLv2 with Classpath Exception (`javax.annotation:javax.annotation-api:1.3.2`, Test-Only)

`javax.annotation:javax.annotation-api:1.3.2` is a `testImplementation`/Robolectric transitive dependency (not bundled in the release APK), dual-licensed under the **Common Development and Distribution License (CDDL) v1.1** and the **GNU General Public License v2.0 with the Classpath Exception** (`https://github.com/javaee/javax.annotation/blob/master/LICENSE`):

```text
CLASSPATH EXCEPTION

Linking this library statically or dynamically with other modules is
making a combined work based on this library.  Thus, the terms and
conditions of the GNU General Public License version 2 cover the whole
combination.

As a special exception, the copyright holders of this library give you
permission to link this library with independent modules to produce an
executable, regardless of the license terms of these independent
modules, and to copy and distribute the resulting executable under
terms of your choice, provided that you also meet, for each linked
independent module, the terms and conditions of the license of that
module.  An independent module is a module which is not derived from or
based on this library.  If you modify this library, you may extend this
exception to your version of the library, but you are not obligated to
do so.  If you do not wish to do so, delete this exception statement
from your version.
```
