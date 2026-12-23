# ClearKit-DnCNN Quality & Compatibility Comparison Report

**Evaluation Date (UTC):** `2026-12-23T02:50:34Z`  
**Candidate Model:** `clearkit_dncnn.onnx` (source checkpoint: `clearkit_dncnn.pt`)  
**Existing Bundled Android Model:** `app/src/main/assets/ai_models/denoise/dncnn.onnx`  
**Machine-Readable Results:** `CLEARKIT_MODEL_BENCHMARK.json`  
**Final Verdict:** **`CONDITIONAL PASS`** *(Do not replace the bundled production model until the σ=25 regression is addressed or accepted, missing dataset splits are restored if a full 80/30 gate is required, and real Android CPU/XNNPACK + NNAPI hardware tests pass.)*

---

## 1. Executive Summary

Both `clearkit_dncnn.onnx` (newly trained from scratch by Ashfaqu Seyd / ClearKit) and `app/src/main/assets/ai_models/denoise/dncnn.onnx` (existing bundled model) were evaluated side-by-side on identical validation images, held-out test images, H.264-decoded video frames, and multi-resolution tensor shapes. **No existing model, license, Gradle, or Kotlin application files were modified, overwritten, deleted, or replaced.**

### Headline Results

| Metric | Existing `dncnn.onnx` | New `clearkit_dncnn.onnx` | Delta (New − Existing) |
|---|---|---|---|
| **Validation Avg PSNR (all 5 σ)** | `26.063 dB` | `34.077 dB` | **`+8.014 dB`** |
| **Validation Avg SSIM (all 5 σ)** | `0.7329` | `0.8492` | **`+0.1164`** |
| **Validation Avg PSNR (noisy σ = 5, 15, 25, 50)** | `25.551 dB` | `28.779 dB` | **`+3.228 dB`** |
| **Validation Avg SSIM (noisy σ = 5, 15, 25, 50)** | `0.7138` | `0.8122` | **`+0.0983`** |
| **Held-Out Test Avg PSNR (all 5 σ)** | `26.011 dB` | `33.919 dB` | **`+7.908 dB`** |
| **Held-Out Test Avg SSIM (all 5 σ)** | `0.7069` | `0.8362` | **`+0.1293`** |
| **Held-Out Test Avg PSNR (noisy σ = 5, 15, 25, 50)** | `25.509 dB` | `28.801 dB` | **`+3.292 dB`** |
| **Held-Out Test Avg SSIM (noisy σ = 5, 15, 25, 50)** | `0.6891` | `0.7963` | **`+0.1072`** |
| **H.264 Video Frames (12 frames, CRF 28, σ=10)** | `25.892 dB / 0.7224` *(degrades input)* | `27.165 dB / 0.8245` *(improves input)* | **`+1.274 dB / +0.1021`** |
| **Max Pixel Difference (Val / Test)** | — | — | `0.636031 (162.19/255)` / `0.680066 (173.42/255)` |
| **ONNX File Size** | `2,226,871 B` (`2.1237 MB`) | `2,228,029 B` (`2.1248 MB`) | `+1,158 B` (`+0.05%`) |
| **Multi-Resolution Shapes (128px–1080p)** | 6/6 PASS | 6/6 PASS | Identical compatibility |
| **Strict Replacement Gate (no σ < −0.10 dB / −0.005 SSIM)** | Baseline | **FAIL at σ=25** (`-1.356 dB / -0.0567` val; `-1.277 dB / -0.0552` test) | Expected (see §8) |
| **Real Android CPU / NNAPI Hardware Tested** | **No** | **No** | Linux container only |

---

## 2. Final Verdict: `CONDITIONAL PASS`

### Why Not `PASS`
1. **Strict per-σ regression at σ=25:** On both validation (`-1.356 dB / -0.0567 SSIM`) and held-out test (`-1.277 dB / -0.0552 SSIM`), `clearkit_dncnn.onnx` trails the existing `dncnn.onnx` at `σ=25`. This is architecturally expected because the existing bundled model is specialized for fixed Gaussian noise `σ=25` (which also explains why it severely over-smooths clean images at `σ=0` and amplifies noise/artifacts at `σ=50`), whereas `ClearKit-DnCNN` is trained as a blind denoiser across `σ ∈ [0, 55]` with only 1,320 training steps (60 epochs).
2. **Incomplete local image splits:** Only `21 / 80` validation images and `25 / 30` held-out test images listed in `dataset_splits.json` were present on disk in `.dncnn_training/cc0_natural`.
3. **No real Android hardware validation:** Actual Android CPU/XNNPACK and NNAPI execution could not be measured in this Linux container (no Android device, emulator, or ADB attached). In addition, `clearkit_dncnn.onnx` contains trailing `Constant` (2) and `Clip` (1) operators that the existing `dncnn.onnx` omits, which requires on-device NNAPI partition verification under ClearKit's `CPU_DISABLED` configuration.

### Why Not `FAIL`
- **Large real-world quality gains:** `+8.014 dB / +0.1164 SSIM` on validation (`+3.228 dB / +0.0983 SSIM` across noisy levels only) and `+7.908 dB / +0.1293 SSIM` on held-out test (`+3.292 dB / +0.1072 SSIM` noisy-only).
- **Near-lossless identity on clean inputs (`σ=0`):** `55.269 dB / 0.9975 SSIM` vs `28.110 dB / 0.8091 SSIM` (`+27.159 dB`).
- **Prevents catastrophic breakdown at high noise (`σ=50`):** `23.357 dB / 0.6200 SSIM` (`lap_var_ratio = 5.4702`) vs existing `17.571 dB / 0.3636 SSIM` (`lap_var_ratio = 205.4398` ringing/noise amplification).
- **Wins on realistic H.264-compressed video frames:** Improves degraded video (`26.963 dB / 0.8148` → `27.165 dB / 0.8245`), whereas the existing model degrades it (`25.892 dB / 0.7224`, `-1.071 dB` vs input).
- **Clean, self-contained, production-format ONNX artifact:** Single-file FP32, IR `8`, opset `17`, zero external data, zero custom operators, zero vendor strings (`qualcomm`/`aihub`/`qairt` = `0/0/0`), exact `input`/`output` names and shapes, embedded ClearKit ownership metadata, and 6/6 multi-resolution shape checks passing up to `1920×1080`.

---

## 3. Model Specifications, Integrity & Metadata

| Property | `clearkit_dncnn.onnx` (New) | `app/src/main/assets/ai_models/denoise/dncnn.onnx` (Existing) |
|---|---|---|
| **File Path** | `clearkit_dncnn.onnx` | `app/src/main/assets/ai_models/denoise/dncnn.onnx` |
| **Size** | `2,228,029` bytes (`2.1248 MB`) | `2,226,871` bytes (`2.1237 MB`) |
| **SHA-256** | `f898dfc393312aab88938054a8661dfd7d20c469901fa3d1e0a968a14d5d3149` | `a27a3212f4583c19441b538820e5c00523cd080934fb289d0db2e9972d54d588` |
| **IR Version** | `8` | `8` |
| **Opset Import** | `ai.onnx` version `17` | `ai.onnx` version `17` |
| **Producer** | `ClearKit` `1.0` (model_version `1`) | `pytorch` `2.15.0` (model_version `0`) |
| **Input Name / Type / Shape** | `input` / `FLOAT` (FP32) / `[1, 1, "height", "width"]` | `input` / `FLOAT` (FP32) / `[1, 1, "height", "width"]` |
| **Output Name / Type / Shape** | `output` / `FLOAT` (FP32) / `[1, 1, "height", "width"]` | `output` / `FLOAT` (FP32) / `[1, 1, "height", "width"]` |
| **Dynamic / Static Axes** | Dynamic `height`, `width`; static batch `1`, channels `1` | Dynamic `height`, `width`; static batch `1`, channels `1` |
| **Graph Nodes** | `37` | `34` |
| **Initializers** | `34` | `34` |
| **Parameter Elements** | `555,137` (BN-fused) | `555,137` (BN-fused) |
| **Operator Breakdown** | `Conv: 17`, `Relu: 16`, `Sub: 1`, `Clip: 1`, `Constant: 2` | `Conv: 17`, `Relu: 16`, `Sub: 1` |
| **External Data Files** | None (`single_file_no_external_data = true`) | None (`single_file_no_external_data = true`) |
| **Custom Operator Domains** | None (`requires_custom_ops = false`) | None (`requires_custom_ops = false`) |
| **`onnx.checker.check_model`** | PASSED | PASSED |
| **`qualcomm` / `aihub` / `qairt` Bytes** | `0 / 0 / 0` | `0 / 0 / 0` |
| **Embedded Metadata** | Present (see below) | Empty (`{}`) |

### Source PyTorch Model & Parity Verification (`clearkit_dncnn.pt`)
- **Path / Size:** `clearkit_dncnn.pt`, `4,504,571` bytes (`4.2959 MB`)
- **SHA-256:** `b4e3541af4e813a5d3507c99edeba3d8c78064182889d5917bddb60d4c3023e6`
- **Metadata:** `model_name = ClearKit-DnCNN`, `owner = Ashfaqu Seyd / ClearKit`, `architecture = DnCNN`, `trained_from_scratch = True`, `pretrained_weights_used = False`, `epoch = 60`, `best_epoch = 58`, `global_step = 1320`
- **Parameters:** `556,097` raw (with BatchNorm) / `555,137` BN-fused; `non_finite_tensors = []`
- **BN-fused PyTorch vs `clearkit_dncnn.onnx` Max Abs Diff:**
  - `64×64`: `3.576e-07`
  - `256×256`: `3.576e-07`
  - `512×512`: `4.172e-07`

### Embedded ONNX `metadata_props` (`clearkit_dncnn.onnx`)
- `model_name`: `ClearKit-DnCNN`
- `owner`: `Ashfaqu Seyd / ClearKit`
- `copyright`: `Copyright (c) 2026 Ashfaqu Seyd - ClearKit. All rights reserved.`
- `architecture`: `DnCNN`
- `architecture_detail`: `DnCNN17 (in_channels=1, out_channels=1, features=64, depth=17, residual, BN-fused)`
- `trained_from_scratch`: `true`
- `pretrained_weights_used`: `false`
- `license`: `All rights reserved by Ashfaqu Seyd / ClearKit.`
- `training_epochs`: `60/60` (`best_epoch`: `58`, `global_step`: `1320`)
- `target_platform`: `Kotlin Android App (ONNX Runtime Mobile)`
- `input_spec`: `input: float32 [1, 1, H, W], grayscale luminance in [0.0, 1.0]`
- `output_spec`: `output: float32 [1, 1, H, W], denoised luminance in [0.0, 1.0]`
- `source_pytorch_sha256`: `b4e3541af4e813a5d3507c99edeba3d8c78064182889d5917bddb60d4c3023e6`
- `doc_string`:
  ```text
  Model Name: ClearKit-DnCNN
  Architecture: DnCNN
  Owner: Ashfaqu Seyd / ClearKit
  Trained from scratch by Ashfaqu Seyd.
  All rights reserved by Ashfaqu Seyd / ClearKit.
  ```

---

## 4. Test Environment & Methodology

- **Host OS:** Linux container (**no Android device, emulator, or ADB attached**)
- **Runtime Versions:** Python `3.11.2`, `onnx 1.24.0`, `onnxruntime 1.32.0`, `ffmpeg 4.4.2-0ubuntu0.22.04.1+esm17`
- **Available ORT Execution Providers on Host:** `['AzureExecutionProvider', 'CPUExecutionProvider']` (all timings measured on `CPUExecutionProvider`, 4 threads)
- **Benchmark Script Elapsed Time:** `228.56 s`
- **Preprocessing / Postprocessing:** Identical `256×256` grayscale luminance crops normalized to FP32 `[0.0, 1.0]`, fed identically to both ONNX models with fixed RNG seeds for noise generation.
- **Dataset Inventory Note:**
  - **Validation split:** `21 / 80` images listed in `dataset_splits.json` were present on disk (`59` missing from `.dncnn_training/cc0_natural`).
  - **Held-out test split:** `25 / 30` images listed in `dataset_splits.json` were present on disk (`5` missing from `.dncnn_training/cc0_natural`).
- **Host Latency Disclaimer:** Host Linux container CPU timings (ms) are included purely as relative compute checks between the two graphs and **do not represent actual Android CPU/XNNPACK or NNAPI performance**.

---

## 5. Validation Split Comparison (21 / 80 Images, 256×256)

| σ | Noisy Input (PSNR / SSIM) | Existing PSNR / SSIM | ClearKit PSNR / SSIM | Δ PSNR / Δ SSIM | Edge Corr (Old → New) | Lap Var Ratio (Old → New) | Max Pixel Diff (0–1 / 0–255) | Mean Pixel Diff (0–1 / 0–255) | Host CPU 4T Median (Old / New) |
|---:|---|---|---|---|---|---|---|---|---|
| **0** | `99.000 / 1.0000` | `28.110 / 0.8091` | `55.269 / 0.9975` | **`+27.159 / +0.1885`** | `0.8759 → 0.9994` | `0.2930 → 0.9539` | `0.435238 / 110.986` | `0.028911 / 7.372` | `365.88 ms / 411.12 ms` |
| **5** | `34.167 / 0.9034` | `28.141 / 0.8114` | `35.466 / 0.9560` | **`+7.325 / +0.1446`** | `0.8768 → 0.9568` | `0.2981 → 1.3653` | `0.402206 / 102.563` | `0.029656 / 7.562` | `366.05 ms / 412.35 ms` |
| **15** | `24.719 / 0.6439` | `28.404 / 0.8295` | `29.562 / 0.8784` | **`+1.158 / +0.0489`** | `0.8863 → 0.9014` | `0.3434 → 1.3324` | `0.327605 / 83.539` | `0.022903 / 5.840` | `420.62 ms / 461.48 ms` |
| **25** | `20.411 / 0.4887` | `28.087 / 0.8509` | `26.731 / 0.7942` | **`-1.356 / -0.0567`** *(REG)* | `0.8812 → 0.8324` | `0.5129 → 2.4772` | `0.332210 / 84.714` | `0.018405 / 4.693` | `408.11 ms / 463.90 ms` |
| **50** | `14.863 / 0.2859` | `17.571 / 0.3636` | `23.357 / 0.6200` | **`+5.785 / +0.2565`** | `0.5152 → 0.6804` | `205.4398 → 5.4702` | `0.636031 / 162.188` | `0.089621 / 22.853` | `329.66 ms / 360.69 ms` |

- **Additional Validation Edge/Texture Diagnostics:**
  - `edge_l1` (lower is better): New is much lower at σ=0 (`0.00218` vs `0.03172`), σ=5 (`0.01581` vs `0.03157`), σ=15 (`0.02675` vs `0.03044`), and σ=50 (`0.04346` vs `0.11342`), and slightly higher at σ=25 (`0.03380` vs `0.02914`).
  - `tex_std_ratio` (closer to `1.0` preserves texture better): New stays within `0.9444–1.0165` across all 5 noise levels; Existing drops to `0.7612` at σ=0 (over-smoothing) and blows up to `2.5014` at σ=50.
  - `grad_ratio` (closer to `1.0` preserves sharpness better): New stays within `0.9715–1.0422`; Existing ranges from `0.6762` (σ=0) to `3.2500` (σ=50).
- **Overall Validation Averages:**
  - All 5 σ: Existing `26.063 dB / 0.7329` vs ClearKit `34.077 dB / 0.8492` (`+8.014 dB / +0.1164`)
  - Noisy 4 σ (`5, 15, 25, 50`): Existing `25.551 dB / 0.7138` vs ClearKit `28.779 dB / 0.8122` (`+3.228 dB / +0.0983`)
  - Overall max pixel diff: `0.636031` (`162.188 / 255`) at σ=50.

---

## 6. Held-Out Test Split Comparison (25 / 30 Images, 256×256)

| σ | Noisy Input (PSNR / SSIM) | Existing PSNR / SSIM | ClearKit PSNR / SSIM | Δ PSNR / Δ SSIM | Edge Corr (Old → New) | Lap Var Ratio (Old → New) | Max Pixel Diff (0–1 / 0–255) | Mean Pixel Diff (0–1 / 0–255) | Host CPU 4T Median (Old / New) |
|---:|---|---|---|---|---|---|---|---|---|
| **0** | `99.000 / 1.0000` | `28.018 / 0.7782` | `54.391 / 0.9958` | **`+26.374 / +0.2177`** | `0.8928 → 0.9989` | `0.3322 → 0.9547` | `0.448787 / 114.441` | `0.028510 / 7.270` | `327.35 ms / 368.99 ms` |
| **5** | `34.215 / 0.9033` | `28.045 / 0.7798` | `35.447 / 0.9512` | **`+7.402 / +0.1714`** | `0.8933 → 0.9824` | `0.3361 → 1.0129` | `0.462794 / 118.012` | `0.029263 / 7.462` | `346.77 ms / 392.60 ms` |
| **15** | `24.784 / 0.6365` | `28.283 / 0.7992` | `29.529 / 0.8639` | **`+1.245 / +0.0648`** | `0.9004 → 0.9272` | `0.3756 → 0.7690` | `0.333967 / 85.162` | `0.022717 / 5.793` | `333.15 ms / 371.19 ms` |
| **25** | `20.481 / 0.4748` | `28.065 / 0.8293` | `26.788 / 0.7741` | **`-1.277 / -0.0552`** *(REG)* | `0.9065 → 0.8665` | `0.5277 → 0.7096` | `0.280262 / 71.467` | `0.018838 / 4.804` | `239.72 ms / 355.30 ms` |
| **50** | `14.906 / 0.2690` | `17.643 / 0.3480` | `23.441 / 0.5960` | **`+5.798 / +0.2480`** | `0.5430 → 0.7295` | `11.9989 → 0.6328` | `0.680066 / 173.417` | `0.088793 / 22.642` | `273.09 ms / 354.25 ms` |

- **Overall Held-Out Test Averages:**
  - All 5 σ: Existing `26.011 dB / 0.7069` vs ClearKit `33.919 dB / 0.8362` (`+7.908 dB / +0.1293`)
  - Noisy 4 σ (`5, 15, 25, 50`): Existing `25.509 dB / 0.6891` vs ClearKit `28.801 dB / 0.7963` (`+3.292 dB / +0.1072`)
  - Overall max pixel diff: `0.680066` (`173.417 / 255`) at σ=50.

*Note: On the held-out test set at σ=50, `ClearKit-DnCNN` shows a well-controlled `lap_var_ratio = 0.6328` (vs `11.9989` for Existing), `grad_ratio = 0.8669` (vs `2.3667`), and `tex_std_ratio = 0.8231` (vs `1.9417`).*

---

## 7. H.264-Decoded Video Frame Evaluation

- **Test Spec:** 12 frames from `heldout_test[:12]`, `256×256` H.264 MP4 encoded/decoded with `ffmpeg libx264 crf=28`, `sensor_sigma=10.0`, `yuv420p`.

| Model | PSNR (dB) | SSIM | Edge Corr | Lap Var Ratio | vs Degraded Input |
|---|---:|---:|---:|---:|---|
| **Degraded H.264 Input** | `26.963` | `0.8148` | — | — | Baseline |
| **Existing `dncnn.onnx`** | `25.892` | `0.7224` | `0.8806` | `0.3048` | **`-1.071 dB / -0.0924 SSIM`** *(degrades video)* |
| **ClearKit `clearkit_dncnn.onnx`** | **`27.165`** | **`0.8245`** | **`0.9208`** | **`0.9927`** | **`+0.202 dB / +0.0097 SSIM`** *(improves video)* |
| **Delta (New − Existing)** | **`+1.274`** | **`+0.1021`** | `+0.0402` | — | `max_pixel_diff = 0.38949 (99.32/255)` |

---

## 8. Multi-Resolution Shape Compatibility (Host ORT `CPUExecutionProvider`, 4T)

All 6 resolutions passed for **both** models with exact `[1, 1, H, W]` `float32` output, zero errors, and all finite values:

| Resolution | Tensor Shape | ClearKit Pass / Range / Host CPU ms | Existing Pass / Range / Host CPU ms |
|---|---|---|---|
| **128×128** | `[1, 1, 128, 128]` | PASS / `[0.183237, 0.883516]` / `84.81 ms` | PASS / `[0.028420, 0.976262]` / `63.36 ms` |
| **192×192** | `[1, 1, 192, 192]` | PASS / `[0.147207, 0.819767]` / `196.29 ms` | PASS / `[0.028048, 0.981771]` / `190.55 ms` |
| **180×320** | `[1, 1, 180, 320]` | PASS / `[0.049435, 0.857366]` / `299.90 ms` | PASS / `[0.014800, 0.973153]` / `302.96 ms` |
| **256×256** | `[1, 1, 256, 256]` | PASS / `[0.180799, 0.871828]` / `302.07 ms` | PASS / `[0.019951, 0.982538]` / `444.68 ms` |
| **512×512** | `[1, 1, 512, 512]` | PASS / `[0.126044, 0.881168]` / `1506.82 ms` | PASS / `[0.022116, 0.984509]` / `1628.35 ms` |
| **1080p (1920×1080)** | `[1, 1, 1080, 1920]` | PASS / `[0.094074, 0.864744]` / `11670.57 ms` | PASS / `[0.006009, 0.997357]` / `11839.39 ms` |

---

## 9. Android ONNX Runtime CPU & NNAPI Static Compatibility Audit

*(Static code & graph inspection only — real Android hardware execution was NOT performed.)*

- **Android ORT Dependency:** `com.microsoft.onnxruntime:onnxruntime-android:1.20.0` (`gradle/libs.versions.toml`, `app/build.gradle.kts`).
  - IR version `8` is supported (ORT `1.20.0` supports up to IR `10`).
  - Opset `17` is supported (introduced in ORT `1.12`).
- **App Integration (`app/src/main/java/com/example/engine/OnnxAiInferenceEngine.kt`):**
  - Reads `session.inputNames.first()` dynamically → matches `"input"`.
  - Supplies fixed `[1, 1, 256, 256]` FP32 luminance tensors normalized to `[0.0, 1.0]` → matches both models.
  - Because `clearkit_dncnn.onnx` clamps its output with `Clip(0.0, 1.0)`, output values stay strictly inside `[0.0, 1.0]`.
- **Execution Provider Configuration (`app/src/main/java/com/example/engine/AdaptiveHardwareAccelerator.kt`):**
  - Configures `ORT_XNNPACK_BIG`, `ORT_XNNPACK_ALL`, `ORT_CPU`, `NNAPI_GPU` (`USE_FP16`, `USE_NCHW` retry without, `CPU_DISABLED`), `NNAPI_NPU` (`USE_FP16`, `CPU_DISABLED`), `NNAPI_AUTO` (`CPU_DISABLED`), and optional QNN via reflection.
  - **ORT CPU / XNNPACK Compatibility:** All operators (`Conv`, `Relu`, `Sub`, `Clip`, `Constant`) are standard opset-17 operators with zero custom ops and zero external files. Expected to load and execute cleanly on Android ORT `1.20.0` CPU / XNNPACK.
  - **NNAPI Risk / Caveat:**
    1. Both models declare dynamic `height` and `width` symbolic axes. Even though ClearKit passes `256×256` at runtime, dynamic graph dimensions can prevent NNAPI partition compilation or cause fallback to CPU/XNNPACK unless exported with static shapes or resolved via ORT session config.
    2. **Difference vs Existing Model:** `clearkit_dncnn.onnx` adds 2 `Constant` nodes (`0.0`, `1.0`) and 1 `Clip` node at the output, whereas the existing `dncnn.onnx` contains only `Conv`, `Relu`, and `Sub`. Static NNAPI checks flag `Constant` as potentially unsupported under strict `NNAPIFlags.CPU_DISABLED`, which may trigger NNAPI partition rejection or silent fallback to XNNPACK/CPU on some Android devices.
    3. **Important:** On-device latency, thermal behavior, memory footprint, and exact EP selection (`NNAPI_GPU` / `NNAPI_NPU` / `XNNPACK` / `CPU`) **must be tested on real Android hardware** before shipping.

---

## 10. Limitations & Errors

- **No errors occurred** during benchmark execution (`rc=0`, `onnx.checker` passed on both models, `6/6` shape tests passed, `0` non-finite outputs).
- **Known Limitations:**
  1. **Real Android hardware not tested:** No Android phone/tablet, emulator, or ADB is available in this environment. Do not treat Linux container CPU timings as Android performance.
  2. **Partial image splits on disk:** `59 / 80` validation images and `5 / 30` held-out test images from `dataset_splits.json` are missing from `.dncnn_training/cc0_natural`.
  3. **Short training budget for candidate model:** `clearkit_dncnn.pt` reflects 60 epochs / `1,320` steps (`best_epoch = 58`), which already beats the existing model across `σ=0, 5, 15, 50` and H.264 video, but underperforms fixed-`σ=25` specialized `dncnn.onnx` specifically at `σ=25`.
  4. **File Integrity Check:** Existing `app/src/main/assets/ai_models/denoise/dncnn.onnx` SHA-256 remains unchanged (`a27a3212f4583c19441b538820e5c00523cd080934fb289d0db2e9972d54d588`).

---

## 11. Recommended Next Steps to Reach `PASS`

1. **Test on real Android hardware:** Run `clearkit_dncnn.onnx` via `AdaptiveHardwareAccelerator` / `OnnxAiInferenceEngine` on target Android devices to verify:
   - Session load success on `ORT_XNNPACK_BIG`, `ORT_CPU`, `NNAPI_GPU`, `NNAPI_NPU`, and `NNAPI_AUTO`.
   - Whether trailing `Constant` + `Clip` nodes break NNAPI partitioning under `CPU_DISABLED` (if so, export a variant clamping in Kotlin instead of inside the graph, or bake `Clip` bounds cleanly with a static `[1, 1, 256, 256]` copy for NNAPI).
   - Real on-device per-frame latency (ms), memory, and FP16 numerical accuracy on `NNAPI_GPU`/`NNAPI_NPU`.
2. **Close or formally waive the σ=25 gap:**
   - Either continue GPU training `ClearKit-DnCNN` toward higher step counts (e.g., 40,000–80,000 steps) on the full CC0 dataset to surpass fixed-`σ=25` performance while retaining superior blind denoising at σ=0, 5, 15, 50 and H.264 video, **or** explicitly document waiving the fixed-`σ=25` gate given ClearKit's much stronger overall and real-video performance.
3. **Restore missing split images:** Re-run the benchmark once all `80` validation and `30` held-out test images are present on disk before making the final production swap.
