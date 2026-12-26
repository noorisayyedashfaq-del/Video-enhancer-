# ClearKit Model Documentation, Comparison & Verification Report

**Documentation Audit Date (UTC):** `2026-12-25`  
**Authoritative Machine-Readable Benchmark JSON:** `CLEARKIT_MODEL_BENCHMARK.json` *(historical v1 evaluation only)*  
**Status Summary:**
- **Active Bundled Android Model:** `app/src/main/assets/ai_models/denoise/clearkit-denoise-v1.onnx` (**newer v2 model**) — **no independently verified standalone multi-split benchmark JSON exists for this model.**
- **Historically Benchmarked Model:** `clearkit_dncnn.onnx` (**older v1 model**, root artifact, not bundled in the app) vs previously bundled (now removed) third-party `dncnn.onnx`.
- **Important:** **None of the historical PSNR/SSIM scores in Section 6 belong to `clearkit-denoise-v1.onnx`.**

*(No new benchmarks were run, and no ONNX model, checkpoint, dataset, or Android application file was modified during this documentation audit.)*

---

## 1. Model Identity & Architecture

Three distinct DnCNN-17 artifacts exist in the project's history. Two remain on disk; the third-party baseline has been removed from the Android app.

| Property | **Newer Active Model (`clearkit-denoise-v1.onnx`)** | **Older Model (`clearkit_dncnn.onnx`)** | **Removed Baseline (`dncnn.onnx`)** |
|---|---|---|---|
| **Role** | **Currently bundled in Android APK** | Historical v1 root artifact (not bundled) | Previously bundled third-party model (**deleted from app**) |
| **Path(s)** | `app/src/main/assets/ai_models/denoise/clearkit-denoise-v1.onnx`<br>`.dncnn_training/candidate/clearkit-denoise-v1.onnx` | `clearkit_dncnn.onnx` | Historically `app/src/main/assets/ai_models/denoise/dncnn.onnx` |
| **Present on Disk** | Yes (both copies identical) | Yes | **No** (removed when replaced by `clearkit-denoise-v1.onnx`) |
| **Source Training Track** | `.dncnn_training/train_dncnn_cleanroom.py` (`checkpoints_v2/`, 1,920 epochs) | `.dncnn_training/complete_clearkit_dncnn.py` (`checkpoints/`, 60 epochs) | Upstream `cszn/KAIR` `dncnn_25.pth` (per `LICENSE-DNCNN.txt`) |
| **File Size** | `2,227,092` bytes | `2,228,029` bytes | `2,226,871` bytes (historical) |
| **ONNX IR / Opset** | IR `8` / opset `17` | IR `8` / opset `17` | IR `8` / opset `17` (historical) |
| **Producer** | `pytorch 2.11.0` | `ClearKit 1.0` | `pytorch 2.15.0` (historical) |
| **Input** | `input`, `FLOAT` (FP32), `[1, 1, "height", "width"]` | `input`, `FLOAT` (FP32), `[1, 1, "height", "width"]` | `input`, `FLOAT` (FP32), `[1, 1, "height", "width"]` |
| **Output** | `output`, `FLOAT` (FP32), `[1, 1, "height", "width"]` | `output`, `FLOAT` (FP32), `[1, 1, "height", "width"]` | `output`, `FLOAT` (FP32), `[1, 1, "height", "width"]` |
| **Architecture** | DnCNN-17, BN-fused residual (`17 Conv`, `16 Relu`, `1 Sub`, `2 Constant [0.0, 1.0]`, `1 Clip`) | Identical graph & op counts | DnCNN-17, BN-fused residual (`17 Conv`, `16 Relu`, `1 Sub`; no `Clip`/`Constant`) |
| **Parameters (fused)** | `555,137` (`34` initializers, `0` external data) | `555,137` (`34` initializers, `0` external data) | `555,137` (`34` initializers, `0` external data) |
| **Embedded `metadata_props`** | **Empty (`[]`)** | Populated (`model_name`, `owner`, `copyright`, etc.) | Empty (`{}`) (historical) |
| **Benchmark Record in `CLEARKIT_MODEL_BENCHMARK.json`** | **NO — Pending verification** | **YES — Historical v1 scores (Section 6)** | **YES — Historical baseline only** |

---

## 2. Model Ownership & Provenance

- **Declared Ownership Files:** `OWNER_RIGHTS_REPORT.txt` and `LICENSE` record ClearKit-DnCNN ownership claims (`Ashfaqu Seyd / ClearKit`, `Copyright (c) 2026 Ashfaqu Seyd - ClearKit. All rights reserved.`). *(Note: technical files and self-declared reports do not independently establish legal ownership or constitute legal advice.)*
- **Embedded ONNX Metadata:**
  - Older `clearkit_dncnn.onnx` embeds `model_name: ClearKit-DnCNN`, `owner: Ashfaqu Seyd / ClearKit`, `trained_from_scratch: true`, `pretrained_weights_used: false`, `source_pytorch_sha256: b4e3541af4e813a5d3507c99edeba3d8c78064182889d5917bddb60d4c3023e6`.
  - Newer active `clearkit-denoise-v1.onnx` currently has **empty `metadata_props: []`** inside the ONNX protobuf; its model metadata lives in `app/src/main/assets/ai_models/denoise/metadata.json` and `.dncnn_training/candidate/metadata.json`.
- **Pretrained Weights Check (from source & checkpoint strings):**
  - Neither `.dncnn_training/train_dncnn_cleanroom.py` nor `.dncnn_training/complete_clearkit_dncnn.py` loads any third-party pretrained weights (`0` references to `pretrained`, `torch.hub`, `from_pretrained`, `huggingface`, `timm`, `torchvision`, `KAIR`, or `dncnn_25`).
  - Safe string inspection of checkpoint pickles found `0` vendor/pretrained markers (`qualcomm`, `aihub`, `qairt`, `kair`, `dncnn_25`).
- **Repository Provenance Caveat:** No `.git` directory is present in this verification container, so Git commit history, remote URL, and commit author timestamps could not be independently audited here.

---

## 3. SHA-256 Verification

Verified directly on disk on `2026-12-25` unless marked *historical*:

| File | Track | Size (bytes) | SHA-256 | Sidecar / Status |
|---|---|---:|---|---|
| `app/src/main/assets/ai_models/denoise/clearkit-denoise-v1.onnx` | Newer v2 (bundled) | `2,227,092` | `adf0e84f19c742117ad3779e0296d309647197ca0ba83e796f318e405f4473c1` | Matches candidate copy |
| `.dncnn_training/candidate/clearkit-denoise-v1.onnx` | Newer v2 (candidate) | `2,227,092` | `adf0e84f19c742117ad3779e0296d309647197ca0ba83e796f318e405f4473c1` | Verified |
| `.dncnn_training/candidate/best_clearkit_denoise_ema.pt` | Newer v2 EMA | `2,264,657` | `aa9aa97c118ba34b92df14468f56c8a4e517e3f83a7a9c73c3b717168330efd7` | Verified |
| `.dncnn_training/checkpoints_v2/best_checkpoint.pt` | Newer v2 ckpt | `9,171,357` | `f8324d5d92482b317f2615b02ebdc674dad9893bcb90e10da15e44addaf30188` | `.sha256` **MATCH** |
| `.dncnn_training/checkpoints_v2/checkpoint_latest.pt` | Newer v2 ckpt | `9,209,437` | `179e9319b5bab12ff3ac03e65bfc78575711dfdd60f288020a32b6e4d8c9684f` | `.sha256` **MATCH** |
| `.dncnn_training/checkpoints_v2/checkpoint_prev.pt` | Newer v2 ckpt | `9,209,053` | `b8b94c71260d1c850496f255bff2441113291c6663ff599aaa45f00e2d398028` | `.sha256` **MATCH** |
| `.dncnn_training/candidate/benchmark_report.json` | Newer v2 unhashed output | `4,475` | `e263f539b11ca0046fb1bf721cf7a93a2908657059f08c5e3a5eba9c16b83184` | Retained as evidence (see §7) |
| `clearkit_dncnn.onnx` | Older v1 | `2,228,029` | `f898dfc393312aab88938054a8661dfd7d20c469901fa3d1e0a968a14d5d3149` | Matches historical record |
| `clearkit_dncnn.pt` | Older v1 | `4,504,571` | `b4e3541af4e813a5d3507c99edeba3d8c78064182889d5917bddb60d4c3023e6` | Matches historical record |
| `.dncnn_training/candidate/best_dncnn_ema.pt` | Older v1 EMA | `2,262,149` | `19b196f38d1a5fd301e5c62a85ba72afb3447e0f985e048b069d251cf1105c49` | Verified |
| `.dncnn_training/checkpoints/best_checkpoint.pt` | Older v1 ckpt | `9,032,863` | `211516936d9dc0edc95e6ef2f08f28f5d78b8c3990629c15f0f645fc50cf61ff` | `.sha256` **MATCH** |
| `.dncnn_training/checkpoints/checkpoint_latest.pt` | Older v1 ckpt | `9,032,863` | `211516936d9dc0edc95e6ef2f08f28f5d78b8c3990629c15f0f645fc50cf61ff` | `.sha256` **MATCH** |
| `.dncnn_training/checkpoints/checkpoint_prev.pt` | Older v1 ckpt | `9,032,543` | `b0863ba3eed390241fc28d27c225e0cdf6926735f13dec10529f445d254c4e72` | `.sha256` **MISMATCH** (`2cc0a0320d49...`) |
| `dncnn.onnx` *(removed baseline)* | Third-party (removed) | `2,226,871` | `a27a3212f4583c19441b538820e5c00523cd080934fb289d0db2e9972d54d588` | **Historical only** (file deleted from app) |

---

## 4. Training Information (Verified Evidence Only)

- **Newer Active Model (`clearkit-denoise-v1.onnx`, v2 Track):**
  - Script: `.dncnn_training/train_dncnn_cleanroom.py`
  - Initialization in code: `kaiming_normal_` (hidden convs), `normal_(0, 1e-3)` (last conv), zero biases, ones/zeros BatchNorm.
  - Loss & noise in code/checkpoints: `0.55*Charbonnier + 0.30*(1-SSIM) + 0.15*SobelEdgeL1`; `continuous_sigma_[0,55] + PoissonGaussian_sensor + spatial_corr + JPEG_DCT_video`.
  - Logged progress (`.dncnn_training/checkpoints_v2/training_progress.json` & `.dncnn_training/candidate/training_history_v2.json`): `1,920 / 1,920` epochs (`481` validation entries), `global_step: 48025` (one early transition `epoch 1 -> 4` ran `50` steps at epoch 1 instead of `25`).
  - Best epoch: **`1512`** (`global_step: 37825`), `train_loss=0.072051`, `val_loss=0.070542`, val PSNR/SSIM: `σ=0: 48.1847 / 0.99013`, `σ=5: 35.4923 / 0.96127`, `σ=15: 29.1783 / 0.88505`, `σ=25: 26.5836 / 0.81642`, `σ=50: 23.5146 / 0.69509`.
  - Final epoch `1920`: `train_loss=0.070832`, `val_loss=0.0713`, `epochs_no_improve=408`.
  - **Missing evidence:** No raw console stdout log exists for the Kaggle v2 run (`.dncnn_training/train.log` only covers the older v1 run through epoch 55).
- **Older Model (`clearkit_dncnn.onnx`, v1 Track):**
  - Script: `.dncnn_training/complete_clearkit_dncnn.py`
  - Record (`.dncnn_training/clearkit_dncnn_training_report.json`): `60/60` epochs, `best_epoch=58`, `global_step=1320`, BN-fuse max diff `4.5e-07`, ORT parity max diff `3.0e-07–3.6e-07`.
  - `.dncnn_training/train.log` covers epochs `0..55` (`checkpoints/training_progress.json` is stale at epoch `55`, step `1210`); `.dncnn_training/candidate/training_history.json` ends at epoch `58`.

---

## 5. License & Commercial-Use Information

- **Dataset Manifest (`.dncnn_training/cc0_manifest.json` — `ClearKit-CC0-Photo-1.2K`):**
  - `1,230` entries, `0` duplicate filenames, `0` duplicate SHA-256 values, `494` unique artists (`0` blank), `1,230/1,230` URLs on `upload.wikimedia.org`.
  - All `1,230/1,230` entries declare **`CC0 1.0 Universal (Public Domain Dedication)`** (`commercial_use_allowed: true`, `attribution_required: false`).
  - `dataset_splits.json`: `train=1,120`, `val=80`, `heldout_test=30` (`0` overlaps, 100% present in manifest).
  - **Dataset audit caveats:**
    1. Disk state in `.dncnn_training/cc0_natural/` (`832` PNGs): `train=576/1,120` (`544` missing), `val=80/80`, `heldout_test=30/30`, `146` unlisted PNGs, and **`16` SHA-256 mismatches vs manifest** (`13` in `train`, `3` in `val`: `cc0_02399.png`, `cc0_02414.png`, `cc0_02692.png`).
    2. `7/30` `heldout_test` entries have `media_type: "legacy_heldout"`, including museum/artwork items (`cc0_02106.png`, `cc0_02111.png`); none are in `train`.
    3. Live Wikimedia Commons pages were **not** fetched to independently confirm current license tags or uploader rights.
- **Training Dependencies (`.dncnn_training/requirements.txt`, dev-only, not bundled in APK):**
  - `torch>=2.1.0` (BSD-3-Clause), `numpy>=1.24.0` (BSD-3-Clause), `pillow>=10.0.0` (MIT-CMU / HPND), `scipy>=1.10.0` (BSD-3-Clause), `onnx>=1.15.0` (Apache-2.0), `onnxruntime>=1.17.0` (MIT).
  - `benchmark_models.py` calls external `ffmpeg` (LGPL/GPL depending on build; not bundled in the app).
  - Training scripts lack standalone SPDX headers except `complete_clearkit_dncnn.py:33`.
- **Stale Third-Party License Docs Retained for Review:** `LICENSE-DNCNN.txt`, `THIRD_PARTY_LICENSES.md`, and `THIRD_PARTY_NOTICES.md` still reference the previously bundled (now removed) MIT KAIR `dncnn.onnx`. They were preserved intact pending manual license documentation review. Other bundled app models (`realesr_general_x4v3.onnx` BSD-3-Clause) and Google Play Services/AdMob SDKs are separate from ClearKit-DnCNN. (YuNet face detection was completely removed from the repository and app.)

---

## 6. Historical Benchmark Results — **OLDER MODEL ONLY (`clearkit_dncnn.onnx` vs Removed `dncnn.onnx`)**

> **WARNING:** Every metric in this section was recorded on `2026-12-23T02:50:34Z` evaluating the **older model `clearkit_dncnn.onnx`** (60 epochs, `f898dfc3...`) against the **removed baseline `dncnn.onnx`** (`a27a3212...`). **Do NOT attribute these scores to the newer active model `clearkit-denoise-v1.onnx`.**

- **Host Environment:** Linux container (no Android device/emulator/ADB), Python `3.11.2`, `onnx 1.24.0`, `onnxruntime 1.32.0` (`CPUExecutionProvider`, 4 threads), `ffmpeg 4.4.2-0ubuntu0.22.04.1+esm17`, elapsed `228.56 s`.
- **Splits Available During Historical Run:** `21 / 80` validation images (`59` missing) and `25 / 30` held-out test images (`5` missing), `256×256` grayscale luminance `[0.0, 1.0]`.
- **Historical Verdict for `clearkit_dncnn.onnx`:** `CONDITIONAL PASS` (strict replacement gate failed at `σ=25` on both splits).

### 6.1 Validation Split (`21 / 80` Images, Older `clearkit_dncnn.onnx`)

| σ | Noisy Input (PSNR / SSIM) | Removed `dncnn.onnx` (PSNR / SSIM) | Older `clearkit_dncnn.onnx` (PSNR / SSIM) | Δ PSNR / Δ SSIM | Max Pixel Diff (0–1 / 0–255) | Host CPU 4T Median (Old / v1) |
|---:|---|---|---|---|---|---|
| **0** | `99.000 / 1.0000` | `28.110 / 0.8091` | `55.269 / 0.9975` | `+27.159 / +0.1885` | `0.435238 / 110.986` | `365.88 ms / 411.12 ms` |
| **5** | `34.167 / 0.9034` | `28.141 / 0.8114` | `35.466 / 0.9560` | `+7.325 / +0.1446` | `0.402206 / 102.563` | `366.05 ms / 412.35 ms` |
| **15** | `24.719 / 0.6439` | `28.404 / 0.8295` | `29.562 / 0.8784` | `+1.158 / +0.0489` | `0.327605 / 83.539` | `420.62 ms / 461.48 ms` |
| **25** | `20.411 / 0.4887` | `28.087 / 0.8509` | `26.731 / 0.7942` | **`-1.356 / -0.0567`** *(REG)* | `0.332210 / 84.714` | `408.11 ms / 463.90 ms` |
| **50** | `14.863 / 0.2859` | `17.571 / 0.3636` | `23.357 / 0.6200` | `+5.785 / +0.2565` | `0.636031 / 162.188` | `329.66 ms / 360.69 ms` |

- **Averages (all 5 σ):** Removed `dncnn.onnx` `26.063 dB / 0.7329` vs Older `clearkit_dncnn.onnx` `34.077 dB / 0.8492` (`+8.014 dB / +0.1164`).
- **Averages (noisy 4 σ):** Removed `dncnn.onnx` `25.551 dB / 0.7138` vs Older `clearkit_dncnn.onnx` `28.779 dB / 0.8122` (`+3.228 dB / +0.0983`).

### 6.2 Held-Out Test Split (`25 / 30` Images, Older `clearkit_dncnn.onnx`)

| σ | Noisy Input (PSNR / SSIM) | Removed `dncnn.onnx` (PSNR / SSIM) | Older `clearkit_dncnn.onnx` (PSNR / SSIM) | Δ PSNR / Δ SSIM | Max Pixel Diff (0–1 / 0–255) | Host CPU 4T Median (Old / v1) |
|---:|---|---|---|---|---|---|
| **0** | `99.000 / 1.0000` | `28.018 / 0.7782` | `54.391 / 0.9958` | `+26.374 / +0.2177` | `0.448787 / 114.441` | `327.35 ms / 368.99 ms` |
| **5** | `34.215 / 0.9033` | `28.045 / 0.7798` | `35.447 / 0.9512` | `+7.402 / +0.1714` | `0.462794 / 118.012` | `346.77 ms / 392.60 ms` |
| **15** | `24.784 / 0.6365` | `28.283 / 0.7992` | `29.529 / 0.8639` | `+1.245 / +0.0648` | `0.333967 / 85.162` | `333.15 ms / 371.19 ms` |
| **25** | `20.481 / 0.4748` | `28.065 / 0.8293` | `26.788 / 0.7741` | **`-1.277 / -0.0552`** *(REG)* | `0.280262 / 71.467` | `239.72 ms / 355.30 ms` |
| **50** | `14.906 / 0.2690` | `17.643 / 0.3480` | `23.441 / 0.5960` | `+5.798 / +0.2480` | `0.680066 / 173.417` | `273.09 ms / 354.25 ms` |

- **Averages (all 5 σ):** Removed `dncnn.onnx` `26.011 dB / 0.7069` vs Older `clearkit_dncnn.onnx` `33.919 dB / 0.8362` (`+7.908 dB / +0.1293`).
- **Averages (noisy 4 σ):** Removed `dncnn.onnx` `25.509 dB / 0.6891` vs Older `clearkit_dncnn.onnx` `28.801 dB / 0.7963` (`+3.292 dB / +0.1072`).

### 6.3 H.264 Video Frames (`12` Frames, `256×256`, `crf=28`, `sensor_sigma=10.0`, Older `clearkit_dncnn.onnx`)

| Model | PSNR (dB) | SSIM | Edge Corr | Lap Var Ratio | vs Degraded Input |
|---|---:|---:|---:|---:|---|
| Degraded H.264 Input | `26.963` | `0.8148` | — | — | Baseline |
| Removed `dncnn.onnx` | `25.892` | `0.7224` | `0.8806` | `0.3048` | `-1.071 dB / -0.0924 SSIM` |
| Older `clearkit_dncnn.onnx` | `27.165` | `0.8245` | `0.9208` | `0.9927` | `+0.202 dB / +0.0097 SSIM` |

### 6.4 Multi-Resolution Shape Compatibility (Host ORT CPU 4T, Older `clearkit_dncnn.onnx` vs Removed `dncnn.onnx`)

All 6 resolutions passed for both historical models (`128×128`, `192×192`, `180×320`, `256×256`, `512×512`, `1920×1080`) with `float32` `[1, 1, H, W]` outputs and finite values. Full per-shape numbers remain preserved in `CLEARKIT_MODEL_BENCHMARK.json`. *(Host Linux timings are NOT Android performance.)*

---

## 7. Newer Active Model (`clearkit-denoise-v1.onnx`) Benchmark Status

**Status: `PENDING_INDEPENDENT_VERIFICATION`**

- **No independently verified standalone multi-split benchmark JSON** currently exists for `clearkit-denoise-v1.onnx` (`adf0e84f19c742117ad3779e0296d309647197ca0ba83e796f318e405f4473c1`).
- Specifically missing for `clearkit-denoise-v1.onnx`:
  1. Independently verified PSNR/SSIM benchmark JSON bound to the ONNX file's SHA-256 and runtime version metadata.
  2. Validation-split (`80`-image) benchmark evaluation.
  3. Multi-resolution shape/output verification (`128×128` through `1920×1080`).
  4. Real Android device CPU/XNNPACK and NNAPI inference benchmarks (including verifying `Constant` + `Clip` delegate behavior under `NNAPIFlags.CPU_DISABLED` in `AdaptiveHardwareAccelerator.kt`).
- **Evidence note:** A separate training-pipeline output file exists at `.dncnn_training/candidate/benchmark_report.json` (`4,475` B, SHA-256 `e263f539b11ca0046fb1bf721cf7a93a2908657059f08c5e3a5eba9c16b83184`) and is **retained untouched** as evidence. Because it omits model SHA-256 bindings, evaluation timestamp, environment metadata, validation-split benchmarks, and multi-resolution checks, its metrics are **not** merged into the verified historical benchmark dataset in `CLEARKIT_MODEL_BENCHMARK.json`.

---

## 8. Limitations & Pending Verification

1. **No real Android hardware testing** has been performed for either `clearkit_dncnn.onnx` or `clearkit-denoise-v1.onnx` (this Linux environment has no device, emulator, or ADB).
2. **Android app integration check:** `app/src/main/java/com/example/engine/OnnxAiInferenceEngine.kt` now loads `ai_models/denoise/clearkit-denoise-v1.onnx` using dynamic input name lookup (`session.inputNames.first()` -> `"input"`) and fixed `[1, 1, 256, 256]` FP32 `[0.0, 1.0]` luminance tensors. Both models share identical graph structure except for the trailing `Constant(0.0)`, `Constant(1.0)`, and `Clip` nodes, which may trigger NNAPI fallback to XNNPACK/CPU on some Android devices.
3. **No `.git` history** is available in this container to audit commit provenance.
4. **No raw stdout log** exists for the Kaggle v2 `1,920`-epoch training run.
5. **Embedded ONNX metadata gap:** `clearkit-denoise-v1.onnx` has empty `metadata_props: []`.
6. **Stale third-party notice files** (`LICENSE-DNCNN.txt`, `THIRD_PARTY_LICENSES.md`, `THIRD_PARTY_NOTICES.md`) still mention removed `dncnn.onnx` and require manual review/update.
7. **Dataset hygiene gap:** `544` missing `train` PNGs, `16` disk PNG SHA-256 mismatches vs manifest, `146` unlisted PNGs, `7` `legacy_heldout` entries in `heldout_test`, and no live Wikimedia Commons license re-verification.
8. **Legacy checkpoint sidecar mismatch:** `.dncnn_training/checkpoints/checkpoint_prev.pt` does not match its `.sha256` sidecar (all `checkpoints_v2/` sidecars match).
