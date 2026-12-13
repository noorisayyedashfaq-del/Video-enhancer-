import argparse
import copy
import hashlib
import inspect
import io
import json
import math
import os
import random
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter

BASE_DIR = Path(__file__).resolve().parent
MODEL_DISPLAY_NAME = "ClearKit Denoise"
MODEL_FILENAME = "clearkit-denoise-v1.onnx"
MODEL_ID = "clearkit-denoise-v1"


class DnCNN17(nn.Module):
    def __init__(self, in_nc=1, out_nc=1, nc=64, nb=17):
        super().__init__()
        layers = [
            nn.Conv2d(in_nc, nc, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True),
        ]
        for _ in range(nb - 2):
            layers.append(nn.Conv2d(nc, nc, kernel_size=3, stride=1, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(nc, eps=1e-4, momentum=0.1))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(nc, out_nc, kernel_size=3, stride=1, padding=1, bias=True))
        self.model = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        mods = list(self.model.modules())
        last_conv = [m for m in mods if isinstance(m, nn.Conv2d)][-1]
        for m in mods:
            if isinstance(m, nn.Conv2d):
                if m is last_conv:
                    nn.init.normal_(m.weight, mean=0.0, std=1e-3)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                else:
                    nn.init.kaiming_normal_(m.weight, a=0.0, mode="fan_in", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return x - self.model(x)


class ExportDnCNN17(nn.Module):
    def __init__(self, fused_seq: nn.Sequential):
        super().__init__()
        self.model = fused_seq

    def forward(self, image):
        noise = self.model(image)
        return torch.clamp(image - noise, 0.0, 1.0)


def fuse_dncnn_for_inference(trained_model: DnCNN17) -> ExportDnCNN17:
    src = copy.deepcopy(trained_model).eval().cpu()
    seq = src.model
    fused_layers = []
    i = 0
    while i < len(seq):
        m = seq[i]
        if i + 1 < len(seq) and isinstance(m, nn.Conv2d) and isinstance(seq[i + 1], nn.BatchNorm2d):
            fused_layers.append(torch.nn.utils.fuse_conv_bn_eval(m, seq[i + 1]))
            i += 2
        else:
            fused_layers.append(m)
            i += 1
    return ExportDnCNN17(nn.Sequential(*fused_layers)).eval()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_checkpoint_atomic(ckpt_dir: Path, state: dict, is_best: bool = False):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest = ckpt_dir / "checkpoint_latest.pt"
    latest_sha = ckpt_dir / "checkpoint_latest.pt.sha256"
    prev = ckpt_dir / "checkpoint_prev.pt"
    prev_sha = ckpt_dir / "checkpoint_prev.pt.sha256"
    tmp = ckpt_dir / "checkpoint_latest.pt.tmp"
    tmp_sha = ckpt_dir / "checkpoint_latest.pt.sha256.tmp"

    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())

    with zipfile.ZipFile(tmp, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Checkpoint zip corruption detected in entry {bad}")

    digest = sha256_file(tmp)
    with open(tmp_sha, "w", encoding="utf-8") as f:
        f.write(f"{digest}  checkpoint_latest.pt\n")
        f.flush()
        os.fsync(f.fileno())

    if latest.exists() and latest_sha.exists():
        try:
            expected = latest_sha.read_text().strip().split()[0]
            if sha256_file(latest) == expected:
                shutil.copy2(latest, prev.with_suffix(".pt.rot"))
                os.replace(prev.with_suffix(".pt.rot"), prev)
                atomic_write_text(prev_sha, f"{expected}  checkpoint_prev.pt\n")
        except Exception:
            pass

    os.replace(tmp, latest)
    os.replace(tmp_sha, latest_sha)

    if is_best:
        best_pt = ckpt_dir / "best_checkpoint.pt"
        best_sha = ckpt_dir / "best_checkpoint.pt.sha256"
        best_tmp = ckpt_dir / "best_checkpoint.pt.tmp"
        shutil.copy2(latest, best_tmp)
        os.replace(best_tmp, best_pt)
        atomic_write_text(best_sha, f"{digest}  best_checkpoint.pt\n")

    cfg = state.get("train_config", {})
    progress = {
        "model_name": MODEL_DISPLAY_NAME,
        "onnx_filename": MODEL_FILENAME,
        "epoch": state["epoch"],
        "total_epochs": cfg.get("epochs", 0),
        "global_step": state["global_step"],
        "total_steps": cfg.get("total_steps", 0),
        "best_epoch": state["best_epoch"],
        "best_score": state["best_score"],
        "best_val_loss": state.get("best_val_loss"),
        "epochs_no_improve": state["epochs_no_improve"],
        "latest_sha256": digest,
        "checkpoint_path": str(latest),
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_write_text(ckpt_dir / "training_progress.json", json.dumps(progress, indent=2))


def verify_and_load_checkpoint(ckpt_path: Path, sha_path: Path):
    if not ckpt_path.exists() or ckpt_path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    if not sha_path.exists():
        raise FileNotFoundError(f"Missing checksum file: {sha_path}")

    expected = sha_path.read_text().strip().split()[0]
    actual = sha256_file(ckpt_path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch on {ckpt_path.name}: expected {expected}, got {actual}")

    with zipfile.ZipFile(ckpt_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise ValueError(f"Corrupted archive entry {bad} in {ckpt_path.name}")

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    required_keys = {
        "schema_version",
        "epoch",
        "global_step",
        "model_state_dict",
        "ema_model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "best_score",
        "best_epoch",
        "epochs_no_improve",
        "history",
        "rng_states",
    }
    missing = required_keys - set(state.keys())
    if missing:
        raise ValueError(f"Missing keys in {ckpt_path.name}: {sorted(missing)}")

    for sd_key in ("model_state_dict", "ema_model_state_dict"):
        for k, tensor in state[sd_key].items():
            if torch.is_floating_point(tensor) and not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite weights detected in {sd_key}[{k}]")
    return state, actual


def load_latest_valid_checkpoint(ckpt_dir: Path):
    candidates = [
        (ckpt_dir / "checkpoint_latest.pt", ckpt_dir / "checkpoint_latest.pt.sha256"),
        (ckpt_dir / "checkpoint_prev.pt", ckpt_dir / "checkpoint_prev.pt.sha256"),
        (ckpt_dir / "best_checkpoint.pt", ckpt_dir / "best_checkpoint.pt.sha256"),
    ]
    errors = []
    for pt_path, sha_path in candidates:
        if not pt_path.exists():
            continue
        try:
            state, digest = verify_and_load_checkpoint(pt_path, sha_path)
            return pt_path, digest, state, errors
        except Exception as exc:
            errors.append(f"{pt_path.name}: {exc}")
    return None, None, None, errors


def psnr_np(clean: np.ndarray, test: np.ndarray) -> float:
    mse = float(np.mean((clean - test) ** 2))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def ssim_np(img1: np.ndarray, img2: np.ndarray) -> float:
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    x, y = img1.astype(np.float64), img2.astype(np.float64)
    mu1 = gaussian_filter(x, sigma=1.5, truncate=3.5)
    mu2 = gaussian_filter(y, sigma=1.5, truncate=3.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = np.maximum(0.0, gaussian_filter(x * x, sigma=1.5, truncate=3.5) - mu1_sq)
    sigma2_sq = np.maximum(0.0, gaussian_filter(y * y, sigma=1.5, truncate=3.5) - mu2_sq)
    sigma12 = gaussian_filter(x * y, sigma=1.5, truncate=3.5) - mu1_mu2
    ssim_map = ((2.0 * mu1_mu2 + C1) * (2.0 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2) + 1e-12)
    if ssim_map.shape[0] > 16 and ssim_map.shape[1] > 16:
        ssim_map = ssim_map[5:-5, 5:-5]
    return float(np.mean(ssim_map))


def _make_gaussian_window(window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    w2d = torch.outer(g, g)
    return w2d.view(1, 1, window_size, window_size)


class RestorationCompositeLoss(nn.Module):
    """
    Charbonnier + (1 - SSIM) + Sobel/Gradient Edge L1 loss.
    """

    def __init__(self, w_charb: float = 0.55, w_ssim: float = 0.30, w_edge: float = 0.15):
        super().__init__()
        self.w_charb = w_charb
        self.w_ssim = w_ssim
        self.w_edge = w_edge
        self.register_buffer("ssim_win", _make_gaussian_window(11, 1.5))
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 4.0
        sobel_y = sobel_x.t()
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

    def ssim_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        w = self.ssim_win
        pad = 5
        mu1 = F.conv2d(pred, w, padding=pad)
        mu2 = F.conv2d(target, w, padding=pad)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = torch.clamp(F.conv2d(pred * pred, w, padding=pad) - mu1_sq, min=0.0)
        sigma2_sq = torch.clamp(F.conv2d(target * target, w, padding=pad) - mu2_sq, min=0.0)
        sigma12 = F.conv2d(pred * target, w, padding=pad) - mu1_mu2
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8)
        return 1.0 - ssim_map.mean()

    def edge_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        px = F.conv2d(pred, self.sobel_x, padding=1)
        tx = F.conv2d(target, self.sobel_x, padding=1)
        py = F.conv2d(pred, self.sobel_y, padding=1)
        ty = F.conv2d(target, self.sobel_y, padding=1)
        return 0.5 * (F.l1_loss(px, tx) + F.l1_loss(py, ty))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        charb = torch.mean(torch.sqrt(diff * diff + 1e-6))
        ssim_l = self.ssim_loss(pred, target)
        edge_l = self.edge_loss(pred, target)
        return self.w_charb * charb + self.w_ssim * ssim_l + self.w_edge * edge_l


def load_center_crop(path: Path, size: int = 256) -> np.ndarray:
    img = Image.open(path).convert("L")
    w, h = img.size
    if w < size or h < size:
        scale = max(float(size) / w, float(size) / h)
        img = img.resize((int(math.ceil(w * scale)), int(math.ceil(h * scale))), Image.Resampling.BICUBIC)
        w, h = img.size
    x0, y0 = (w - size) // 2, (h - size) // 2
    return np.asarray(img.crop((x0, y0, x0 + size, y0 + size)), dtype=np.float32) / 255.0


def load_train_images_u8(train_files: list[Path], patch_size: int) -> list[np.ndarray]:
    imgs = []
    for p in train_files:
        try:
            img = Image.open(p).convert("L")
            w, h = img.size
            if w < patch_size or h < patch_size:
                scale = max(float(patch_size) / w, float(patch_size) / h)
                img = img.resize((int(math.ceil(w * scale)), int(math.ceil(h * scale))), Image.Resampling.BICUBIC)
            arr = np.asarray(img, dtype=np.uint8)
            imgs.append(arr)
        except Exception:
            continue
    return imgs


def sample_random_crop_batch(
    train_imgs_u8: list[np.ndarray],
    batch_size: int,
    patch_size: int,
    np_rng: np.random.Generator,
) -> np.ndarray:
    n_imgs = len(train_imgs_u8)
    batch = np.empty((batch_size, patch_size, patch_size), dtype=np.float32)
    chosen = np_rng.integers(0, n_imgs, size=batch_size)
    for b in range(batch_size):
        img = train_imgs_u8[int(chosen[b])]
        h, w = img.shape
        y0 = 0 if h == patch_size else int(np_rng.integers(0, h - patch_size + 1))
        x0 = 0 if w == patch_size else int(np_rng.integers(0, w - patch_size + 1))
        crop = img[y0:y0 + patch_size, x0:x0 + patch_size]
        k = int(np_rng.integers(0, 4))
        if k:
            crop = np.rot90(crop, k)
        if np_rng.random() < 0.5:
            crop = np.fliplr(crop)
        if np_rng.random() < 0.5:
            crop = np.flipud(crop)
        batch[b] = crop.astype(np.float32) / 255.0
    return batch


def synthesize_sensor_and_video_noise(
    clean_batch: np.ndarray,
    np_rng: np.random.Generator,
    clean_prob: float = 0.08,
    realistic_prob: float = 0.45,
) -> np.ndarray:
    """
    Continuous sigma in [0, 55] with mixed AWGN + realistic camera sensor (Poisson-Gaussian
    shot/read + mild spatial correlation) and H.264/DCT-style block compression artifacts.
    """
    bs, h, w = clean_batch.shape
    noisy = clean_batch.copy()
    for b in range(bs):
        if np_rng.random() < clean_prob:
            continue
        sigma = float(np_rng.uniform(0.5, 55.0)) / 255.0
        clean = clean_batch[b]

        if np_rng.random() >= realistic_prob:
            # Pure continuous AWGN
            n = np_rng.normal(0.0, sigma, size=(h, w)).astype(np.float32)
            noisy[b] = np.clip(clean + n, 0.0, 1.0)
            continue

        # 1. Camera sensor Poisson-Gaussian shot + read noise
        shot_ratio = float(np_rng.uniform(0.20, 0.65))
        read_std = sigma * math.sqrt(max(0.1, 1.0 - shot_ratio))
        shot_scale = (sigma ** 2) * shot_ratio / max(float(clean.mean()), 0.15)
        per_pix_std = np.sqrt(np.maximum(1e-10, shot_scale * clean + read_std ** 2)).astype(np.float32)
        raw_noise = np_rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32) * per_pix_std

        # 2. Mild spatial correlation (simulating demosaicing / 256x256 downscale correlation)
        if np_rng.random() < 0.55:
            corr_alpha = float(np_rng.uniform(0.15, 0.40))
            smoothed_noise = gaussian_filter(raw_noise, sigma=float(np_rng.uniform(0.45, 0.75)))
            corr_std = float(smoothed_noise.std())
            if corr_std > 1e-7:
                smoothed_noise = smoothed_noise * (float(raw_noise.std()) / corr_std)
            raw_noise = (1.0 - corr_alpha) * raw_noise + corr_alpha * smoothed_noise

        degraded = np.clip(clean + raw_noise, 0.0, 1.0)

        # 3. Video compression block-DCT quantization artifacts (JPEG-style 8x8 DCT coding)
        if np_rng.random() < 0.50:
            qf = int(np_rng.integers(32, 86))
            buf = io.BytesIO()
            Image.fromarray(np.clip(degraded * 255.0, 0.0, 255.0).round().astype(np.uint8)).save(
                buf, format="JPEG", quality=qf
            )
            buf.seek(0)
            degraded = np.asarray(Image.open(buf).convert("L"), dtype=np.float32) / 255.0

        noisy[b] = degraded
    return noisy


def evaluate_batched_val(
    model: nn.Module,
    val_stack: np.ndarray,
    criterion: RestorationCompositeLoss,
    sigmas=(0, 5, 15, 25, 50),
    device: torch.device = torch.device("cpu"),
):
    model.eval()
    results = {}
    val_losses = []
    rng = np.random.default_rng(12345)
    clean_t_all = torch.from_numpy(val_stack[:, None, :, :]).to(device=device).contiguous()

    with torch.no_grad():
        for sig in sigmas:
            noisy = (
                val_stack
                if sig == 0
                else np.clip(
                    val_stack + rng.normal(0.0, sig / 255.0, size=val_stack.shape).astype(np.float32),
                    0.0,
                    1.0,
                )
            )
            preds_list = []
            batch_losses = []
            for start in range(0, noisy.shape[0], 40):
                end = min(noisy.shape[0], start + 40)
                t_in = torch.from_numpy(noisy[start:end, None, :, :]).to(
                    device=device, memory_format=torch.channels_last
                )
                t_clean = clean_t_all[start:end]
                t_pred = torch.clamp(model(t_in), 0.0, 1.0).contiguous()
                batch_losses.append(float(criterion(t_pred, t_clean).item()) * (end - start))
                preds_list.append(t_pred)

            preds_t = torch.cat(preds_list, dim=0)
            mse_per_img = torch.mean((clean_t_all - preds_t) ** 2, dim=(1, 2, 3))
            psnr_per_img = torch.where(
                mse_per_img <= 1e-12,
                torch.full_like(mse_per_img, 99.0),
                10.0 * torch.log10(1.0 / torch.clamp(mse_per_img, min=1e-12)),
            )
            mean_psnr = float(psnr_per_img.mean().item())
            mean_ssim = float((1.0 - criterion.ssim_loss(preds_t, clean_t_all)).item())
            sig_loss = sum(batch_losses) / float(noisy.shape[0])
            if sig > 0:
                val_losses.append(sig_loss)
            results[sig] = {
                "psnr": mean_psnr,
                "ssim": mean_ssim,
                "loss": float(sig_loss),
            }
    model.train()
    mean_val_loss = float(np.mean(val_losses)) if val_losses else results[0]["loss"]
    return results, mean_val_loss


def resolve_or_create_splits(data_dir: Path, manifest_path: Path, splits_path: Path):
    if splits_path.exists():
        splits = json.loads(splits_path.read_text())
        train_files = [data_dir / fn for fn in splits["train"] if (data_dir / fn).exists()]
        val_files = [data_dir / fn for fn in splits["val"] if (data_dir / fn).exists()]
        test_files = [data_dir / fn for fn in splits["heldout_test"] if (data_dir / fn).exists()]
        if len(train_files) >= 500 and len(val_files) >= 50 and len(test_files) >= 30:
            return train_files, val_files, test_files

    raise RuntimeError(
        f"Dataset splits incomplete in {splits_path} (expected >=500 train, >=50 val, >=30 heldout_test). "
        "Run download_cc0_images.py first."
    )


def build_metadata_json(onnx_filename: str = MODEL_FILENAME) -> dict:
    return {
        "model_id": MODEL_ID,
        "model_name": MODEL_DISPLAY_NAME,
        "runtime": "onnx",
        "precision": "float32",
        "provenance": {
            "training_mode": "clean-room-from-scratch",
            "architecture": "DnCNN17 (17-layer Conv-ReLU BN-fused residual)",
            "dataset": "ClearKit-CC0-Photo-1.2K (CC0 1.0 Universal)",
            "commercial_use_allowed": True,
            "attribution_required": False,
        },
        "model_files": {
            onnx_filename: {
                "inputs": {
                    "input": {
                        "shape": [1, 1, -1, -1],
                        "dynamic_dims": ["batch=1", "channels=1", "height", "width"],
                        "dtype": "float32",
                        "io_type": "image",
                        "image_metadata": {"color_format": "grayscale"},
                        "value_range": [0.0, 1.0],
                    }
                },
                "outputs": {
                    "output": {
                        "shape": [1, 1, -1, -1],
                        "dynamic_dims": ["batch=1", "channels=1", "height", "width"],
                        "dtype": "float32",
                    }
                },
            }
        },
        "use_case": "Video & Image Luminance Denoising",
    }


def export_and_verify_onnx(ema_state_path_or_dict, out_dir: Path, onnx_filename: str = MODEL_FILENAME):
    best_model = DnCNN17(in_nc=1, out_nc=1, nc=64, nb=17)
    if isinstance(ema_state_path_or_dict, (str, Path)):
        sd = torch.load(ema_state_path_or_dict, map_location="cpu", weights_only=False)
        if "ema_model_state_dict" in sd:
            sd = sd["ema_model_state_dict"]
        best_model.load_state_dict(sd)
    else:
        best_model.load_state_dict(ema_state_path_or_dict)
    best_model.eval()
    fused_model = fuse_dncnn_for_inference(best_model)

    probe_x = torch.rand(1, 1, 256, 256)
    with torch.no_grad():
        fused_out = fused_model(probe_x)

    onnx_path = out_dir / onnx_filename
    onnx_tmp = out_dir / f"{onnx_filename}.tmp"
    onnx_export_kwargs = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {2: "height", 3: "width"},
            "output": {2: "height", 3: "width"},
        },
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        onnx_export_kwargs["dynamo"] = False
    torch.onnx.export(fused_model, probe_x, str(onnx_tmp), **onnx_export_kwargs)
    os.replace(onnx_tmp, onnx_path)

    model_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_proto)
    if model_proto.graph.initializer and any(init.data_location == onnx.TensorProto.EXTERNAL for init in model_proto.graph.initializer):
        raise RuntimeError("External tensor data detected; expected single-file ONNX.")

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    max_diffs = {}
    for h, w in ((64, 64), (128, 128), (256, 256), (180, 320)):
        tx = torch.rand(1, 1, h, w)
        with torch.no_grad():
            pt_y = fused_model(tx).numpy()
        ort_y = sess.run(["output"], {"input": tx.numpy()})[0]
        max_diffs[f"{h}x{w}"] = float(np.max(np.abs(pt_y - ort_y)))
        if max_diffs[f"{h}x{w}"] >= 1e-4:
            raise RuntimeError(f"ONNX parity mismatch at {h}x{w}: {max_diffs[f'{h}x{w}']}")

    meta_path = out_dir / "metadata.json"
    atomic_write_text(meta_path, json.dumps(build_metadata_json(onnx_filename), indent=2) + "\n")

    digest = sha256_file(onnx_path)
    print(
        f"Exported {onnx_path} ({onnx_path.stat().st_size} bytes, sha256={digest}) | "
        f"dynamic ORT parity max_diffs={max_diffs}",
        flush=True,
    )
    return onnx_path, digest, max_diffs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(BASE_DIR / "cc0_natural"))
    parser.add_argument("--manifest", default=str(BASE_DIR / "cc0_manifest.json"))
    parser.add_argument("--splits-file", default=str(BASE_DIR / "dataset_splits.json"))
    parser.add_argument("--ckpt-dir", default=str(BASE_DIR / "checkpoints_v2"))
    parser.add_argument("--out-dir", default=str(BASE_DIR / "candidate"))
    parser.add_argument("--epochs", type=int, default=1920)
    parser.add_argument("--steps-per-epoch", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--min-lr", type=float, default=1.0e-5)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--val-every", type=int, default=4)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--patience", type=int, default=48)
    parser.add_argument("--early-stop", action="store_true")
    parser.add_argument("--max-seconds", type=int, default=0)
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.export_only:
        best_ema = out_dir / "best_clearkit_denoise_ema.pt"
        if not best_ema.exists():
            best_ema = ckpt_dir / "best_checkpoint.pt"
        export_and_verify_onnx(best_ema, out_dir, MODEL_FILENAME)
        return

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device requested (--device cuda), but torch.cuda.is_available() is False "
            "(no NVIDIA GPU/CUDA driver in this environment)."
        )
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    torch.set_num_threads(args.threads)
    torch.manual_seed(20261213)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(20261213)
        torch.backends.cudnn.benchmark = True
    np.random.seed(20261213)
    np_rng = np.random.default_rng(20261213)
    rng = random.Random(20261213)
    gpu_info = f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""
    print(f"Training device: {device}{gpu_info}", flush=True)

    data_dir = Path(args.data_dir)
    manifest_path = Path(args.manifest)
    splits_path = Path(args.splits_file)

    train_files, val_files, test_files = resolve_or_create_splits(data_dir, manifest_path, splits_path)
    print(f"Dataset split (zero overlap): train={len(train_files)}, val={len(val_files)}, heldout_test={len(test_files)}", flush=True)

    t_load0 = time.time()
    train_imgs_u8 = load_train_images_u8(train_files, args.patch_size)
    val_stack = np.stack([load_center_crop(p, 128) for p in val_files], axis=0)
    print(f"Loaded {len(train_imgs_u8)} full train photos (uint8) & {val_stack.shape[0]} val 128x128 crops in {time.time()-t_load0:.1f}s", flush=True)

    model = DnCNN17(in_nc=1, out_nc=1, nc=64, nb=17).to(device=device, memory_format=torch.channels_last)
    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    criterion = RestorationCompositeLoss(w_charb=0.55, w_ssim=0.30, w_edge=0.15).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = min(1000, max(50, total_steps // 40))
    min_lr_ratio = args.min_lr / max(args.lr, 1e-12)

    def lr_lambda(step):
        if step < warmup_steps:
            return max(0.05, float(step + 1) / float(warmup_steps))
        prog = float(step - warmup_steps) / max(1.0, float(total_steps - warmup_steps))
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_score, best_val_loss, best_epoch, epochs_no_improve = -1e9, 1e9, 0, 0
    history = []
    start_epoch = 1
    global_step = 0

    ckpt_path, ckpt_digest, ckpt_state, ckpt_errors = load_latest_valid_checkpoint(ckpt_dir)
    for err in ckpt_errors:
        print(f"[RECOVERY_WARN] Rejected corrupted/incomplete checkpoint -> {err}", flush=True)

    if ckpt_state is not None:
        if ckpt_state.get("schema_version") != 2:
            raise RuntimeError(f"Incompatible checkpoint schema_version={ckpt_state.get('schema_version')} in {ckpt_path}")
        model.load_state_dict(ckpt_state["model_state_dict"])
        ema_model.load_state_dict(ckpt_state["ema_model_state_dict"])
        optimizer.load_state_dict(ckpt_state["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt_state["scheduler_state_dict"])
        best_score = float(ckpt_state["best_score"])
        best_val_loss = float(ckpt_state.get("best_val_loss", 1e9))
        best_epoch = int(ckpt_state["best_epoch"])
        epochs_no_improve = int(ckpt_state["epochs_no_improve"])
        history = list(ckpt_state["history"])
        global_step = int(ckpt_state["global_step"])
        start_epoch = int(ckpt_state["epoch"]) + 1
        torch.set_rng_state(ckpt_state["rng_states"]["torch"])
        if device.type == "cuda" and "cuda" in ckpt_state["rng_states"]:
            torch.cuda.set_rng_state(ckpt_state["rng_states"]["cuda"])
        np.random.set_state(ckpt_state["rng_states"]["numpy"])
        rng.setstate(ckpt_state["rng_states"]["python"])
        if "np_gen_state" in ckpt_state["rng_states"]:
            np_rng.bit_generator.state = ckpt_state["rng_states"]["np_gen_state"]
        print(
            f"[RECOVERY_OK] Resumed from verified {ckpt_path.name} (sha256={ckpt_digest[:12]}...) "
            f"at Epoch {start_epoch}/{args.epochs} (step={global_step}/{total_steps}, best_epoch={best_epoch}, best_val_loss={best_val_loss:.5f})",
            flush=True,
        )
    else:
        val_init, init_val_loss = evaluate_batched_val(ema_model, val_stack, criterion, device=device)
        print(
            f"Initial (scratch) val_loss={init_val_loss:.5f} | "
            + " ".join(f"s{k}={val_init[k]['psnr']:.2f}/{val_init[k]['ssim']:.4f}" for k in (0, 5, 15, 25, 50)),
            flush=True,
        )

    t_train0 = time.time()
    train_cfg = {
        "schema_version": 2,
        "model_name": MODEL_DISPLAY_NAME,
        "onnx_filename": MODEL_FILENAME,
        "epochs": args.epochs,
        "steps_per_epoch": args.steps_per_epoch,
        "total_steps": total_steps,
        "batch_size": args.batch_size,
        "patch_size": args.patch_size,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "ema_decay": args.ema_decay,
        "nc": 64,
        "nb": 17,
        "loss": "0.55*Charbonnier + 0.30*(1-SSIM) + 0.15*SobelEdgeL1",
        "noise": "continuous_sigma_[0,55] + PoissonGaussian_sensor + spatial_corr + JPEG_DCT_video",
    }

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        t_ep0 = time.time()
        for _ in range(args.steps_per_epoch):
            clean_np = sample_random_crop_batch(train_imgs_u8, args.batch_size, args.patch_size, np_rng)
            noisy_np = synthesize_sensor_and_video_noise(clean_np, np_rng)
            clean_t = torch.from_numpy(clean_np[:, None, :, :]).to(device=device, memory_format=torch.channels_last)
            noisy_t = torch.from_numpy(noisy_np[:, None, :, :]).to(device=device, memory_format=torch.channels_last)

            optimizer.zero_grad(set_to_none=True)
            pred = model(noisy_t)
            loss = criterion(pred, clean_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            # Warmup-adjusted EMA decay approaching args.ema_decay (0.999)
            eff_decay = min(args.ema_decay, float(1 + global_step) / float(10 + global_step))
            with torch.no_grad():
                for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(eff_decay).add_(p_cur, alpha=1.0 - eff_decay)
                for b_ema, b_cur in zip(ema_model.buffers(), model.buffers()):
                    b_ema.copy_(b_cur)
            ep_loss += float(loss.item())

        ep_loss /= args.steps_per_epoch
        ep_sec = time.time() - t_ep0

        improved = False
        val_summary = None
        mean_val_loss = None
        if epoch % args.val_every == 0 or epoch == 1 or epoch == args.epochs:
            val_res, mean_val_loss = evaluate_batched_val(ema_model, val_stack, criterion, device=device)
            avg_noisy_psnr = (val_res[5]["psnr"] + val_res[15]["psnr"] + val_res[25]["psnr"] + val_res[50]["psnr"]) / 4.0
            avg_noisy_ssim = (val_res[5]["ssim"] + val_res[15]["ssim"] + val_res[25]["ssim"] + val_res[50]["ssim"]) / 4.0
            score = avg_noisy_psnr + 8.0 * avg_noisy_ssim + 0.04 * min(val_res[0]["psnr"], 50.0) - 5.0 * mean_val_loss
            improved = score > best_score + 1e-4
            if improved:
                best_score, best_val_loss, best_epoch, epochs_no_improve = score, mean_val_loss, epoch, 0
                torch.save(ema_model.state_dict(), out_dir / "best_clearkit_denoise_ema.pt")
            else:
                epochs_no_improve += args.val_every

            val_summary = {
                str(k): {
                    "psnr": round(v["psnr"], 4),
                    "ssim": round(v["ssim"], 5),
                    "loss": round(v["loss"], 6),
                }
                for k, v in val_res.items()
            }
            print(
                f"Epoch {epoch:03d}/{args.epochs} step={global_step}/{total_steps} ({ep_sec:.1f}s) "
                f"train_loss={ep_loss:.5f} val_loss={mean_val_loss:.5f} lr={optimizer.param_groups[0]['lr']:.2e} | "
                f"s0={val_res[0]['psnr']:.2f} s5={val_res[5]['psnr']:.2f} s15={val_res[15]['psnr']:.2f} "
                f"s25={val_res[25]['psnr']:.2f} s50={val_res[50]['psnr']:.2f} "
                f"{'[BEST]' if improved else f'(wait {epochs_no_improve}/{args.patience})'}",
                flush=True,
            )
            history.append({
                "epoch": epoch,
                "global_step": global_step,
                "train_loss": round(ep_loss, 6),
                "val_loss": round(mean_val_loss, 6),
                "val": val_summary,
                "best": improved,
            })
        else:
            print(
                f"Epoch {epoch:03d}/{args.epochs} step={global_step}/{total_steps} ({ep_sec:.1f}s) "
                f"train_loss={ep_loss:.5f} lr={optimizer.param_groups[0]['lr']:.2e} [CKPT_SAVED]",
                flush=True,
            )

        ckpt_state_out = {
            "schema_version": 2,
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": model.state_dict(),
            "ema_model_state_dict": ema_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_score": best_score,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "epochs_no_improve": epochs_no_improve,
            "history": history,
            "train_config": train_cfg,
            "val_summary": val_summary,
            "rng_states": {
                "torch": torch.get_rng_state(),
                **({"cuda": torch.cuda.get_rng_state()} if device.type == "cuda" else {}),
                "numpy": np.random.get_state(),
                "python": rng.getstate(),
                "np_gen_state": np_rng.bit_generator.state,
            },
        }
        save_checkpoint_atomic(ckpt_dir, ckpt_state_out, is_best=improved)
        atomic_write_text(out_dir / "training_history_v2.json", json.dumps(history, indent=2))

        if args.early_stop and val_summary is not None and epochs_no_improve >= args.patience and global_step >= int(0.8 * total_steps):
            print(f"Early stopping at epoch {epoch} (best epoch={best_epoch})", flush=True)
            break

        if args.max_seconds > 0 and epoch < args.epochs and (time.time() - t_train0) >= args.max_seconds:
            print(
                f"[CHUNK_SAVE_EXIT] Clean checkpoint saved at Epoch {epoch}/{args.epochs} "
                f"(step {global_step}/{total_steps}) after {time.time()-t_train0:.1f}s.",
                flush=True,
            )
            return

    print(f"Training completed in {(time.time() - t_train0)/60.0:.2f} min. Best epoch={best_epoch}", flush=True)
    best_ema_pt = out_dir / "best_clearkit_denoise_ema.pt"
    if best_ema_pt.exists():
        export_and_verify_onnx(best_ema_pt, out_dir, MODEL_FILENAME)
    else:
        export_and_verify_onnx(ckpt_dir / "best_checkpoint.pt", out_dir, MODEL_FILENAME)


if __name__ == "__main__":
    main()
