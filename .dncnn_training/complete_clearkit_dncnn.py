"""Complete clean-room from-scratch ClearKit-DnCNN training (Epochs 59-60 / 60),
export clearkit_dncnn.pt and BN-fused clearkit_dncnn.onnx with embedded ownership metadata,
and verify ONNX Runtime compatibility for the Kotlin Android app.

ZERO pretrained weights are used. Only verified CC0-1.0 manifest photos are used.
Existing production models (app/src/main/assets/ai_models/denoise/dncnn.onnx) and
checkpoints_v2/ are NOT modified.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import os
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image
from scipy.ndimage import gaussian_filter

MODEL_NAME = "ClearKit-DnCNN"
OWNER_NAME = "Ashfaqu Seyd / ClearKit"
COPYRIGHT_LINE = "Copyright (c) 2026 Ashfaqu Seyd - ClearKit. All rights reserved."
ARCHITECTURE_NAME = "DnCNN"
ARCHITECTURE_DETAIL = "DnCNN17 (in_channels=1, out_channels=1, features=64, depth=17, residual, BN-fused)"

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
DATA_DIR = BASE_DIR / "cc0_natural"
MANIFEST_PATH = BASE_DIR / "cc0_manifest.json"
SPLITS_PATH = BASE_DIR / "dataset_splits.json"
CKPT_DIR = BASE_DIR / "checkpoints"

OUT_PT_PATH = ROOT_DIR / "clearkit_dncnn.pt"
OUT_ONNX_PATH = ROOT_DIR / "clearkit_dncnn.onnx"
OUT_REPORT_JSON = BASE_DIR / "clearkit_dncnn_training_report.json"


class DnCNN17(nn.Module):
    def __init__(self, in_nc: int = 1, out_nc: int = 1, nc: int = 64, nb: int = 17):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - self.model(x)


class ExportDnCNN17(nn.Module):
    def __init__(self, fused_seq: nn.Sequential):
        super().__init__()
        self.model = fused_seq

    def forward(self, image: torch.Tensor) -> torch.Tensor:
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
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_and_load_v1_checkpoint(ckpt_path: Path, sha_path: Path) -> tuple[dict, str]:
    expected = sha_path.read_text(encoding="utf-8").strip().split()[0]
    actual = sha256_file(ckpt_path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch on {ckpt_path.name}: expected {expected}, got {actual}")
    with zipfile.ZipFile(ckpt_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise ValueError(f"Corrupted zip entry {bad} in {ckpt_path.name}")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if state.get("schema_version") != 1:
        raise ValueError(f"Expected schema_version=1, got {state.get('schema_version')}")
    for sd_key in ("model_state_dict", "ema_model_state_dict"):
        for k, tensor in state[sd_key].items():
            if torch.is_floating_point(tensor) and not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite weights in {sd_key}[{k}]")
    return state, actual


def psnr_np(clean: np.ndarray, test: np.ndarray) -> float:
    mse = float(np.mean((clean - test) ** 2))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def ssim_np(img1: np.ndarray, img2: np.ndarray) -> float:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    x, y = img1.astype(np.float64), img2.astype(np.float64)
    mu1 = gaussian_filter(x, sigma=1.5, truncate=3.5)
    mu2 = gaussian_filter(y, sigma=1.5, truncate=3.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = np.maximum(0.0, gaussian_filter(x * x, sigma=1.5, truncate=3.5) - mu1_sq)
    sigma2_sq = np.maximum(0.0, gaussian_filter(y * y, sigma=1.5, truncate=3.5) - mu2_sq)
    sigma12 = gaussian_filter(x * y, sigma=1.5, truncate=3.5) - mu1_mu2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-12
    )
    if ssim_map.shape[0] > 16 and ssim_map.shape[1] > 16:
        ssim_map = ssim_map[5:-5, 5:-5]
    return float(np.mean(ssim_map))


def load_center_crop(path: Path, size: int = 128) -> np.ndarray:
    img = Image.open(path).convert("L")
    w, h = img.size
    if w < size or h < size:
        scale = max(float(size) / w, float(size) / h)
        img = img.resize((int(math.ceil(w * scale)), int(math.ceil(h * scale))), Image.Resampling.BICUBIC)
        w, h = img.size
    x0, y0 = (w - size) // 2, (h - size) // 2
    return np.asarray(img.crop((x0, y0, x0 + size, y0 + size)), dtype=np.float32) / 255.0


def load_train_patches(train_files: list[Path], patch_size: int = 40, per_image: int = 8) -> np.ndarray:
    rng = np.random.default_rng(20261222)
    patches = []
    for p in train_files:
        img = Image.open(p).convert("L")
        w, h = img.size
        if w < patch_size or h < patch_size:
            scale = max(float(patch_size) / w, float(patch_size) / h)
            img = img.resize((int(math.ceil(w * scale)), int(math.ceil(h * scale))), Image.Resampling.BICUBIC)
        arr = np.asarray(img, dtype=np.uint8)
        ih, iw = arr.shape
        for _ in range(per_image):
            y0 = 0 if ih == patch_size else int(rng.integers(0, ih - patch_size + 1))
            x0 = 0 if iw == patch_size else int(rng.integers(0, iw - patch_size + 1))
            crop = arr[y0 : y0 + patch_size, x0 : x0 + patch_size]
            k = int(rng.integers(0, 4))
            if k:
                crop = np.rot90(crop, k)
            if rng.random() < 0.5:
                crop = np.fliplr(crop)
            patches.append(crop.copy())
    return np.stack(patches, axis=0)


def evaluate_model(
    model: nn.Module,
    val_stack: np.ndarray,
    sigmas: tuple[int, ...] = (0, 15, 25, 50),
) -> tuple[dict[str, dict[str, float]], float]:
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(12345)
    results: dict[str, dict[str, float]] = {}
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
            t_in = torch.from_numpy(noisy[:, None, :, :])
            pred = torch.clamp(model(t_in), 0.0, 1.0).squeeze(1).numpy()
            ps = [psnr_np(val_stack[i], pred[i]) for i in range(val_stack.shape[0])]
            ss = [ssim_np(val_stack[i], pred[i]) for i in range(val_stack.shape[0])]
            results[str(sig)] = {
                "psnr": round(float(np.mean(ps)), 4),
                "ssim": round(float(np.mean(ss)), 5),
            }
    avg_noisy_psnr = (results["15"]["psnr"] + results["25"]["psnr"] + results["50"]["psnr"]) / 3.0
    avg_noisy_ssim = (results["15"]["ssim"] + results["25"]["ssim"] + results["50"]["ssim"]) / 3.0
    score = avg_noisy_psnr + 10.0 * avg_noisy_ssim + 0.02 * min(results["0"]["psnr"], 60.0)
    model.train(was_training)
    return results, float(score)


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    diff = pred - target
    return torch.mean(torch.sqrt(diff * diff + eps))


def main() -> None:
    torch.set_num_threads(6)

    # 1. Load & strictly filter to verified CC0-1.0 manifest photos only (zero heldout leakage)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest_by_fn = {
        rec["filename"]: rec
        for rec in manifest.get("images", [])
        if "cc0" in (rec.get("license") or "").lower()
    }
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    heldout_set = set(splits["heldout_test"])

    train_files = [
        DATA_DIR / fn
        for fn in splits["train"]
        if fn not in heldout_set and fn in manifest_by_fn and (DATA_DIR / fn).exists()
    ]
    val_files = [
        DATA_DIR / fn
        for fn in splits["val"]
        if fn not in heldout_set and fn in manifest_by_fn and (DATA_DIR / fn).exists()
    ]
    test_files = [DATA_DIR / fn for fn in splits["heldout_test"] if (DATA_DIR / fn).exists()]

    assert len(set(p.name for p in train_files) & set(p.name for p in val_files)) == 0
    assert len(set(p.name for p in train_files) & heldout_set) == 0
    assert len(set(p.name for p in val_files) & heldout_set) == 0
    print(
        f"Verified CC0-1.0 splits on disk (zero overlap): "
        f"train={len(train_files)}, val={len(val_files)}, heldout_test_present={len(test_files)}/{len(heldout_set)}",
        flush=True,
    )

    # 2. Verify & resume clean-room from-scratch checkpoint (Epoch 58/60)
    ckpt_path = CKPT_DIR / "checkpoint_latest.pt"
    ckpt_sha = CKPT_DIR / "checkpoint_latest.pt.sha256"
    state, orig_digest = verify_and_load_v1_checkpoint(ckpt_path, ckpt_sha)
    cfg = state["train_config"]
    total_epochs = int(cfg["epochs"])
    steps_per_epoch = int(cfg["steps_per_epoch"])
    batch_size = int(cfg["batch_size"])
    patch_size = int(cfg["patch_size"])
    start_epoch = int(state["epoch"]) + 1
    global_step = int(state["global_step"])
    history = list(state["history"])

    print(
        f"[RECOVERY_OK] Loaded {ckpt_path.name} (sha256={orig_digest[:12]}...) "
        f"at Epoch {state['epoch']}/{total_epochs}, step={global_step}/{total_epochs * steps_per_epoch}, "
        f"best_epoch={state['best_epoch']}, cfg={cfg}",
        flush=True,
    )

    model = DnCNN17(in_nc=1, out_nc=1, nc=int(cfg["nc"]), nb=int(cfg["nb"]))
    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    model.load_state_dict(state["model_state_dict"])
    ema_model.load_state_dict(state["ema_model_state_dict"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=1e-4)
    optimizer.load_state_dict(state["optimizer_state_dict"])

    total_steps = total_epochs * steps_per_epoch
    warmup_steps = max(20, total_steps // 12)
    min_lr_ratio = 0.01

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(0.05, float(step + 1) / float(warmup_steps))
        prog = float(step - warmup_steps) / max(1.0, float(total_steps - warmup_steps))
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scheduler.load_state_dict(state["scheduler_state_dict"])

    torch.set_rng_state(state["rng_states"]["torch"])
    np.random.set_state(state["rng_states"]["numpy"])
    py_rng = random.Random()
    py_rng.setstate(state["rng_states"]["python"])
    np_rng = np.random.default_rng(20261222)

    # 3. Load data & evaluate baseline Epoch 58 on the exact same 21-photo val split
    t0 = time.time()
    train_patches = load_train_patches(train_files, patch_size=patch_size, per_image=8)
    val_stack = np.stack([load_center_crop(p, 128) for p in val_files], axis=0)
    print(f"Loaded {train_patches.shape[0]} train patches ({patch_size}x{patch_size}) & {val_stack.shape[0]} val crops (128x128) in {time.time() - t0:.1f}s", flush=True)

    base_val, base_score = evaluate_model(ema_model, val_stack)
    best_ema_sd = copy.deepcopy(ema_model.state_dict())
    best_epoch = int(state["epoch"])
    best_score = base_score
    best_val = base_val
    print(
        f"Baseline Epoch {state['epoch']:02d}/{total_epochs} (re-eval on {len(val_files)} val CC0 photos): "
        f"score={base_score:.4f} | s0={base_val['0']['psnr']:.2f}/{base_val['0']['ssim']:.4f} "
        f"s15={base_val['15']['psnr']:.2f}/{base_val['15']['ssim']:.4f} "
        f"s25={base_val['25']['psnr']:.2f}/{base_val['25']['ssim']:.4f} "
        f"s50={base_val['50']['psnr']:.2f}/{base_val['50']['ssim']:.4f}",
        flush=True,
    )

    # 4. Run remaining Epochs 59 & 60 to completion
    ema_decay = 0.995
    n_patches = train_patches.shape[0]
    t_train0 = time.time()
    for epoch in range(start_epoch, total_epochs + 1):
        model.train()
        ep_loss = 0.0
        t_ep0 = time.time()
        for _ in range(steps_per_epoch):
            idx = np_rng.integers(0, n_patches, size=batch_size)
            clean_np = train_patches[idx].astype(np.float32) / 255.0
            noisy_np = clean_np.copy()
            for b in range(batch_size):
                if np_rng.random() >= 0.08:
                    sigma = float(np_rng.uniform(0.5, 55.0)) / 255.0
                    noisy_np[b] = np.clip(
                        clean_np[b] + np_rng.normal(0.0, sigma, size=(patch_size, patch_size)).astype(np.float32),
                        0.0,
                        1.0,
                    )
            clean_t = torch.from_numpy(clean_np[:, None, :, :])
            noisy_t = torch.from_numpy(noisy_np[:, None, :, :])

            optimizer.zero_grad(set_to_none=True)
            pred = model(noisy_t)
            loss = charbonnier_loss(pred, clean_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            with torch.no_grad():
                for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)
                for b_ema, b_cur in zip(ema_model.buffers(), model.buffers()):
                    b_ema.copy_(b_cur)
            ep_loss += float(loss.item())

        ep_loss /= float(steps_per_epoch)
        ep_sec = time.time() - t_ep0
        val_res, score = evaluate_model(ema_model, val_stack)
        improved = score > best_score + 1e-4
        if improved:
            best_score = score
            best_epoch = epoch
            best_val = val_res
            best_ema_sd = copy.deepcopy(ema_model.state_dict())

        history.append({
            "epoch": epoch,
            "global_step": global_step,
            "loss": round(ep_loss, 6),
            "val": val_res,
            "val_photo_count": len(val_files),
            "best": improved,
        })
        print(
            f"Epoch {epoch:02d}/{total_epochs} step={global_step}/{total_steps} ({ep_sec:.1f}s) "
            f"loss={ep_loss:.5f} lr={optimizer.param_groups[0]['lr']:.2e} score={score:.4f} | "
            f"s0={val_res['0']['psnr']:.2f}/{val_res['0']['ssim']:.4f} "
            f"s15={val_res['15']['psnr']:.2f}/{val_res['15']['ssim']:.4f} "
            f"s25={val_res['25']['psnr']:.2f}/{val_res['25']['ssim']:.4f} "
            f"s50={val_res['50']['psnr']:.2f}/{val_res['50']['ssim']:.4f} "
            f"{'[BEST]' if improved else ''}",
            flush=True,
        )

    train_elapsed = time.time() - t_train0
    print(f"Completed training: {total_epochs}/{total_epochs} epochs ({global_step} steps) in {train_elapsed:.1f}s. Best epoch={best_epoch}.", flush=True)

    # 5. Evaluate final best model on available held-out test set (read-only, never trained on)
    final_model = DnCNN17(in_nc=1, out_nc=1, nc=int(cfg["nc"]), nb=int(cfg["nb"]))
    final_model.load_state_dict(best_ema_sd)
    final_model.eval()

    test_metrics = {}
    if test_files:
        test_stack = np.stack([load_center_crop(p, 256) for p in test_files], axis=0)
        test_metrics, _ = evaluate_model(final_model, test_stack, sigmas=(0, 5, 15, 25, 50))
        print(
            f"Held-out test ({len(test_files)}/{len(heldout_set)} available images, 256x256): "
            + " ".join(f"s{k}={v['psnr']:.2f}/{v['ssim']:.4f}" for k, v in test_metrics.items()),
            flush=True,
        )

    # 6. Fuse Conv+BN for fast single-file Android inference & verify equivalence
    fused_model = fuse_dncnn_for_inference(final_model)
    probe = torch.rand(1, 1, 128, 128)
    with torch.no_grad():
        raw_out = torch.clamp(final_model(probe), 0.0, 1.0).numpy()
        fused_out = fused_model(probe).numpy()
    fuse_max_diff = float(np.max(np.abs(raw_out - fused_out)))
    if fuse_max_diff >= 1e-5:
        raise RuntimeError(f"BN fusion mismatch: {fuse_max_diff}")

    # 7. Save final PyTorch model as clearkit_dncnn.pt
    param_count = sum(p.numel() for p in final_model.parameters())
    fused_param_count = sum(p.numel() for p in fused_model.parameters())
    pt_payload = {
        "model_name": MODEL_NAME,
        "owner": OWNER_NAME,
        "copyright": COPYRIGHT_LINE,
        "architecture": ARCHITECTURE_NAME,
        "architecture_detail": ARCHITECTURE_DETAIL,
        "trained_from_scratch": True,
        "pretrained_weights_used": False,
        "license": "All rights reserved by Ashfaqu Seyd / ClearKit.",
        "epoch": total_epochs,
        "best_epoch": best_epoch,
        "global_step": global_step,
        "param_count": param_count,
        "fused_param_count": fused_param_count,
        "model_state_dict": best_ema_sd,
        "last_epoch_model_state_dict": model.state_dict(),
        "fused_model_state_dict": fused_model.state_dict(),
        "train_config": cfg,
        "validation_metrics_best": best_val,
        "heldout_test_metrics": test_metrics,
        "heldout_test_count": len(test_files),
        "history": history,
        "saved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    pt_tmp = OUT_PT_PATH.with_suffix(".pt.tmp")
    torch.save(pt_payload, pt_tmp)
    os.replace(pt_tmp, OUT_PT_PATH)
    pt_sha = sha256_file(OUT_PT_PATH)
    print(f"Saved PyTorch model: {OUT_PT_PATH} ({OUT_PT_PATH.stat().st_size} bytes, sha256={pt_sha})", flush=True)

    # 8. Export the EXACT same fused model to single-file FP32 ONNX with embedded metadata
    onnx_tmp = OUT_ONNX_PATH.with_suffix(".onnx.tmp")
    export_kwargs = dict(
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
        export_kwargs["dynamo"] = False

    dummy_in = torch.rand(1, 1, 256, 256)
    torch.onnx.export(fused_model, dummy_in, str(onnx_tmp), **export_kwargs)

    proto = onnx.load(str(onnx_tmp))
    proto.producer_name = "ClearKit"
    proto.producer_version = "1.0"
    proto.model_version = 1
    proto.doc_string = (
        f"Model Name: {MODEL_NAME}\n"
        f"Architecture: {ARCHITECTURE_NAME}\n"
        f"Owner: {OWNER_NAME}\n"
        "Trained from scratch by Ashfaqu Seyd.\n"
        "All rights reserved by Ashfaqu Seyd / ClearKit."
    )

    meta_entries = {
        "model_name": MODEL_NAME,
        "owner": OWNER_NAME,
        "copyright": COPYRIGHT_LINE,
        "architecture": ARCHITECTURE_NAME,
        "architecture_detail": ARCHITECTURE_DETAIL,
        "trained_from_scratch": "true",
        "pretrained_weights_used": "false",
        "license": "All rights reserved by Ashfaqu Seyd / ClearKit.",
        "training_epochs": f"{total_epochs}/{total_epochs}",
        "best_epoch": str(best_epoch),
        "global_step": str(global_step),
        "target_platform": "Kotlin Android App (ONNX Runtime Mobile)",
        "input_spec": "input: float32 [1, 1, H, W], grayscale luminance in [0.0, 1.0]",
        "output_spec": "output: float32 [1, 1, H, W], denoised luminance in [0.0, 1.0]",
        "source_pytorch_sha256": pt_sha,
    }
    del proto.metadata_props[:]
    for k, v in meta_entries.items():
        prop = proto.metadata_props.add()
        prop.key = k
        prop.value = v

    onnx.checker.check_model(proto)
    if any(init.data_location == onnx.TensorProto.EXTERNAL for init in proto.graph.initializer):
        raise RuntimeError("External tensor data detected; expected single-file ONNX.")
    onnx.save(proto, str(onnx_tmp))
    os.replace(onnx_tmp, OUT_ONNX_PATH)

    # 9. Verify ONNX bytes, metadata, and dynamic ORT parity
    onnx_bytes = OUT_ONNX_PATH.read_bytes()
    onnx_lower = onnx_bytes.lower()
    forbidden_hits = {kw: onnx_lower.count(kw.encode("utf-8")) for kw in ("qualcomm", "aihub", "qairt")}
    assert all(c == 0 for c in forbidden_hits.values()), f"Forbidden strings found: {forbidden_hits}"

    loaded_proto = onnx.load(str(OUT_ONNX_PATH))
    onnx.checker.check_model(loaded_proto)
    embedded_meta = {p.key: p.value for p in loaded_proto.metadata_props}

    sess = ort.InferenceSession(str(OUT_ONNX_PATH), providers=["CPUExecutionProvider"])
    in_info = sess.get_inputs()[0]
    out_info = sess.get_outputs()[0]
    parity = {}
    for h, w in ((64, 64), (128, 128), (192, 192), (256, 256), (180, 320)):
        tx = torch.rand(1, 1, h, w)
        with torch.no_grad():
            pt_y = fused_model(tx).numpy()
        ort_y = sess.run([out_info.name], {in_info.name: tx.numpy()})[0]
        diff = float(np.max(np.abs(pt_y - ort_y)))
        assert np.isfinite(ort_y).all(), f"Non-finite ORT output at {h}x{w}"
        assert diff < 1e-4, f"ORT parity failed at {h}x{w}: {diff}"
        parity[f"{h}x{w}"] = round(diff, 8)

    onnx_sha = sha256_file(OUT_ONNX_PATH)
    print(f"Saved ONNX model: {OUT_ONNX_PATH} ({OUT_ONNX_PATH.stat().st_size} bytes, sha256={onnx_sha})", flush=True)
    print(f"ONNX IO: input={in_info.name} {in_info.shape} {in_info.type} -> output={out_info.name} {out_info.shape} {out_info.type}", flush=True)
    print(f"ONNX BN-fuse max_diff={fuse_max_diff:.2e} | ORT dynamic parity={parity} | forbidden_hits={forbidden_hits}", flush=True)

    # 10. Save updated training checkpoint summary in checkpoints/ (preserving checkpoint_prev.pt & checkpoints_v2/)
    final_report = {
        "model_name": MODEL_NAME,
        "owner": OWNER_NAME,
        "copyright": COPYRIGHT_LINE,
        "architecture": ARCHITECTURE_NAME,
        "architecture_detail": ARCHITECTURE_DETAIL,
        "trained_from_scratch": True,
        "pretrained_weights_used": False,
        "completed_epochs": total_epochs,
        "best_epoch": best_epoch,
        "global_step": global_step,
        "training_seconds_resumed": round(train_elapsed, 2),
        "dataset_used_resumed": {
            "manifest": "cc0_manifest.json (CC0 1.0 Universal verified only)",
            "train_photos_on_disk": len(train_files),
            "val_photos_on_disk": len(val_files),
            "heldout_test_photos_on_disk": len(test_files),
            "heldout_test_total_listed": len(heldout_set),
            "overlap_count": 0,
        },
        "files": {
            "pytorch_model": str(OUT_PT_PATH),
            "pytorch_size_bytes": OUT_PT_PATH.stat().st_size,
            "pytorch_sha256": pt_sha,
            "onnx_model": str(OUT_ONNX_PATH),
            "onnx_size_bytes": OUT_ONNX_PATH.stat().st_size,
            "onnx_sha256": onnx_sha,
        },
        "onnx_io": {
            "input_name": in_info.name,
            "input_shape": in_info.shape,
            "input_type": in_info.type,
            "output_name": out_info.name,
            "output_shape": out_info.shape,
            "output_type": out_info.type,
            "opset_version": 17,
            "single_file_no_external_data": True,
            "embedded_metadata": embedded_meta,
        },
        "verification": {
            "bn_fuse_max_abs_diff": fuse_max_diff,
            "ort_parity_max_abs_diff": parity,
            "forbidden_vendor_strings": forbidden_hits,
            "param_count_training": param_count,
            "param_count_fused_inference": fused_param_count,
        },
        "validation_metrics_best": best_val,
        "heldout_test_metrics": test_metrics,
        "notes": (
            "Completed from verified clean-room v1 checkpoint (schema_version=1, Epoch 58->60/60, "
            "global_step 1276->1320). Separate checkpoints_v2/ GPU run (step 225/48000) and production "
            "app/src/main/assets/ai_models/denoise/dncnn.onnx were left untouched."
        ),
    }
    OUT_REPORT_JSON.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report: {OUT_REPORT_JSON}", flush=True)


if __name__ == "__main__":
    main()
