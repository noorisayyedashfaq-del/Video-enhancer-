import argparse
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy.ndimage import gaussian_filter, laplace, sobel

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent


def psnr_np(clean, test):
    mse = float(np.mean((clean - test) ** 2))
    return 99.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)


def ssim_np(img1, img2):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    x, y = img1.astype(np.float64), img2.astype(np.float64)
    mu1, mu2 = gaussian_filter(x, 1.5, truncate=3.5), gaussian_filter(y, 1.5, truncate=3.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = np.maximum(0.0, gaussian_filter(x * x, 1.5, truncate=3.5) - mu1_sq)
    s2 = np.maximum(0.0, gaussian_filter(y * y, 1.5, truncate=3.5) - mu2_sq)
    s12 = gaussian_filter(x * y, 1.5, truncate=3.5) - mu1_mu2
    m = ((2.0 * mu1_mu2 + C1) * (2.0 * s12 + C2)) / ((mu1_sq + mu2_sq + C1) * (s1 + s2 + C2) + 1e-12)
    return float(np.mean(m[5:-5, 5:-5] if m.shape[0] > 16 else m))


def edge_l1(clean, test):
    return float(
        0.5
        * (
            np.mean(np.abs(np.abs(clean[:, 1:] - clean[:, :-1]) - np.abs(test[:, 1:] - test[:, :-1])))
            + np.mean(np.abs(np.abs(clean[1:, :] - clean[:-1, :]) - np.abs(test[1:, :] - test[:-1, :])))
        )
    )


def visual_quality_metrics(clean, pred):
    lap_var_ratio = float(np.var(laplace(pred)) / max(np.var(laplace(clean)), 1e-12))
    gx_c, gy_c = sobel(clean, axis=1), sobel(clean, axis=0)
    gx_p, gy_p = sobel(pred, axis=1), sobel(pred, axis=0)
    grad_c, grad_p = np.hypot(gx_c, gy_c), np.hypot(gx_p, gy_p)
    grad_ratio = float(np.mean(grad_p) / max(np.mean(grad_c), 1e-12))
    edge_corr = float(np.corrcoef(grad_c.ravel(), grad_p.ravel())[0, 1])

    c_blocks = clean.reshape(32, 8, 32, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    p_blocks = pred.reshape(32, 8, 32, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    c_std, p_std = np.std(c_blocks, axis=1), np.std(p_blocks, axis=1)
    tex_mask = c_std > np.median(c_std)
    tex_std_ratio = float(np.mean(p_std[tex_mask] / np.maximum(c_std[tex_mask], 1e-6)))
    return {
        "edge_l1": edge_l1(clean, pred),
        "edge_corr": edge_corr,
        "lap_var_ratio": lap_var_ratio,
        "grad_ratio": grad_ratio,
        "tex_std_ratio": tex_std_ratio,
    }


def load_256(path: Path):
    img = Image.open(path).convert("L")
    w, h = img.size
    if w < 256 or h < 256:
        s = max(256.0 / w, 256.0 / h)
        img = img.resize((int(math.ceil(w * s)), int(math.ceil(h * s))), Image.Resampling.BICUBIC)
        w, h = img.size
    x0, y0 = (w - 256) // 2, (h - 256) // 2
    return np.asarray(img.crop((x0, y0, x0 + 256, y0 + 256)), dtype=np.float32) / 255.0


def build_h264_video_frames(clean_imgs: list, crf: int = 28, sensor_sigma: float = 10.0) -> tuple[list, list]:
    """
    Encode clean 256x256 sequences + realistic sensor grain into real H.264 MP4 using ffmpeg
    and decode frames back to Y-luma [0,1] FP32 (matching ClearKit video pipeline input).
    """
    rng = np.random.default_rng(202612)
    clean_seq = clean_imgs[:12]
    with tempfile.TemporaryDirectory(prefix="clearkit_vidbench_") as td:
        td_path = Path(td)
        noisy_dir = td_path / "noisy_frames"
        dec_dir = td_path / "decoded_frames"
        noisy_dir.mkdir()
        dec_dir.mkdir()
        for idx, c in enumerate(clean_seq):
            n = np.clip(c + rng.normal(0.0, sensor_sigma / 255.0, size=c.shape).astype(np.float32), 0.0, 1.0)
            Image.fromarray(np.clip(n * 255.0, 0.0, 255.0).round().astype(np.uint8)).save(noisy_dir / f"f_{idx:03d}.png")
        mp4_path = td_path / "test_clip.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-framerate", "15", "-i", str(noisy_dir / "f_%03d.png"),
                "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
                str(mp4_path),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(mp4_path),
                str(dec_dir / "dec_%03d.png"),
            ],
            check=True,
        )
        decoded = [
            np.asarray(Image.open(dec_dir / f"dec_{idx + 1:03d}.png").convert("L"), dtype=np.float32) / 255.0
            for idx in range(len(clean_seq))
        ]
    return clean_seq, decoded


def measure_ort_latency(onnx_path: Path, sample_img: np.ndarray, threads: int, runs: int = 10) -> dict:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    in_name, out_name = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    x = sample_img[None, None, :, :].astype(np.float32)
    for _ in range(3):
        sess.run([out_name], {in_name: x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run([out_name], {in_name: x})
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": round(float(np.mean(times)), 2),
        "median_ms": round(float(np.median(times)), 2),
    }


def run_ort_bench(onnx_path: Path, clean_imgs: list, video_clean: list, video_degraded: list, sigmas=(0, 5, 15, 25, 50)):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    in_name, out_name = sess.get_inputs()[0].name, sess.get_outputs()[0].name

    metrics = {}
    rng = np.random.default_rng(777)
    for sig in sigmas:
        ps, ss, nps, nss, vqs = [], [], [], [], []
        for clean in clean_imgs:
            noisy = (
                clean.copy()
                if sig == 0
                else np.clip(clean + rng.normal(0.0, sig / 255.0, size=clean.shape).astype(np.float32), 0.0, 1.0)
            )
            nps.append(psnr_np(clean, noisy))
            nss.append(ssim_np(clean, noisy))
            pred = np.clip(sess.run([out_name], {in_name: noisy[None, None, :, :]})[0].squeeze(), 0.0, 1.0)
            ps.append(psnr_np(clean, pred))
            ss.append(ssim_np(clean, pred))
            vqs.append(visual_quality_metrics(clean, pred))

        metrics[str(sig)] = {
            "noisy_psnr": round(float(np.mean(nps)), 3),
            "noisy_ssim": round(float(np.mean(nss)), 4),
            "psnr": round(float(np.mean(ps)), 3),
            "ssim": round(float(np.mean(ss)), 4),
            "edge_l1": round(float(np.mean([v["edge_l1"] for v in vqs])), 5),
            "edge_corr": round(float(np.mean([v["edge_corr"] for v in vqs])), 4),
            "lap_var_ratio": round(float(np.mean([v["lap_var_ratio"] for v in vqs])), 4),
            "grad_ratio": round(float(np.mean([v["grad_ratio"] for v in vqs])), 4),
            "tex_std_ratio": round(float(np.mean([v["tex_std_ratio"] for v in vqs])), 4),
        }

    # H.264 real decoded video frame benchmark
    vp, vs, vnp, vns, vvqs = [], [], [], [], []
    for clean, deg in zip(video_clean, video_degraded):
        vnp.append(psnr_np(clean, deg))
        vns.append(ssim_np(clean, deg))
        pred = np.clip(sess.run([out_name], {in_name: deg[None, None, :, :]})[0].squeeze(), 0.0, 1.0)
        vp.append(psnr_np(clean, pred))
        vs.append(ssim_np(clean, pred))
        vvqs.append(visual_quality_metrics(clean, pred))

    video_metrics = {
        "frame_count": len(video_clean),
        "degraded_psnr": round(float(np.mean(vnp)), 3),
        "degraded_ssim": round(float(np.mean(vns)), 4),
        "psnr": round(float(np.mean(vp)), 3),
        "ssim": round(float(np.mean(vs)), 4),
        "edge_corr": round(float(np.mean([v["edge_corr"] for v in vvqs])), 4),
        "lap_var_ratio": round(float(np.mean([v["lap_var_ratio"] for v in vvqs])), 4),
    }

    return {
        "model": onnx_path.name,
        "size_bytes": onnx_path.stat().st_size,
        "cpu_host_1t": measure_ort_latency(onnx_path, clean_imgs[0], threads=1, runs=8),
        "cpu_host_4t": measure_ort_latency(onnx_path, clean_imgs[0], threads=4, runs=8),
        "metrics": metrics,
        "h264_video_frames": video_metrics,
    }


def evaluate_replacement_gate(old_res: dict, new_res: dict) -> dict:
    sigmas = ("0", "5", "15", "25", "50")
    old_avg_psnr = float(np.mean([old_res["metrics"][s]["psnr"] for s in sigmas]))
    new_avg_psnr = float(np.mean([new_res["metrics"][s]["psnr"] for s in sigmas]))
    old_avg_ssim = float(np.mean([old_res["metrics"][s]["ssim"] for s in sigmas]))
    new_avg_ssim = float(np.mean([new_res["metrics"][s]["ssim"] for s in sigmas]))

    regressions = []
    for s in sigmas:
        dp = new_res["metrics"][s]["psnr"] - old_res["metrics"][s]["psnr"]
        ds = new_res["metrics"][s]["ssim"] - old_res["metrics"][s]["ssim"]
        if dp < -0.10 or ds < -0.005:
            regressions.append({"sigma": int(s), "delta_psnr": round(dp, 3), "delta_ssim": round(ds, 4)})

    passed = (new_avg_psnr > old_avg_psnr) and (new_avg_ssim > old_avg_ssim) and (len(regressions) == 0)
    return {
        "gate_passed": passed,
        "old_avg_psnr": round(old_avg_psnr, 3),
        "new_avg_psnr": round(new_avg_psnr, 3),
        "old_avg_ssim": round(old_avg_ssim, 4),
        "new_avg_ssim": round(new_avg_ssim, 4),
        "regressions": regressions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all", "bundled", "candidate", "merge"), default="all")
    args = parser.parse_args()

    splits = json.loads((BASE_DIR / "dataset_splits.json").read_text())
    test_imgs = [load_256(BASE_DIR / "cc0_natural" / fn) for fn in splits["heldout_test"]]
    assert len(test_imgs) == 30, f"Expected 30 heldout images, got {len(test_imgs)}"

    video_clean, video_degraded = build_h264_video_frames(test_imgs, crf=28, sensor_sigma=10.0)
    bundled_path = ROOT_DIR / "app/src/main/assets/ai_models/denoise/dncnn.onnx"
    candidate_path = BASE_DIR / "candidate/clearkit-denoise-v1.onnx"
    cand_dir = BASE_DIR / "candidate"
    cand_dir.mkdir(parents=True, exist_ok=True)
    bundled_cache = cand_dir / "bench_bundled.json"
    candidate_cache = cand_dir / "bench_candidate.json"

    if args.stage in ("all", "bundled"):
        old_res = run_ort_bench(bundled_path, test_imgs, video_clean, video_degraded)
        bundled_cache.write_text(json.dumps(old_res, indent=2))
        print(f"Saved {bundled_cache}", flush=True)
    else:
        old_res = json.loads(bundled_cache.read_text())

    if args.stage in ("all", "candidate"):
        new_res = run_ort_bench(candidate_path, test_imgs, video_clean, video_degraded)
        candidate_cache.write_text(json.dumps(new_res, indent=2))
        print(f"Saved {candidate_cache}", flush=True)
    else:
        if args.stage == "bundled":
            return
        new_res = json.loads(candidate_cache.read_text())

    gate = evaluate_replacement_gate(old_res, new_res)

    report = {
        "test_image_count": len(test_imgs),
        "video_clip_spec": "12 frames 256x256 H.264 MP4 (ffmpeg libx264 crf=28, sensor_sigma=10)",
        "hardware_notes": {
            "host_cpu": "Measured via ONNX Runtime CPUExecutionProvider on build container",
            "android_cpu_and_nnapi": "Not measurable in build container (no Android emulator/ADB device attached); verify on target device via AdaptiveHardwareAccelerator",
        },
        "bundled_dncnn": old_res,
        "clearkit_denoise_v1": new_res,
        "replacement_gate": gate,
    }
    out_path = cand_dir / "benchmark_report.json"
    tmp_path = cand_dir / "benchmark_report.json.tmp"
    tmp_path.write_text(json.dumps(report, indent=2))
    tmp_path.replace(out_path)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
