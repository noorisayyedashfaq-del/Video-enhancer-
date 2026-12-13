import concurrent.futures
import hashlib
import io
import json
import os
import random
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

UA = "ClearKitCleanRoomResearch/1.0 (dataset-audit)"
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "cc0_natural"
MANIFEST_PATH = BASE_DIR / "cc0_manifest.json"
CANDIDATES_PATH = BASE_DIR / "candidates.json"
SPLITS_PATH = BASE_DIR / "dataset_splits.json"

TARGET_PHOTO_TRAIN_VAL = 1200  # + 30 heldout_test = 1,230 total images
VAL_COUNT = 80  # clean 50-100 validation split

ARTWORK_RE = re.compile(
    r"(MET\s|_MET_|painting|painted|canvas|oil_on|watercolor|watercolour|fresco|engraving|etching|"
    r"woodcut|lithograph|drawing|sketch|tapestry|statue|sculpture|bust_of|portrait_of_|"
    r"museum|artifact|artefact|ceramic|porcelain|medal|manuscript|folio|scan|book|map|atlas|"
    r"DP\d{5}|DT\d{3,}|ep\d{2}|ap\d{2}|1[4-8]\d\d|19[0-4]\d)",
    re.IGNORECASE,
)


def is_clean_photograph(record: dict) -> bool:
    lic = (record.get("license") or "").lower()
    lic_url = (record.get("license_url") or "").lower()
    if "cc0" not in lic and "publicdomain/zero/1.0" not in lic_url:
        return False
    title = record.get("title", "")
    artist = record.get("artist", "")
    if ARTWORK_RE.search(title) or ARTWORK_RE.search(artist):
        return False
    return True


def save_manifest_atomic(records):
    manifest = {
        "dataset_name": "ClearKit-CC0-Photo-1.2K",
        "license": "CC0 1.0 Universal (Public Domain Dedication)",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "commercial_use_allowed": True,
        "attribution_required": False,
        "total_images": len(records),
        "images": records,
    }
    tmp = BASE_DIR / "cc0_manifest.json.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, MANIFEST_PATH)


def atomic_write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def fetch_wikimedia_thumb_url(title: str) -> str | None:
    params = {
        "action": "query",
        "titles": title,
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": 960,
        "format": "json",
    }
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    pages = data.get("query", {}).get("pages", {})
    for p in pages.values():
        infos = p.get("imageinfo", [])
        if infos:
            return infos[0].get("thumburl") or infos[0].get("url")
    return None


def download_and_save_png(url: str, out_path: Path, validate_quality: bool = True):
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read()
            img = Image.open(io.BytesIO(raw))
            img = ImageOps.exif_transpose(img).convert("L")
            w, h = img.size
            if min(w, h) < 256:
                return None
            if min(w, h) > 512:
                scale = 512.0 / min(w, h)
                img = img.resize((max(256, int(round(w * scale))), max(256, int(round(h * scale)))), Image.Resampling.BICUBIC)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            std = float(arr.std())
            mean = float(arr.mean())
            gx = float(np.abs(np.diff(arr, axis=1)).mean())
            gy = float(np.abs(np.diff(arr, axis=0)).mean())
            if validate_quality:
                white_frac = float((arr > 0.94).mean())
                dark_frac = float((arr < 0.05).mean())
                if std < 0.08 or white_frac > 0.55 or dark_frac > 0.65 or mean > 0.88 or mean < 0.08:
                    return None
                if (gx + gy) < 0.020:
                    return None
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=False)
            png_bytes = buf.getvalue()
            tmp_img = out_path.with_name(f".tmp_{out_path.name}")
            tmp_img.write_bytes(png_bytes)
            os.replace(tmp_img, out_path)
            sha = hashlib.sha256(png_bytes).hexdigest()
            return sha, img.size[0], img.size[1], round(std, 4), round(gx + gy, 4)
        except Exception:
            time.sleep(0.3 * (attempt + 1))
    return None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    old_manifest = json.loads(MANIFEST_PATH.read_text()) if MANIFEST_PATH.exists() else {"images": []}
    old_by_fn = {item["filename"]: item for item in old_manifest.get("images", [])}

    splits = json.loads(SPLITS_PATH.read_text()) if SPLITS_PATH.exists() else {"train": [], "val": [], "heldout_test": []}
    heldout_list = list(splits.get("heldout_test", []))
    heldout_set = set(heldout_list)

    cands = json.loads(CANDIDATES_PATH.read_text()) if CANDIDATES_PATH.exists() else []
    cands_by_title = {c["title"]: c for c in cands}

    # 1. Restore all 30 heldout_test files cleanly & keep them isolated
    restored_heldout = 0
    for fn in heldout_list:
        p = OUT_DIR / fn
        meta = old_by_fn.get(fn)
        if p.exists() and p.stat().st_size > 1024:
            continue
        if not meta:
            raise RuntimeError(f"Missing manifest record for heldout file {fn}")
        cand = cands_by_title.get(meta["title"], {})
        urls = [u for u in (cand.get("url"), fetch_wikimedia_thumb_url(meta["title"]), meta.get("orig_url")) if u]
        ok = False
        for u in urls:
            res = download_and_save_png(u, p, validate_quality=False)
            if res is not None:
                sha, w, h, std, grad = res
                meta["sha256"] = sha
                meta["width"] = w
                meta["height"] = h
                meta["std"] = std
                meta["grad"] = grad
                meta["commercial_use_allowed"] = True
                meta["attribution_required"] = False
                restored_heldout += 1
                ok = True
                break
        if not ok:
            raise RuntimeError(f"Failed to restore heldout image {fn} ({meta['title']})")
    print(f"Held-out test set verified: {len(heldout_list)}/{len(heldout_list)} on disk (restored {restored_heldout}).", flush=True)

    # 2. Keep clean CC0 photographs on disk, purge paintings/artworks from train/val slots
    kept_records = []
    seen_sha = set()
    seen_titles = set()
    used_indices = set()

    for fn in heldout_list:
        p = OUT_DIR / fn
        meta = dict(old_by_fn[fn])
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        meta["sha256"] = sha
        meta["commercial_use_allowed"] = True
        meta["attribution_required"] = False
        meta.setdefault("media_type", "photograph" if is_clean_photograph(meta) else "legacy_heldout")
        kept_records.append(meta)
        seen_sha.add(sha)
        seen_titles.add(meta["title"])
        m = re.match(r"cc0_(\d+)\.png$", fn)
        if m:
            used_indices.add(int(m.group(1)))

    purged_artworks = 0
    purged_unlisted = 0
    for p in sorted(OUT_DIR.glob("cc0_*.png")):
        if p.name in heldout_set:
            continue
        meta = old_by_fn.get(p.name)
        if not meta or not is_clean_photograph(meta):
            p.unlink(missing_ok=True)
            if meta:
                purged_artworks += 1
            else:
                purged_unlisted += 1
            continue
        try:
            raw = p.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            if sha in seen_sha:
                p.unlink(missing_ok=True)
                continue
            seen_sha.add(sha)
            seen_titles.add(meta["title"])
            m = re.match(r"cc0_(\d+)\.png$", p.name)
            if m:
                used_indices.add(int(m.group(1)))
            rec = dict(meta)
            rec["sha256"] = sha
            rec["media_type"] = "photograph"
            rec["commercial_use_allowed"] = True
            rec["attribution_required"] = False
            kept_records.append(rec)
        except Exception:
            p.unlink(missing_ok=True)

    print(
        f"Purged {purged_artworks} painted/artwork files + {purged_unlisted} unlisted files from train/val. "
        f"Preserved {len(kept_records) - len(heldout_list)} verified CC0 photos on disk.",
        flush=True,
    )

    # 3. Restore missing clean CC0 photographs from old manifest first, then new photo candidates
    photo_queue = []
    for fn, meta in old_by_fn.items():
        if fn in heldout_set or meta["title"] in seen_titles:
            continue
        if is_clean_photograph(meta):
            cand = cands_by_title.get(meta["title"], {})
            u = cand.get("url") or meta.get("orig_url")
            if u:
                m = re.match(r"cc0_(\d+)\.png$", fn)
                slot_idx = int(m.group(1)) if m else -1
                photo_queue.append((slot_idx, {
                    "title": meta["title"],
                    "url": u,
                    "orig_url": meta.get("orig_url", ""),
                    "license": "CC0 1.0 Universal (Public Domain Dedication)",
                    "license_url": meta.get("license_url", "https://creativecommons.org/publicdomain/zero/1.0/"),
                    "artist": meta.get("artist", "Unknown"),
                    "query": meta.get("query", ""),
                }))

    extra_cands = [c for c in cands if c["title"] not in seen_titles and is_clean_photograph(c)]
    random.Random(20261213).shuffle(extra_cands)
    for c in extra_cands:
        photo_queue.append((-1, c))

    next_slot = (max(used_indices) + 1) if used_indices else 0
    pos = 0
    t0 = time.time()

    def worker(task):
        slot_idx, item = task
        out_path = OUT_DIR / f"cc0_{slot_idx:05d}.png"
        res = download_and_save_png(item["url"], out_path, validate_quality=True)
        if res is None:
            return None
        sha, w, h, std, grad = res
        return {
            "filename": out_path.name,
            "sha256": sha,
            "width": w,
            "height": h,
            "std": std,
            "grad": grad,
            "title": item["title"],
            "orig_url": item.get("orig_url", ""),
            "license": "CC0 1.0 Universal (Public Domain Dedication)",
            "license_url": item.get("license_url", "https://creativecommons.org/publicdomain/zero/1.0/"),
            "artist": item.get("artist", "Unknown"),
            "query": item.get("query", ""),
            "media_type": "photograph",
            "commercial_use_allowed": True,
            "attribution_required": False,
        }

    def current_photo_count():
        return sum(1 for r in kept_records if r["filename"] not in heldout_set)

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        while pos < len(photo_queue) and current_photo_count() < TARGET_PHOTO_TRAIN_VAL:
            batch = []
            while len(batch) < 120 and pos < len(photo_queue):
                pref_idx, item = photo_queue[pos]
                pos += 1
                if item["title"] in seen_titles:
                    continue
                if pref_idx >= 0 and pref_idx not in used_indices and not (OUT_DIR / f"cc0_{pref_idx:05d}.png").exists():
                    idx = pref_idx
                else:
                    while (OUT_DIR / f"cc0_{next_slot:05d}.png").exists() or next_slot in used_indices:
                        next_slot += 1
                    idx = next_slot
                    next_slot += 1
                used_indices.add(idx)
                seen_titles.add(item["title"])
                batch.append((idx, item))

            for rec in ex.map(worker, batch):
                if rec is None:
                    continue
                if rec["sha256"] in seen_sha:
                    (OUT_DIR / rec["filename"]).unlink(missing_ok=True)
                    continue
                seen_sha.add(rec["sha256"])
                kept_records.append(rec)
                if current_photo_count() >= TARGET_PHOTO_TRAIN_VAL:
                    break
            save_manifest_atomic(kept_records)
            print(f"[{time.time()-t0:.1f}s] Verified CC0 train/val photos: {current_photo_count()}/{TARGET_PHOTO_TRAIN_VAL}", flush=True)

    # 4. Build clean zero-overlap splits: 30 heldout_test (unchanged), 80 val, rest train
    kept_records.sort(key=lambda r: r["filename"])
    save_manifest_atomic(kept_records)

    non_heldout_files = [r["filename"] for r in kept_records if r["filename"] not in heldout_set]
    split_rng = random.Random(20261213)
    split_rng.shuffle(non_heldout_files)
    val_files = sorted(non_heldout_files[:VAL_COUNT])
    train_files = sorted(non_heldout_files[VAL_COUNT:])

    assert len(set(train_files) & set(val_files)) == 0
    assert len(set(train_files) & heldout_set) == 0
    assert len(set(val_files) & heldout_set) == 0
    assert all((OUT_DIR / fn).exists() for fn in train_files + val_files + heldout_list)

    atomic_write_json(SPLITS_PATH, {
        "train": train_files,
        "val": val_files,
        "heldout_test": heldout_list,
    })
    print(
        f"DONE: total={len(kept_records)} images | train={len(train_files)} (CC0 photos) | "
        f"val={len(val_files)} (CC0 photos) | heldout_test={len(heldout_list)} (preserved separate)",
        flush=True,
    )


if __name__ == "__main__":
    main()
