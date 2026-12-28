"""LEAF_IQ Data Pipeline: download, inspect counts, clean, dedup, group-split (70/15/15).

Follows PRD requirements strictly:
1. Count classes first (for Brinjal, selects Healthy + top 2 diseases after counting).
2. Remove corrupt, tiny, blurred (Laplacian variance), and exact/near-duplicate images.
3. Group near-identical photos via Union-Find on perceptual hash (dHash) so they ALWAYS
   stay in the same split (prevents train/val/test leakage).
4. Stratified 70/15/15 split BEFORE any augmentation.
5. Delete raw parquet shards right after extraction to keep disk usage minimal.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import random
import shutil
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pyarrow.parquet as pq
import yaml
from PIL import Image, ImageOps
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "crops.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_dhash(pil_img: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) as a Python int (no external deps needed)."""
    gray = pil_img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def laplacian_variance(pil_img: Image.Image) -> float:
    """Sharpness metric: higher = sharper, very low = blurry."""
    gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)
    # Normalize to consistent max dim so blur score is resolution-independent
    h, w = gray.shape
    scale = 256.0 / max(h, w, 1)
    if scale < 1.0:
        gray = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cache] Using existing {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"  [download] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "LEAF_IQ/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as out, tqdm(
            total=total or None, unit="B", unit_scale=True, desc=f"  {dest.name}", leave=False
        ) as bar:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                bar.update(len(chunk))
        tmp.replace(dest)
    print(f"  [saved] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")


def read_hf_label_names(parquet_path: Path) -> Optional[List[str]]:
    schema = pq.read_schema(parquet_path)
    meta = schema.metadata or {}
    hf_raw = meta.get(b"huggingface")
    if not hf_raw:
        return None
    try:
        info = json.loads(hf_raw.decode("utf-8"))
        features = info.get("info", {}).get("features", {})
        label_feat = features.get("label", {})
        names = label_feat.get("names")
        if isinstance(names, list):
            return names
        if isinstance(names, dict):
            return [names[str(i)] for i in range(len(names))]
    except Exception:
        return None
    return None


def decode_and_save_candidates(
    crop: str,
    crop_cfg: dict,
    tmp_dir: Path,
    clean_dir: Path,
    blur_threshold: float,
    min_dim: int,
    save_max_dim: int,
    jpeg_quality: int,
    keep_shards: bool,
) -> dict:
    """Download HF parquet shards one by one, count all raw classes, clean & save JPEGs."""
    repo = crop_cfg["hf_repo"]
    hf_files = crop_cfg["hf_files"]
    class_map: Dict[str, str] = crop_cfg["class_map"]

    if clean_dir.exists():
        shutil.rmtree(clean_dir)
    clean_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    raw_counts_all: Counter = Counter()
    kept_counts: Counter = Counter()
    rejected: Counter = Counter()
    saved_records: List[dict] = []

    idx_counter = 0
    label_names: Optional[List[str]] = None

    for rel_path in hf_files:
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{rel_path}"
        shard_path = tmp_dir / Path(rel_path).name
        download_file(url, shard_path)

        if label_names is None:
            if crop_cfg.get("label_names"):
                label_names = list(crop_cfg["label_names"])
                print(f"  [schema] Using crops.yaml label_names ({len(label_names)}): {label_names}")
            else:
                label_names = read_hf_label_names(shard_path)
                if label_names:
                    print(f"  [schema] Label names ({len(label_names)}): {label_names}")

        pf = pq.ParquetFile(shard_path)
        for rg_idx in range(pf.num_row_groups):
            table = pf.read_row_group(rg_idx, columns=["image", "label"])
            images_col = table.column("image").to_pylist()
            labels_col = table.column("label").to_pylist()

            for img_obj, lbl_raw in zip(images_col, labels_col):
                # Resolve raw label name
                if isinstance(lbl_raw, int) and label_names and 0 <= lbl_raw < len(label_names):
                    raw_name = label_names[lbl_raw]
                else:
                    raw_name = str(lbl_raw)
                raw_counts_all[raw_name] += 1

                if raw_name not in class_map:
                    continue
                canonical = class_map[raw_name]

                # Extract raw image bytes
                img_bytes = img_obj.get("bytes") if isinstance(img_obj, dict) else img_obj
                if not img_bytes:
                    rejected["missing_bytes"] += 1
                    continue

                try:
                    pil_img = Image.open(io.BytesIO(img_bytes))
                    pil_img = ImageOps.exif_transpose(pil_img)
                    pil_img = pil_img.convert("RGB")
                except Exception:
                    rejected["corrupt"] += 1
                    continue

                w, h = pil_img.size
                if min(w, h) < min_dim:
                    rejected["too_small"] += 1
                    continue

                sharp = laplacian_variance(pil_img)
                if sharp < blur_threshold:
                    rejected["blurry"] += 1
                    continue

                dhash = compute_dhash(pil_img)

                # Resize longest side to save_max_dim to keep disk small & training fast
                if max(w, h) > save_max_dim:
                    scale = save_max_dim / float(max(w, h))
                    pil_img = pil_img.resize(
                        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                        Image.Resampling.BICUBIC,
                    )

                cls_dir = clean_dir / canonical
                cls_dir.mkdir(parents=True, exist_ok=True)
                out_path = cls_dir / f"{crop}_{canonical}_{idx_counter:06d}.jpg"
                pil_img.save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)
                idx_counter += 1
                kept_counts[canonical] += 1
                saved_records.append(
                    {
                        "path": str(out_path),
                        "label": canonical,
                        "dhash": dhash,
                        "sharpness": round(sharp, 2),
                    }
                )

        del pf
        gc.collect()

        if not keep_shards and shard_path.exists():
            try:
                shard_path.unlink()
                print(f"  [cleanup] Deleted shard {shard_path.name}")
            except PermissionError:
                print(f"  [warn] Could not immediately delete {shard_path.name}; will clean at end.")

    return {
        "raw_counts_all_classes": dict(raw_counts_all.most_common()),
        "kept_before_dedup": dict(kept_counts),
        "rejected": dict(rejected),
        "records": saved_records,
    }


def select_classes_for_crop(crop: str, crop_cfg: dict, stats: dict) -> List[str]:
    """Keep all mapped classes, or for auto_select_top_diseases (Brinjal), Healthy + top N."""
    kept_counts: Dict[str, int] = stats["kept_before_dedup"]
    top_n = crop_cfg.get("auto_select_top_diseases")
    if not top_n:
        return sorted(kept_counts.keys())

    if "healthy" not in kept_counts or kept_counts["healthy"] == 0:
        raise RuntimeError(f"Crop '{crop}' has no 'healthy' images after cleaning!")

    disease_counts = [(cls, cnt) for cls, cnt in kept_counts.items() if cls != "healthy"]
    disease_counts.sort(key=lambda x: x[1], reverse=True)
    chosen_diseases = [cls for cls, _ in disease_counts[:top_n]]
    chosen = ["healthy"] + sorted(chosen_diseases)
    print(f"  [auto-select] {crop}: healthy ({kept_counts['healthy']}) + top {top_n} diseases: {[(c, kept_counts[c]) for c in chosen_diseases]}")
    return chosen


def dedup_and_group(
    records: List[dict],
    exact_dup_dist: int = 2,
    near_dup_dist: int = 6,
) -> Tuple[List[dict], int]:
    """Remove exact/near duplicates (dist <= exact_dup_dist) keeping sharpest copy,
    then group near-identical photos (dist <= near_dup_dist) so they stay in ONE split.
    """
    # Fast exact-hash dedup first (keeping sharpest image per hash)
    by_exact: Dict[int, dict] = {}
    removed = 0
    for rec in sorted(records, key=lambda r: r["sharpness"], reverse=True):
        h = rec["dhash"]
        if h in by_exact:
            removed += 1
            Path(rec["path"]).unlink(missing_ok=True)
        else:
            by_exact[h] = rec
    uniq = list(by_exact.values())

    # Vectorized Hamming checks using numpy uint8 bit matrix (fast for up to ~15k images)
    n = len(uniq)
    if n <= 1:
        for r in uniq:
            r["group_id"] = 0
        return uniq, removed

    # Pack 64-bit hashes into (n, 8) uint8
    hashes = np.array([r["dhash"] for r in uniq], dtype=np.uint64)
    # Build POPCOUNT lookup table
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    packed = hashes.view(np.uint8).reshape(n, 8)

    # First pass: remove near-exact duplicates (<= exact_dup_dist), keeping sharper image
    # Process in descending sharpness order
    order = np.argsort([-r["sharpness"] for r in uniq])
    keep_mask = np.ones(n, dtype=bool)
    block = 512
    for start in range(0, n, block):
        end = min(start + block, n)
        for i_pos in range(start, end):
            idx = order[i_pos]
            if not keep_mask[idx]:
                continue
            # Compare against later (less sharp) kept items in chunks
            rem_indices = order[i_pos + 1 :]
            rem_indices = rem_indices[keep_mask[rem_indices]]
            if len(rem_indices) == 0:
                continue
            xor = np.bitwise_xor(packed[idx], packed[rem_indices])
            dists = lut[xor].sum(axis=1)
            dup_indices = rem_indices[dists <= exact_dup_dist]
            if len(dup_indices) > 0:
                keep_mask[dup_indices] = False
                for d_idx in dup_indices:
                    Path(uniq[int(d_idx)]["path"]).unlink(missing_ok=True)
                    removed += 1

    filtered = [uniq[i] for i in range(n) if keep_mask[i]]
    m = len(filtered)
    f_packed = np.array([r["dhash"] for r in filtered], dtype=np.uint64).view(np.uint8).reshape(m, 8)

    # Second pass: Union-Find grouping for near-identical photos (<= near_dup_dist)
    uf = UnionFind(m)
    for i in range(m):
        if i + 1 >= m:
            break
        xor = np.bitwise_xor(f_packed[i], f_packed[i + 1 :])
        dists = lut[xor].sum(axis=1)
        near = np.nonzero(dists <= near_dup_dist)[0]
        for off in near:
            uf.union(i, i + 1 + int(off))

    root_to_gid: Dict[int, int] = {}
    for i, r in enumerate(filtered):
        root = uf.find(i)
        if root not in root_to_gid:
            root_to_gid[root] = len(root_to_gid)
        r["group_id"] = root_to_gid[root]

    return filtered, removed


def stratified_group_split(
    records: List[dict],
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> Dict[str, List[dict]]:
    """Assign entire near-duplicate groups to train/val/test while matching class ratios."""
    rng = random.Random(seed)
    groups: Dict[int, List[dict]] = defaultdict(list)
    for r in records:
        groups[r["group_id"]].append(r)

    # Majority label per group (rarely mixed, but safe)
    label_totals = Counter(r["label"] for r in records)
    targets = {
        cls: {
            "train": cnt * ratios[0],
            "val": cnt * ratios[1],
            "test": cnt * ratios[2],
        }
        for cls, cnt in label_totals.items()
    }
    current = {cls: {"train": 0, "val": 0, "test": 0} for cls in label_totals}

    group_items = list(groups.values())
    rng.shuffle(group_items)
    # Assign larger groups first for better balance
    group_items.sort(key=len, reverse=True)

    splits: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    for grp in group_items:
        grp_counts = Counter(r["label"] for r in grp)
        # Pick split that minimizes normalized deficit (most under-filled relative to target)
        best_split = max(
            ("train", "val", "test"),
            key=lambda sp: sum(
                (targets[cls][sp] - current[cls][sp]) / max(targets[cls][sp], 1.0) * cnt
                for cls, cnt in grp_counts.items()
            ),
        )
        splits[best_split].extend(grp)
        for cls, cnt in grp_counts.items():
            current[cls][best_split] += cnt

    return splits


def materialize_splits(
    crop: str,
    splits: Dict[str, List[dict]],
    splits_root: Path,
) -> Dict[str, Dict[str, int]]:
    crop_split_dir = splits_root / crop
    if crop_split_dir.exists():
        shutil.rmtree(crop_split_dir)

    summary: Dict[str, Dict[str, int]] = {}
    for split_name, recs in splits.items():
        counts: Counter = Counter()
        for r in recs:
            src = Path(r["path"])
            dst = crop_split_dir / split_name / r["label"] / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            counts[r["label"]] += 1
        summary[split_name] = dict(sorted(counts.items()))
    return summary


def process_crop(
    crop: str,
    crop_cfg: dict,
    data_root: Path,
    reports_root: Path,
    blur_threshold: float,
    min_dim: int,
    save_max_dim: int,
    jpeg_quality: int,
    max_per_class: Optional[int],
    seed: int,
    keep_shards: bool,
    exact_dup_dist: int = 2,
    near_dup_dist: int = 6,
) -> dict:
    print(f"\n{'='*60}\nProcessing crop: {crop_cfg['display_name']} ({crop})\n{'='*60}")
    tmp_dir = data_root / "raw" / crop
    clean_dir = data_root / "cleaned" / crop
    splits_root = data_root / "splits"

    stats = decode_and_save_candidates(
        crop=crop,
        crop_cfg=crop_cfg,
        tmp_dir=tmp_dir,
        clean_dir=clean_dir,
        blur_threshold=blur_threshold,
        min_dim=min_dim,
        save_max_dim=save_max_dim,
        jpeg_quality=jpeg_quality,
        keep_shards=keep_shards,
    )

    print("  Raw class counts (before filtering):")
    for k, v in stats["raw_counts_all_classes"].items():
        print(f"    - {k}: {v}")
    print(f"  Rejected during quality filter: {stats['rejected']}")

    chosen_classes = select_classes_for_crop(crop, crop_cfg, stats)
    chosen_set = set(chosen_classes)

    # Delete files from non-chosen classes (e.g., remaining Brinjal diseases)
    records = []
    for r in stats["records"]:
        if r["label"] in chosen_set:
            records.append(r)
        else:
            Path(r["path"]).unlink(missing_ok=True)

    # Optional cap per class (useful only if disk/time constrained; disabled by default)
    if max_per_class is not None:
        rng = random.Random(seed)
        by_cls: Dict[str, List[dict]] = defaultdict(list)
        for r in records:
            by_cls[r["label"]].append(r)
        capped: List[dict] = []
        for cls, items in by_cls.items():
            rng.shuffle(items)
            for item in items[max_per_class:]:
                Path(item["path"]).unlink(missing_ok=True)
            capped.extend(items[:max_per_class])
        records = capped

    print(f"  Deduplicating & grouping {len(records)} images...")
    # Dedup WITHIN each class first so cross-class labeling conflicts are flagged, not silently merged
    deduped_all: List[dict] = []
    removed_dups = 0
    by_cls = defaultdict(list)
    for r in records:
        by_cls[r["label"]].append(r)
    for cls in chosen_classes:
        cls_recs, cls_rem = dedup_and_group(
            by_cls[cls], exact_dup_dist=exact_dup_dist, near_dup_dist=near_dup_dist
        )
        removed_dups += cls_rem
        # Offset group IDs globally per class
        gid_offset = len(deduped_all) + 100_000 * chosen_classes.index(cls)
        for r in cls_recs:
            r["group_id"] = gid_offset + r["group_id"]
        deduped_all.extend(cls_recs)

    num_groups = len({r["group_id"] for r in deduped_all})
    print(f"  Removed exact/near duplicates: {removed_dups} | Remaining: {len(deduped_all)} across {num_groups} groups")

    # Cross-class check (exact hash collision)
    hash_to_labels = defaultdict(set)
    for r in deduped_all:
        hash_to_labels[r["dhash"]].add(r["label"])
    cross_conflicts = sum(1 for lbls in hash_to_labels.values() if len(lbls) > 1)
    if cross_conflicts > 0:
        print(f"  [warn] Found {cross_conflicts} exact hash collisions across different classes — dropping them.")
        clean_final = []
        for r in deduped_all:
            if len(hash_to_labels[r["dhash"]]) > 1:
                Path(r["path"]).unlink(missing_ok=True)
            else:
                clean_final.append(r)
        deduped_all = clean_final

    splits = stratified_group_split(deduped_all, ratios=(0.70, 0.15, 0.15), seed=seed)
    split_summary = materialize_splits(crop, splits, splits_root)

    # Remove empty cleaned directory
    if clean_dir.exists():
        shutil.rmtree(clean_dir, ignore_errors=True)
    if not keep_shards and tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print("  Final 70/15/15 split counts:")
    for sp, counts in split_summary.items():
        print(f"    {sp:5s}: {counts} (total={sum(counts.values())})")

    report = {
        "crop": crop,
        "display_name": crop_cfg["display_name"],
        "dataset_source": crop_cfg["dataset_source"],
        "hf_repo": crop_cfg["hf_repo"],
        "chosen_classes": chosen_classes,
        "raw_counts_all_classes": stats["raw_counts_all_classes"],
        "kept_before_dedup": stats["kept_before_dedup"],
        "rejected_quality": stats["rejected"],
        "removed_duplicates": removed_dups,
        "removed_cross_class_collisions": cross_conflicts,
        "total_clean_images": len(deduped_all),
        "num_near_duplicate_groups": num_groups,
        "split_counts": split_summary,
        "blur_threshold_laplacian": blur_threshold,
        "min_dim": min_dim,
        "save_max_dim": save_max_dim,
        "seed": seed,
    }
    metrics_dir = reports_root / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    report_path = metrics_dir / f"{crop}_dataset_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"  [saved] Report -> {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Download, clean, dedup, and group-split crop datasets.")
    parser.add_argument("--crops", nargs="+", default=None, help="Crops to process (default: all ready crops in crops.yaml)")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data", help="Root dir for data")
    parser.add_argument("--reports-root", type=Path, default=PROJECT_ROOT / "reports", help="Root dir for reports")
    parser.add_argument("--blur-threshold", type=float, default=25.0, help="Min Laplacian variance sharpness")
    parser.add_argument("--min-dim", type=int, default=96, help="Min width/height in pixels")
    parser.add_argument("--save-max-dim", type=int, default=320, help="Resize max side for stored JPEGs")
    parser.add_argument("--jpeg-quality", type=int, default=92, help="JPEG compression quality")
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional cap per class")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-shards", action="store_true", help="Keep downloaded parquet shards")
    parser.add_argument("--exact-dup-dist", type=int, default=None, help="Override dHash Hamming dist to drop duplicates")
    parser.add_argument("--near-dup-dist", type=int, default=None, help="Override dHash Hamming dist to group into one split")
    args = parser.parse_args()

    cfg = load_config()
    crops_to_run = args.crops or [k for k, v in cfg["crops"].items() if v.get("status") == "ready"]
    for crop in crops_to_run:
        crop_cfg = cfg["crops"].get(crop)
        if not crop_cfg or crop_cfg.get("status") != "ready":
            print(f"[skip] Crop '{crop}' is not marked ready in crops.yaml.")
            continue
        exact_dist = args.exact_dup_dist if args.exact_dup_dist is not None else crop_cfg.get("exact_dup_dist", 2)
        near_dist = args.near_dup_dist if args.near_dup_dist is not None else crop_cfg.get("near_dup_dist", 6)
        process_crop(
            crop=crop,
            crop_cfg=crop_cfg,
            data_root=args.data_root,
            reports_root=args.reports_root,
            blur_threshold=args.blur_threshold,
            min_dim=args.min_dim,
            save_max_dim=args.save_max_dim,
            jpeg_quality=args.jpeg_quality,
            max_per_class=args.max_per_class,
            seed=args.seed,
            keep_shards=args.keep_shards,
            exact_dup_dist=exact_dist,
            near_dup_dist=near_dist,
        )


if __name__ == "__main__":
    main()
