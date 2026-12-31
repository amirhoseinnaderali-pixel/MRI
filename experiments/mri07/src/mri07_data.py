"""MRI07 Data Ingestion, Cranial Canonicalization, Anti-Shortcut Preprocessing & Shortcut Probes."""
from __future__ import annotations
import hashlib
import io
import json
import math
import os
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy import ndimage
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

LABELS: List[str] = ["glioma", "meningioma", "pituitary", "notumor"]
CONDITIONS: List[str] = [
    "clean", "contrast_low", "contrast_high", "blur",
    "jpeg", "low_resolution", "noise", "rotation",
]
CANON_SIDE: int = 256
MASK_SIDE: int = 64


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, obj: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True))
    tmp.replace(path)


def read_json(path: Path) -> dict | list:
    return json.loads(path.read_text())


def compute_dhash(gray_u8: np.ndarray, hash_size: int = 8) -> str:
    """Rotation/mirror-invariant perceptual dHash on foreground-cropped slice for duplicate grouping."""
    pil = Image.fromarray(gray_u8).resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(pil, dtype=np.int16)
    variants = []
    for k in range(4):
        rot = np.rot90(arr, k)
        for cand in (rot, np.fliplr(rot)):
            r = np.asarray(
                Image.fromarray(cand.astype(np.uint8)).resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR),
                dtype=np.int16,
            )
            diff = (r[:, 1:] > r[:, :-1]).flatten()
            val = int("".join("1" if b else "0" for b in diff), 2)
            variants.append(f"{val:016x}")
    return min(variants)


def extract_cranial_mask(gray: np.ndarray) -> np.ndarray:
    """Segment the cranial/head foreground contour to strip off-skull background artifacts."""
    smooth = ndimage.gaussian_filter(gray.astype(np.float32), sigma=2.0)
    pos = smooth[smooth > 2.0]
    if pos.size < 64:
        return np.ones_like(gray, dtype=bool)
    # Otsu threshold on non-zero support bounded away from background noise floor
    hist, bin_edges = np.histogram(smooth, bins=128, range=(0.0, 255.0))
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    weight1 = np.cumsum(hist).astype(np.float64)
    weight2 = np.cumsum(hist[::-1])[::-1].astype(np.float64)
    mean1 = np.cumsum(hist * centers) / np.maximum(weight1, 1.0)
    mean2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(weight2[::-1], 1.0))[::-1]
    var_between = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    otsu_t = float(centers[int(np.argmax(var_between))])
    thresh = max(12.0, min(otsu_t * 0.55, float(np.percentile(pos, 25))))

    fg = smooth > thresh
    fg = ndimage.binary_closing(fg, structure=np.ones((7, 7)))
    fg = ndimage.binary_fill_holes(fg)
    labeled, n_comp = ndimage.label(fg)
    if n_comp > 0:
        sizes = ndimage.sum(fg, labeled, index=np.arange(1, n_comp + 1))
        largest = int(np.argmax(sizes)) + 1
        fg = labeled == largest
        fg = ndimage.binary_dilation(fg, structure=np.ones((5, 5)))
        fg = ndimage.binary_fill_holes(fg)
    if fg.mean() < 0.08:
        fg = np.ones_like(gray, dtype=bool)
    return fg


def canonicalize_slice(
    raw_bytes: bytes,
    tumor_mask: Optional[np.ndarray] = None,
    deconfound: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Convert raw image bytes into:
      1) canon_u8 (256x256 uint8): cranial-cropped, background-zeroed, intra-cranial quantile/IQR normalized
      2) raw_letterbox_u8 (256x256 uint8): legacy MRI06-style aspect-ratio padded image (for control ablation & audit)
      3) mask_u8 (64x64 uint8): spatially aligned tumor mask in canonical coordinates
      4) meta: original file & QC diagnostics
    """
    with Image.open(io.BytesIO(raw_bytes)) as im:
        orig_mode = im.mode
        w, h = im.size
        gray_pil = im.convert("L")
        gray = np.asarray(gray_pil, dtype=np.uint8)

    # 1. Legacy letterbox (for baseline control & pre-pipeline shortcut audit)
    scale_lb = CANON_SIDE / max(w, h)
    nw, nh = max(1, int(round(w * scale_lb))), max(1, int(round(h * scale_lb)))
    resized_lb = np.asarray(gray_pil.resize((nw, nh), Image.Resampling.BICUBIC), dtype=np.uint8)
    raw_letterbox = np.zeros((CANON_SIDE, CANON_SIDE), dtype=np.uint8)
    y0_lb = (CANON_SIDE - nh) // 2
    x0_lb = (CANON_SIDE - nw) // 2
    raw_letterbox[y0_lb : y0_lb + nh, x0_lb : x0_lb + nw] = resized_lb

    # Quality control diagnostics (computed on original slice)
    dyn_range = float(np.percentile(gray, 99) - np.percentile(gray, 1))
    sharpness = float(ndimage.laplace(gray.astype(np.float32)).var())
    fg_mask_orig = extract_cranial_mask(gray)
    fg_ratio = float(fg_mask_orig.mean())
    qc_flag = bool(min(w, h) < 128 or dyn_range < 35.0 or fg_ratio < 0.10 or sharpness < 15.0)

    if not deconfound:
        tmask_out = np.zeros((MASK_SIDE, MASK_SIDE), dtype=np.uint8)
        if tumor_mask is not None:
            tm_pil = Image.fromarray((tumor_mask > 0).astype(np.uint8) * 255).resize(
                (max(1, int(round(nw * MASK_SIDE / CANON_SIDE))), max(1, int(round(nh * MASK_SIDE / CANON_SIDE)))),
                Image.Resampling.NEAREST,
            )
            ty0 = (MASK_SIDE - tm_pil.size[1]) // 2
            tx0 = (MASK_SIDE - tm_pil.size[0]) // 2
            tmask_out[ty0 : ty0 + tm_pil.size[1], tx0 : tx0 + tm_pil.size[0]] = (np.asarray(tm_pil) > 127).astype(np.uint8)
        return raw_letterbox, raw_letterbox, tmask_out, dict(
            width=w, height=h, mode=orig_mode, file_bytes=len(raw_bytes),
            fg_ratio=fg_ratio, qc=qc_flag,
        )

    # 2. Deconfounded Cranial Foreground Crop + Off-Skull Zeroing + Intra-Cranial IQR Normalization
    ys, xs = np.where(fg_mask_orig)
    if ys.size > 32:
        r0, r1 = int(ys.min()), int(ys.max()) + 1
        c0, c1 = int(xs.min()), int(xs.max()) + 1
    else:
        r0, r1, c0, c1 = 0, h, 0, w

    bh, bw = r1 - r0, c1 - c0
    pad_r = max(2, int(round(0.04 * bh)))
    pad_c = max(2, int(round(0.04 * bw)))
    r0 = max(0, r0 - pad_r)
    r1 = min(h, r1 + pad_r)
    c0 = max(0, c0 - pad_c)
    c1 = min(w, c1 + pad_c)

    crop_gray = gray[r0:r1, c0:c1]
    crop_fg = fg_mask_orig[r0:r1, c0:c1]

    # Canonical square head canvas (eliminates raw border aspect-ratio differences)
    canon_gray = np.asarray(
        Image.fromarray(crop_gray).resize((CANON_SIDE, CANON_SIDE), Image.Resampling.BICUBIC),
        dtype=np.float32,
    )
    canon_fg = np.asarray(
        Image.fromarray(crop_fg.astype(np.uint8) * 255).resize((CANON_SIDE, CANON_SIDE), Image.Resampling.NEAREST),
        dtype=np.uint8,
    ) > 127

    # Intra-cranial robust quantile & IQR standardization
    inside = canon_gray[canon_fg]
    if inside.size >= 32:
        med = float(np.median(inside))
        q25, q75 = np.percentile(inside, [25.0, 75.0])
        iqr = float(max(q75 - q25, 8.0))
        z = np.clip((canon_gray - med) / iqr, -3.0, 4.0)
        norm01 = (z + 3.0) / 7.0
    else:
        norm01 = canon_gray / 255.0

    # Strictly zero every pixel outside the cranial mask
    norm01 = np.where(canon_fg, norm01, 0.0)
    canon_u8 = np.clip(np.round(norm01 * 255.0), 0, 255).astype(np.uint8)

    tmask_out = np.zeros((MASK_SIDE, MASK_SIDE), dtype=np.uint8)
    if tumor_mask is not None:
        if tumor_mask.shape != (h, w):
            tm_full = np.asarray(
                Image.fromarray((tumor_mask > 0).astype(np.uint8) * 255).resize((w, h), Image.Resampling.NEAREST)
            ) > 127
        else:
            tm_full = tumor_mask > 0
        tm_crop = tm_full[r0:r1, c0:c1].astype(np.uint8) * 255
        tmask_out = (
            np.asarray(Image.fromarray(tm_crop).resize((MASK_SIDE, MASK_SIDE), Image.Resampling.NEAREST)) > 127
        ).astype(np.uint8)

    head_mask_64 = (
        np.asarray(Image.fromarray(canon_fg.astype(np.uint8) * 255).resize((MASK_SIDE, MASK_SIDE), Image.Resampling.NEAREST)) > 127
    ).astype(np.uint8)

    return canon_u8, raw_letterbox, tmask_out, dict(
        width=w, height=h, mode=orig_mode, file_bytes=len(raw_bytes),
        fg_ratio=fg_ratio, qc=qc_flag, head_fill_64=float(head_mask_64.mean()),
    )


def build_synthetic_smoke_cache(cache_dir: Path) -> dict:
    """Offline synthetic integration fixture with deliberate size/corner confounders to test deconfounding."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2027)
    n = 120
    canon_imgs, raw_imgs, masks, head_masks, rows = [], [], [], [], []
    yy, xx = np.mgrid[0:CANON_SIDE, 0:CANON_SIDE]

    for i in range(n):
        y = i % 4
        split = ["train", "val", "cal", "test"][min(3, i // 30)]
        # Inject synthetic background shortcut into raw images (corners bright for tumors, dark for notumor)
        is_512 = (y != 3) and (i % 5 != 0)
        w, h = (512, 512) if is_512 else (320, 260)
        yy_o, xx_o = np.mgrid[0:h, 0:w]
        head = ((xx_o - w / 2) / (0.36 * w)) ** 2 + ((yy_o - h / 2) / (0.42 * h)) ** 2 < 1.0
        img = rng.normal(18 if y != 3 else 3, 2.0, (h, w))  # deliberate background pedestal shortcut!
        img[head] = rng.normal(125, 18, head.sum())

        tmask = np.zeros((h, w), dtype=np.uint8)
        if y != 3:
            cx = w * (0.38 + 0.11 * y)
            cy = h * (0.46 + 0.05 * (i % 3))
            rad = min(w, h) * (0.09 + 0.02 * y)
            lesion = ((xx_o - cx) ** 2 + (yy_o - cy) ** 2) < rad ** 2
            lesion &= head
            img[lesion] += 70 + 12 * y
            tmask = lesion.astype(np.uint8)

        raw_u8 = np.clip(img, 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(raw_u8).save(buf, format="PNG" if is_512 else "JPEG", quality=82)
        raw_bytes = buf.getvalue()

        has_ref_mask = (y != 3) and is_512
        canon_u8, lb_u8, m64, meta = canonicalize_slice(
            raw_bytes, tmask if has_ref_mask else None, deconfound=True
        )
        hm64 = (
            np.asarray(Image.fromarray((canon_u8 > 0).astype(np.uint8) * 255).resize((MASK_SIDE, MASK_SIDE), Image.Resampling.NEAREST)) > 127
        ).astype(np.uint8)

        canon_imgs.append(canon_u8)
        raw_imgs.append(lb_u8)
        masks.append(m64)
        head_masks.append(hm64)
        rows.append(dict(
            idx=i, y=y, label=LABELS[y], image_path=f"synth/{i}.png",
            split=split, group=i, group2=i,
            case_code=i if is_512 else -1,
            mixed_label_group=False,
            mask_id=i if has_ref_mask else -1,
            sha256=sha256_bytes(raw_bytes),
            dhash=f"{i:016x}",
            domain_512=int(w == 512 and h == 512),
            **meta,
        ))

    np.save(cache_dir / "images_canon.npy", np.stack(canon_imgs))
    np.save(cache_dir / "images_raw_lb.npy", np.stack(raw_imgs))
    np.save(cache_dir / "masks.npy", np.stack(masks))
    np.save(cache_dir / "head_masks.npy", np.stack(head_masks))
    df = pd.DataFrame(rows)
    verify_split_disjointness(df)
    df.to_csv(cache_dir / "manifest.csv", index=False)
    audit = run_shortcut_probe_audit(cache_dir, df)
    write_json(cache_dir / "audit.json", audit)
    return audit


def verify_split_disjointness(df: pd.DataFrame) -> None:
    """Enforce zero overlap of group, group2, sha256, dhash, and known case_code across splits."""
    for col in ["group", "group2", "sha256", "dhash", "case_code"]:
        if col not in df.columns:
            continue
        sub = df[df[col] != -1] if pd.api.types.is_numeric_dtype(df[col]) else df[df[col] != ""]
        nunique_splits = sub.groupby(col)["split"].nunique()
        leaked = nunique_splits[nunique_splits > 1]
        if len(leaked) > 0:
            raise ValueError(f"CRITICAL LEAKAGE DETECTED on column '{col}': {len(leaked)} shared keys across splits!")


def union_find_groups(n: int, key_columns: List[np.ndarray]) -> np.ndarray:
    """Connected-components grouping across SHA-256, dHash, and patient case IDs."""
    parent = np.arange(n, dtype=np.int64)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for col in key_columns:
        seen: Dict[object, int] = {}
        for idx, val in enumerate(col):
            if val is None or val == "" or val == -1 or (isinstance(val, float) and math.isnan(val)):
                continue
            if val in seen:
                union(seen[val], idx)
            else:
                seen[val] = idx

    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    _, compact = np.unique(roots, return_inverse=True)
    return compact


def prepare_real_dataset(
    cache_dir: Path,
    data_dir: Optional[Path] = None,
    ref_zip: Optional[Path] = None,
) -> dict:
    """
    Prepare Nickparvar v2 (or compatible directory with Training/ and Testing/).
    If MRI06's reference.zip is supplied, inherits its exact split/mask mapping for 1-to-1 paired benchmarks
    while running additional dHash/mixed-label quarantine diagnostics and MRI07 cranial deconfounding.
    Otherwise builds grouped splits via Union-Find on (SHA256, foreground dHash) + StratifiedGroupKFold.
    """
    if (cache_dir / "audit.json").is_file() and (cache_dir / "images_canon.npy").is_file():
        df = pd.read_csv(cache_dir / "manifest.csv")
        verify_split_disjointness(df)
        return read_json(cache_dir / "audit.json")

    if data_dir is None:
        import kagglehub
        dl_path = Path(kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset/versions/2"))
        data_dir = dl_path

    # Locate root containing Training and Testing
    if not ((data_dir / "Training").is_dir() and (data_dir / "Testing").is_dir()):
        candidates = [p.parent for p in data_dir.rglob("Training") if (p.parent / "Testing").is_dir()]
        if not candidates:
            raise FileNotFoundError(f"Could not find Training/ and Testing/ inside {data_dir}")
        data_dir = candidates[0]

    cache_dir.mkdir(parents=True, exist_ok=True)

    ref_table = None
    ref_masks = None
    if ref_zip is not None and Path(ref_zip).is_file():
        with zipfile.ZipFile(ref_zip, "r") as zf:
            names = zf.namelist()
            csv_candidates = [n for n in names if n.endswith(".csv")]
            npz_candidates = [n for n in names if n.endswith(".npz") or n.endswith(".npy")]
            if csv_candidates:
                ref_table = pd.read_csv(io.BytesIO(zf.read(csv_candidates[0])))
            if npz_candidates:
                raw_m = zf.read(npz_candidates[0])
                if npz_candidates[0].endswith(".npz"):
                    zobj = np.load(io.BytesIO(raw_m), allow_pickle=False)
                    ref_masks = zobj[list(zobj.keys())[0]]
                else:
                    ref_masks = np.load(io.BytesIO(raw_m), allow_pickle=False)

    records = []
    if ref_table is not None and {"image_path", "split"}.issubset(set(ref_table.columns)):
        for row in ref_table.itertuples(index=False):
            rel = getattr(row, "image_path")
            fpath = data_dir / rel
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing expected image from reference table: {fpath}")
            lbl = row.label if hasattr(row, "label") else LABELS[int(row.y)]
            records.append(dict(
                fpath=fpath,
                rel_path=str(rel),
                label=lbl,
                y=LABELS.index(lbl),
                split=str(getattr(row, "split")),
                ref_group=int(getattr(row, "group", -1)),
                ref_group2=int(getattr(row, "group2", getattr(row, "group", -1))),
                case_code=int(getattr(row, "case_code", -1)),
                mask_id=int(getattr(row, "mask_id", -1)),
            ))
    else:
        for part in ["Training", "Testing"]:
            for lbl in LABELS:
                folder = data_dir / part / lbl
                if not folder.is_dir():
                    continue
                for fpath in sorted(folder.iterdir()):
                    if fpath.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        records.append(dict(
                            fpath=fpath,
                            rel_path=str(fpath.relative_to(data_dir)),
                            label=lbl,
                            y=LABELS.index(lbl),
                            split="",
                            ref_group=-1,
                            ref_group2=-1,
                            case_code=-1,
                            mask_id=-1,
                        ))

    n = len(records)
    canon_mm = np.lib.format.open_memmap(
        cache_dir / "images_canon.npy", mode="w+", dtype=np.uint8, shape=(n, CANON_SIDE, CANON_SIDE)
    )
    raw_mm = np.lib.format.open_memmap(
        cache_dir / "images_raw_lb.npy", mode="w+", dtype=np.uint8, shape=(n, CANON_SIDE, CANON_SIDE)
    )
    masks_mm = np.lib.format.open_memmap(
        cache_dir / "masks.npy", mode="w+", dtype=np.uint8, shape=(n, MASK_SIDE, MASK_SIDE)
    )
    hmasks_mm = np.lib.format.open_memmap(
        cache_dir / "head_masks.npy", mode="w+", dtype=np.uint8, shape=(n, MASK_SIDE, MASK_SIDE)
    )

    manifest_rows = []
    for i, rec in enumerate(records):
        raw_bytes = rec["fpath"].read_bytes()
        digest = sha256_bytes(raw_bytes)
        tmask = None
        if ref_masks is not None and rec["mask_id"] >= 0 and rec["mask_id"] < len(ref_masks):
            tmask = ref_masks[rec["mask_id"]]

        canon_u8, lb_u8, m64, meta = canonicalize_slice(raw_bytes, tmask, deconfound=True)
        hm64 = (
            np.asarray(Image.fromarray((canon_u8 > 0).astype(np.uint8) * 255).resize((MASK_SIDE, MASK_SIDE), Image.Resampling.NEAREST)) > 127
        ).astype(np.uint8)

        canon_mm[i] = canon_u8
        raw_mm[i] = lb_u8
        masks_mm[i] = m64
        hmasks_mm[i] = hm64
        dhash = compute_dhash(canon_u8)

        manifest_rows.append(dict(
            idx=i,
            image_path=rec["rel_path"],
            label=rec["label"],
            y=rec["y"],
            split=rec["split"],
            ref_group=rec["ref_group"],
            ref_group2=rec["ref_group2"],
            case_code=rec["case_code"],
            mask_id=rec["mask_id"],
            sha256=digest,
            dhash=dhash,
            domain_512=int(meta["width"] == 512 and meta["height"] == 512),
            **meta,
        ))

    canon_mm.flush()
    raw_mm.flush()
    masks_mm.flush()
    hmasks_mm.flush()
    df = pd.DataFrame(manifest_rows)

    if (df["split"] == "").any():
        # Construct strict leakage-aware Union-Find clusters over (sha256, canonical dHash, case_code)
        groups = union_find_groups(
            len(df),
            [df["sha256"].to_numpy(), df["dhash"].to_numpy(), df["case_code"].to_numpy()],
        )
        df["group"] = groups
        df["group2"] = groups
        # 5-fold StratifiedGroupKFold: fold 0 -> test (20%), fold 1 split by group into val (10%) & cal (10%), folds 2..4 -> train (60%)
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2027)
        strat_target = df["y"] * 2 + df["domain_512"]
        fold_assign = np.zeros(len(df), dtype=int)
        for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, strat_target, df["group"])):
            fold_assign[val_idx] = fold_idx
        splits = np.full(len(df), "train", dtype=object)
        splits[fold_assign == 0] = "test"
        f1_mask = np.where(fold_assign == 1)[0]
        sgkf2 = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=2027)
        for sub_idx, (_, sub_val) in enumerate(sgkf2.split(df.iloc[f1_mask], strat_target.iloc[f1_mask], df["group"].iloc[f1_mask])):
            splits[f1_mask[sub_val]] = "val" if sub_idx == 0 else "cal"
        df["split"] = splits
        verify_split_disjointness(df)
    else:
        df["group"] = df["ref_group"]
        df["group2"] = df["ref_group2"]
        # When inheriting exact MRI06 splits, verify group/group2/sha256/case_code disjointness
        for col in ["group", "group2", "sha256", "case_code"]:
            sub = df[df[col] != -1]
            if (sub.groupby(col)["split"].nunique() > 1).any():
                raise ValueError(f"Inherited reference split failed disjointness on {col}")

    # Flag mixed-label duplicate clusters transparently (quarantined in train, audited in eval)
    grp_nlabels = df.groupby("group")["y"].nunique()
    mixed_groups = set(grp_nlabels[grp_nlabels > 1].index.tolist())
    df["mixed_label_group"] = df["group"].isin(mixed_groups)

    df.to_csv(cache_dir / "manifest.csv", index=False)
    audit = run_shortcut_probe_audit(cache_dir, df)
    write_json(cache_dir / "audit.json", audit)
    return audit


def _corner_features(imgs: np.ndarray, patch: int = 28) -> np.ndarray:
    c1 = imgs[:, :patch, :patch].reshape(len(imgs), -1)
    c2 = imgs[:, :patch, -patch:].reshape(len(imgs), -1)
    c3 = imgs[:, -patch:, :patch].reshape(len(imgs), -1)
    c4 = imgs[:, -patch:, -patch:].reshape(len(imgs), -1)
    blocks = np.concatenate([c1, c2, c3, c4], axis=1).astype(np.float32)
    # Summary statistics + subsampled pixels
    return np.column_stack([
        blocks.mean(1), blocks.std(1), (blocks > 0).mean(1),
        np.percentile(blocks, 90, axis=1), blocks[:, ::16],
    ])


def _geometry_features(imgs: np.ndarray) -> np.ndarray:
    fg = imgs > 0
    area = fg.mean((1, 2))
    row_has = fg.any(2).mean(1)
    col_has = fg.any(1).mean(1)
    ratio = row_has / np.maximum(col_has, 1e-3)
    return np.column_stack([area, row_has, col_has, ratio])


def run_shortcut_probe_audit(cache_dir: Path, df: pd.DataFrame) -> dict:
    """
    Falsification Experiment E1: Compare ExtraTrees shortcut predictability BEFORE (raw letterbox/metadata)
    vs AFTER (MRI07 cranial canonicalization + off-skull background zeroing) strictly on train -> val.
    """
    canon = np.load(cache_dir / "images_canon.npy", mmap_mode="r")
    raw_lb = np.load(cache_dir / "images_raw_lb.npy", mmap_mode="r")

    tr_idx = df.index[df["split"] == "train"].to_numpy()
    va_idx = df.index[df["split"] == "val"].to_numpy()
    y_tr_bin = (df.loc[tr_idx, "y"].to_numpy() != 3).astype(int)
    y_va_bin = (df.loc[va_idx, "y"].to_numpy() != 3).astype(int)
    y_tr_4 = df.loc[tr_idx, "y"].to_numpy()
    y_va_4 = df.loc[va_idx, "y"].to_numpy()

    def eval_probe(x_tr: np.ndarray, x_va: np.ndarray) -> dict:
        if len(np.unique(y_tr_bin)) < 2 or len(np.unique(y_va_bin)) < 2:
            return dict(binary_auroc=float("nan"), balanced_acc4=float("nan"))
        clf_bin = ExtraTreesClassifier(n_estimators=200, random_state=431, n_jobs=-1)
        clf_bin.fit(x_tr, y_tr_bin)
        auroc = float(roc_auc_score(y_va_bin, clf_bin.predict_proba(x_va)[:, 1]))
        clf_4 = ExtraTreesClassifier(n_estimators=200, random_state=431, n_jobs=-1)
        clf_4.fit(x_tr, y_tr_4)
        bacc4 = float(balanced_accuracy_score(y_va_4, clf_4.predict(x_va)))
        return dict(binary_auroc=round(auroc, 4), balanced_acc4=round(bacc4, 4))

    meta_feats = np.column_stack([
        df["width"].to_numpy(),
        df["height"].to_numpy(),
        df["file_bytes"].to_numpy(),
        (df["mode"] == "L").astype(int).to_numpy(),
    ])

    probes = dict(
        raw_file_metadata=eval_probe(meta_feats[tr_idx], meta_feats[va_idx]),
        raw_letterbox_corners=eval_probe(_corner_features(raw_lb[tr_idx]), _corner_features(raw_lb[va_idx])),
        raw_letterbox_geometry=eval_probe(_geometry_features(raw_lb[tr_idx]), _geometry_features(raw_lb[va_idx])),
        mri07_canon_corners=eval_probe(_corner_features(canon[tr_idx]), _corner_features(canon[va_idx])),
        mri07_canon_geometry=eval_probe(_geometry_features(canon[tr_idx]), _geometry_features(canon[va_idx])),
    )

    splits_summary = {}
    for sp, g in df.groupby("split"):
        splits_summary[sp] = dict(
            n=int(len(g)),
            groups=int(g["group"].nunique()),
            mapped_cases=int(g.loc[g["case_code"] >= 0, "case_code"].nunique()),
            unknown_identity_images=int((g["case_code"] < 0).sum()),
            with_mask=int((g["mask_id"] >= 0).sum()),
            domain_512=int((g["domain_512"] == 1).sum()),
            domain_other_size=int((g["domain_512"] == 0).sum()),
            other_size_positives=int(((g["domain_512"] == 0) & (g["y"] != 3)).sum()),
            other_size_negatives=int(((g["domain_512"] == 0) & (g["y"] == 3)).sum()),
            mixed_label_groups=int(g.loc[g["mixed_label_group"], "group"].nunique()),
            qc_flags=int(g["qc"].sum()),
            classes={lbl: int((g["label"] == lbl).sum()) for lbl in LABELS},
        )

    return dict(
        total_images=int(len(df)),
        unknown_identity_images=int((df["case_code"] < 0).sum()),
        shortcut_probes_val=probes,
        splits=splits_summary,
        cache_digests={
            "images_canon.npy": sha256_file(cache_dir / "images_canon.npy"),
            "images_raw_lb.npy": sha256_file(cache_dir / "images_raw_lb.npy"),
            "masks.npy": sha256_file(cache_dir / "masks.npy"),
            "manifest.csv": sha256_file(cache_dir / "manifest.csv"),
        },
    )
