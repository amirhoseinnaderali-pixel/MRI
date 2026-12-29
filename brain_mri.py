"""Four-class 2D brain MRI research pipeline. No clinical or universal accuracy claim."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from scipy.fft import dctn
from scipy.stats import beta
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold

LABELS = ["glioma", "meningioma", "pituitary", "notumor"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CONDITIONS = ["clean", "contrast_low", "contrast_high", "blur", "jpeg", "low_resolution", "noise", "rotation"]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def phash(im):
    a = np.asarray(im.convert("L").resize((32, 32)), dtype=np.float64)
    coefficients = dctn(a, norm="ortho")[:8, :8].reshape(-1)[1:]
    return sum(int(v) << i for i, v in enumerate(coefficients > np.median(coefficients)))


def foreground(im):
    gray = im.convert("L")
    box = gray.point(lambda v: 255 if v > 12 else 0).getbbox()
    return gray.crop(box) if box else gray


def prepare(root, out, patient_map=None, seed=431):
    """Keep the source Testing split; remove development copies of test groups."""
    root, out = Path(root).resolve(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    patient_ids = {}
    if patient_map:
        mapping = pd.read_csv(patient_map, dtype=str).fillna("")
        if mapping.image_path.duplicated().any():
            raise ValueError("Duplicate image_path in patient map")
        patient_ids = mapping.set_index("image_path").patient_id.to_dict()
    records, excluded = [], []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in EXTENSIONS:
            continue
        relative = path.relative_to(root).as_posix()
        if path.parent.name.lower() not in LABELS:
            continue
        if "aug" in path.stem.lower() and "testing" not in [part.lower() for part in path.parts]:
            excluded.append(dict(image_path=relative, reason="named_augmentation"))
            continue
        parts = [p.lower() for p in path.relative_to(root).parts]
        original_split = "test" if "testing" in parts else "development" if "training" in parts else None
        if original_split is None:
            raise ValueError(f"Expected Training/Testing directories: {relative}")
        try:
            with Image.open(path) as source:
                im = ImageOps.exif_transpose(source).convert("RGB")
                if min(im.size) < 32:
                    raise ValueError("Image smaller than 32 pixels")
                pixels = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
                core = foreground(im)
                hashes = (phash(im), phash(ImageOps.mirror(im)),
                          phash(core), phash(ImageOps.mirror(core)))
                width, height = im.size
        except Exception as error:
            excluded.append(dict(image_path=relative, reason="unreadable:" + type(error).__name__))
            continue
        if patient_map and not patient_ids.get(relative):
            raise ValueError(f"Missing patient ID: {relative}")
        records.append(dict(image_path=relative, label=path.parent.name.lower(), original_split=original_split,
                            pixel_sha256=pixels, file_sha256=sha256(path), width=width, height=height,
                            patient_id=patient_ids.get(relative, ""), phash=hashes[0], mirror_phash=hashes[1], core_hash=hashes[2], mirror_core_hash=hashes[3]))
    if not records:
        raise ValueError("No supported labeled images found")
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a

    exact, patients, buckets, pairs = {}, {}, {}, []
    # Five disjoint pHash bands: <=4 changed bits must leave at least one band identical.
    def fingerprints(row):
        return {row[k] for k in ("phash", "mirror_phash", "core_hash", "mirror_core_hash")}

    for i, row in enumerate(records):
        key = row["pixel_sha256"]
        if key in exact:
            union(i, exact[key])
        exact.setdefault(key, i)
        if row["patient_id"]:
            p = row["patient_id"]
            if p in patients:
                union(i, patients[p])
            patients.setdefault(p, i)
        candidates = set()
        for value in fingerprints(row):
            for band in range(5):
                candidates.update(buckets.get((band, (value >> (band * 13)) & 8191), []))
        current = fingerprints(row)
        for j in sorted(candidates):
            other = records[j]
            distance = min((a ^ b).bit_count() for a in current
                           for b in fingerprints(other))
            if distance <= 4:
                union(i, j)
                pairs.append(dict(image_a=other["image_path"], image_b=row["image_path"], distance=distance,
                                  cross_source_split=other["original_split"] != row["original_split"]))
        for value in fingerprints(row):
            for band in range(5):
                buckets.setdefault((band, (value >> (band * 13)) & 8191), []).append(i)
    df = pd.DataFrame(records)
    df["group"] = [str(find(i)) for i in range(len(df))]
    conflicts = set(df.groupby("group").label.nunique().loc[lambda n: n > 1].index)
    test_groups = set(df.loc[df.original_split == "test", "group"])
    kept = []
    seen_pixels = set()
    # Prefer the source Testing copy for exact duplicates.
    for _, row in df.sort_values("original_split", ascending=False).iterrows():
        reason = None
        if row.original_split != "test" and row.group in conflicts:
            reason = "group_with_conflicting_labels"
        elif row.original_split != "test" and row.group in test_groups:
            reason = "development_overlap_with_source_test"
        elif row.original_split != "test" and row.pixel_sha256 in seen_pixels:
            reason = "exact_duplicate"
        if reason:
            excluded.append(dict(image_path=row.image_path, reason=reason))
        else:
            kept.append(row.to_dict())
            seen_pixels.add(row.pixel_sha256)
    clean = pd.DataFrame(kept).sort_values("image_path").reset_index(drop=True)
    clean["split"] = np.where(clean.original_split == "test", "test", "train")
    development = clean.loc[clean.split == "train"]
    if set(development.label) != set(LABELS) or set(clean.loc[clean.split == "test", "label"]) != set(LABELS):
        raise ValueError("All four classes must be represented in development and test")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    _, valid = next(splitter.split(development, development.label, development.group))
    clean.loc[development.index[valid], "split"] = "val"
    if clean.groupby("group").split.nunique().max() != 1:
        raise AssertionError("Group leakage")
    for split in ("train", "val", "test"):
        if set(clean.loc[clean.split == split, "label"]) != set(LABELS):
            raise ValueError(f"Missing class in {split}")
    clean.to_csv(out / "manifest.csv", index=False)
    pd.DataFrame(pairs, columns=["image_a", "image_b", "distance", "cross_source_split"]).to_csv(out / "duplicate_pairs.csv", index=False)
    pd.DataFrame(excluded, columns=["image_path", "reason"]).to_csv(out / "excluded.csv", index=False)
    info = dict(labels=LABELS, split_seed=seed, patient_independence="patient IDs supplied" if patient_map else "NOT ESTABLISHED; image/duplicate-group split",
                counts=pd.crosstab(clean.split, clean.label).to_dict(), excluded=len(excluded), near_duplicate_pairs=len(pairs),
                notes="Public source test has been explored in previous project; not a new untouched external test. Near-duplicate screening is heuristic.")
    write_json(out / "data_audit.json", info)
    print(json.dumps(info, indent=2), flush=True)
    return clean


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def padded_rgb(im):
    im = ImageOps.exif_transpose(im).convert("L")
    return ImageOps.pad(im.convert("RGB"), (max(im.size), max(im.size)), color=0)


def cropped_rgb(im):
    return padded_rgb(foreground(im))


def transform(size, mean, std, train=False, robust=False):
    from torchvision import transforms as T
    ops = [T.Lambda(cropped_rgb if robust else padded_rgb), T.Resize((size, size), antialias=True)]
    if train:
        ops += [T.RandomHorizontalFlip(), T.RandomAffine(10, translate=(.04, .04), scale=(.92, 1.08)),
                T.ColorJitter(brightness=.15, contrast=.2), T.RandomApply([T.GaussianBlur(3, (.1, .8))], p=.15)]
    return T.Compose(ops + [T.ToTensor(), T.Normalize(mean, std)])


def corrupt(im, condition, key):
    if condition == "contrast_low":
        return ImageEnhance.Contrast(im).enhance(.65)
    if condition == "contrast_high":
        return ImageEnhance.Contrast(im).enhance(1.4)
    if condition == "blur":
        return im.filter(ImageFilter.GaussianBlur(1.0))
    if condition == "jpeg":
        stream = io.BytesIO()
        im.save(stream, format="JPEG", quality=40)
        stream.seek(0)
        with Image.open(stream) as compressed:
            return compressed.convert("RGB")
    if condition == "low_resolution":
        return im.resize((96, 96), Image.Resampling.BILINEAR).resize(im.size, Image.Resampling.BILINEAR)
    if condition == "noise":
        rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
        a = np.asarray(im, dtype=np.float32)
        return Image.fromarray(np.clip(a + rng.normal(0, 7, a.shape), 0, 255).astype(np.uint8))
    if condition == "rotation":
        return im.rotate(7, resample=Image.Resampling.BILINEAR)
    if condition != "clean":
        raise ValueError(condition)
    return im


def degrade(im):
    if random.random() < .4:
        size = random.randint(80, 176)
        im = im.resize((size, size), Image.Resampling.BILINEAR).resize(im.size, Image.Resampling.BILINEAR)
    if random.random() < .2:
        im = corrupt(im, "jpeg", "")
    return im


class MRIDataset:
    def __init__(self, rows, root, tf, condition="clean"):
        self.rows, self.root, self.tf, self.condition = rows.reset_index(drop=True), Path(root), tf, condition

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        with Image.open(self.root / row.image_path) as source:
            im = ImageOps.exif_transpose(source).convert("RGB")
        if self.condition == "augmented":
            im = degrade(im)
        else:
            im = corrupt(im, self.condition, row.image_path)
        return self.tf(im), LABELS.index(row.label)


def loader(rows, root, cfg, train=False, batch=32, workers=2, condition="clean"):
    import torch
    # CPU fallback avoids platform-specific multiprocessing startup/teardown hangs.
    if not torch.cuda.is_available():
        workers = 0
    robust = cfg.get("robust", False)
    tf = transform(cfg["size"], cfg["mean"], cfg["std"], train, robust)
    ds = MRIDataset(rows, root, tf, "augmented" if train and robust else condition)
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=train, num_workers=workers,
                                       pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)


def atomic_checkpoint(path, payload):
    import torch
    temporary = Path(str(path) + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(args):
    import timm
    import torch
    seed_all(args.seed)
    torch.set_num_threads(2)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError("GPU required for real training")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.manifest)
    data = {s: df.loc[df.split == s].copy() for s in ("train", "val")}
    if args.smoke:
        data = {s: rows.groupby("label", group_keys=False).head(8) for s, rows in data.items()}
    resume = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    model = timm.create_model(args.model, pretrained=not (args.no_pretrained or resume), num_classes=4, drop_path_rate=.1)
    cfg = timm.data.resolve_model_data_config(model)
    cfg = dict(robust=args.robust, size=args.size, mean=list(cfg["mean"]), std=list(cfg["std"]))
    model.to(device)
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW([dict(params=decay), dict(params=no_decay, weight_decay=0.)],
                                  lr=args.lr, weight_decay=.03)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best, start, stale = -1., 0, 0
    if resume:
        if resume["manifest_sha256"] != sha256(args.manifest) or resume["model_name"] != args.model or resume["config"] != cfg or resume["labels"] != LABELS:
            raise ValueError("Resume model/data/config mismatch")
        if resume["epochs"] != args.epochs or resume["seed"] != args.seed:
            raise ValueError("Resume requires original epochs and seed")
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scaler.load_state_dict(resume["scaler"])
        start, best, stale = resume["epoch"] + 1, resume["best"], resume["stale"]
    train_loader = loader(data["train"], args.root, cfg, True, args.batch, args.workers)
    val_loader = loader(data["val"], args.root, cfg, False, args.batch, args.workers)
    low_loader = loader(data["val"], args.root, cfg, batch=args.batch, condition="low_resolution") if args.robust else None
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=.02)
    for epoch in range(start, args.epochs):
        seed_all(args.seed + epoch)
        # Epoch-level seed also resets worker RNGs (workers are recreated for repeatability).
        train_loader = loader(data["train"], args.root, cfg, True, args.batch, args.workers)
        lr = args.lr * min(1., (epoch + 1) / 3) * .5 * (1 + math.cos(math.pi * epoch / args.epochs))
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        total_loss, correct, count = 0., 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach()) * len(y)
            correct += int((logits.argmax(1) == y).sum())
            count += len(y)
        probabilities = predict_model(model, val_loader, device)
        truth = data["val"].label.map(LABELS.index).to_numpy()
        f1 = float(f1_score(truth, probabilities.argmax(1), average="macro"))
        low_f1 = f1
        if low_loader is not None:
            low = predict_model(model, low_loader, device)
            low_f1 = float(f1_score(truth, low.argmax(1), average="macro"))
        score = min(f1, low_f1)
        improved = score > best
        best, stale = (score, 0) if improved else (best, stale + 1)
        log = dict(epoch=epoch + 1, train_loss=total_loss / count, train_accuracy=correct / count,
                   val_accuracy=float(accuracy_score(truth, probabilities.argmax(1))), val_macro_f1=f1, val_low_macro_f1=low_f1, lr=lr)
        with (out / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(log) + "\n")
        print(json.dumps(log), flush=True)
        checkpoint = dict(model=model.state_dict(), model_name=args.model, config=cfg, labels=LABELS,
                          optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), epoch=epoch, best=best,
                          stale=stale, manifest_sha256=sha256(args.manifest), epochs=args.epochs, seed=args.seed,
                          smoke=args.smoke, torch_version=str(torch.__version__), timm_version=str(timm.__version__))
        atomic_checkpoint(out / "last.pt", checkpoint)
        if improved:
            atomic_checkpoint(out / "best.pt", checkpoint)
        if epoch >= 9 and stale >= 7:
            break
    write_json(out / "complete.json", dict(best_min_val_macro_f1=best, smoke=args.smoke))


def predict_model(model, batches, device, flip=False):
    import torch
    model.eval()
    result = []
    with torch.inference_mode():
        for x, _ in batches:
            x = x.to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                p = model(x).float().softmax(1)
                if flip:
                    p = (p + model(x.flip(-1)).float().softmax(1)) / 2
            result.append(p.cpu().numpy())
    return np.concatenate(result)


def load_model(checkpoint_path, device):
    import timm
    import torch
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if ck["labels"] != LABELS or ck["smoke"]:
        raise ValueError("Wrong labels or smoke-only checkpoint")
    model = timm.create_model(ck["model_name"], pretrained=False, num_classes=4)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


def select(args):
    import torch
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.manifest)
    rows = df.loc[df.split == "val"]
    truth = rows.label.map(LABELS.index).to_numpy()
    predictions, specifications = {}, {}
    conditions = CONDITIONS if args.robust else ["clean"]
    for i, file in enumerate(args.checkpoints):
        model, ck = load_model(file, device)
        if ck["manifest_sha256"] != sha256(args.manifest):
            raise ValueError("Checkpoint manifest mismatch")
        for flip in (False, True):
            key = f"model{i}_" + ("flip" if flip else "original")
            predictions[key] = np.stack([
                predict_model(model, loader(rows, args.root, ck["config"], condition=condition), device, flip)
                for condition in conditions])
            specifications[key] = [dict(checkpoint=str(Path(file).resolve()), sha256=sha256(file), flip=flip, weight=1.)]
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if len(args.checkpoints) > 1:
        for flip in (False, True):
            suffix = "flip" if flip else "original"
            keys = [f"model{i}_{suffix}" for i in range(len(args.checkpoints))]
            predictions["ensemble_" + suffix] = np.mean([predictions[k] for k in keys], axis=0)
            specifications["ensemble_" + suffix] = [dict(specifications[k][0], weight=1 / len(keys)) for k in keys]
    scores = {}
    for key, all_probs in predictions.items():
        by_condition = {}
        for condition, probs in zip(conditions, all_probs):
            predicted = probs.argmax(1)
            by_condition[condition] = dict(
                accuracy=float(accuracy_score(truth, predicted)),
                macro_f1=float(f1_score(truth, predicted, average="macro")),
                missed_tumors=int(((truth != 3) & (predicted == 3)).sum()),
                loss=float(log_loss(truth, probs, labels=range(4))))
        scores[key] = dict(conditions=by_condition,
                           worst_accuracy=min(m["accuracy"] for m in by_condition.values()),
                           worst_missed=max(m["missed_tumors"] for m in by_condition.values()),
                           macro_f1=min(m["macro_f1"] for m in by_condition.values()),
                           loss=float(np.mean([m["loss"] for m in by_condition.values()])))
    winner = max(scores, key=lambda k: (scores[k]["worst_accuracy"], -scores[k]["worst_missed"],
                                        scores[k]["macro_f1"], -scores[k]["loss"]))
    write_json(args.out, dict(selected=winner, members=specifications[winner], validation=scores,
                             labels=LABELS, manifest_sha256=sha256(args.manifest),
                             conditions=CONDITIONS, purpose="Research only; frozen before this run's test scoring"))
    print(json.dumps(dict(selected=winner, validation=scores), indent=2), flush=True)


def interval(successes, n):
    return [float(beta.ppf(.025, successes, n - successes + 1)) if successes else 0.,
            float(beta.ppf(.975, successes + 1, n - successes)) if successes < n else 1.]


def metrics(truth, p):
    guessed = p.argmax(1)
    cm = confusion_matrix(truth, guessed, labels=range(4))
    n, correct = len(truth), int(np.trace(cm))
    ci = interval(correct, n)
    classes = {}
    for i, label in enumerate(LABELS):
        tp, positives = int(cm[i, i]), int(cm[i].sum())
        negatives = n - positives
        tn = n - positives - int(cm[:, i].sum()) + tp
        classes[label] = dict(n=positives, sensitivity=tp / positives, sensitivity_ci95=interval(tp, positives),
                              specificity=tn / negatives, specificity_ci95=interval(tn, negatives))
    return dict(n=n, errors=n - correct, accuracy=correct / n, error_rate=1 - correct / n,
                accuracy_ci95=ci, error_ci95=[1-ci[1], 1-ci[0]], macro_f1=float(f1_score(truth, guessed, average="macro")),
                confusion_matrix=cm.tolist(), per_class=classes, observed_error_below_1pct=(n-correct)/n < .01,
                upper_ci_error_below_1pct=1-ci[0] < .01, coverage=1.)


def test(args):
    import torch
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("Test output already exists; preserve the first evaluation, do not overwrite")
    out.mkdir(parents=True)
    plan = json.loads(Path(args.selection).read_text())
    if plan["manifest_sha256"] != sha256(args.manifest):
        raise ValueError("Selection manifest mismatch")
    write_json(out / "frozen_selection.json", plan)
    rows = pd.read_csv(args.manifest).query("split == 'test'").reset_index(drop=True)
    truth = rows.label.map(LABELS.index).to_numpy()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sums = {c: np.zeros((len(rows), 4)) for c in plan["conditions"]}
    for spec in plan["members"]:
        if sha256(spec["checkpoint"]) != spec["sha256"]:
            raise ValueError("Checkpoint changed after selection")
        model, ck = load_model(spec["checkpoint"], device)
        for condition in plan["conditions"]:
            batches = loader(rows, args.root, ck["config"], condition=condition)
            sums[condition] += spec["weight"] * predict_model(model, batches, device, spec["flip"])
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    report = {}
    for condition, probabilities in sums.items():
        report[condition] = metrics(truth, probabilities)
        report[condition]["missed_tumors"] = int(((truth != 3) & (probabilities.argmax(1) == 3)).sum())
        report[condition]["target_98"] = report[condition]["accuracy"] >= .98
        result = rows[["image_path", "label", "group"]].copy()
        result["prediction"] = [LABELS[i] for i in probabilities.argmax(1)]
        for i, name in enumerate(LABELS):
            result["p_" + name] = probabilities[:, i]
        result.to_csv(out / (condition + "_predictions.csv"), index=False)
    write_json(out / "metrics.json", dict(conditions=report,
               all_conditions_observed_error_below_1pct=all(m["observed_error_below_1pct"] for m in report.values()),
               notes="Synthetic stress tests of the same selected images, not independent hospital data. Binomial CIs assume independent images; patient independence is unverified without supplied IDs. No clinical diagnosis claim."))
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--root", required=True)
    prep.add_argument("--out", default="prepared")
    prep.add_argument("--patient-map")
    fitting = sub.add_parser("train")
    fitting.add_argument("--root", required=True)
    fitting.add_argument("--manifest", default="prepared/manifest.csv")
    fitting.add_argument("--out", required=True)
    fitting.add_argument("--model", default="convnext_tiny.fb_in22k_ft_in1k")
    fitting.add_argument("--seed", type=int, default=431)
    fitting.add_argument("--size", type=int, default=288)
    fitting.add_argument("--epochs", type=int, default=25)
    fitting.add_argument("--batch", type=int, default=24)
    fitting.add_argument("--workers", type=int, default=2)
    fitting.add_argument("--lr", type=float, default=1e-4)
    fitting.add_argument("--resume")
    fitting.add_argument("--robust", action="store_true")
    fitting.add_argument("--smoke", action="store_true")
    fitting.add_argument("--no-pretrained", action="store_true")
    fitting.add_argument("--allow-cpu", action="store_true")
    selection = sub.add_parser("select")
    selection.add_argument("--robust", action="store_true")
    selection.add_argument("--root", required=True)
    selection.add_argument("--manifest", default="prepared/manifest.csv")
    selection.add_argument("--checkpoints", nargs="+", required=True)
    selection.add_argument("--out", default="selection.json")
    scoring = sub.add_parser("test")
    scoring.add_argument("--root", required=True)
    scoring.add_argument("--manifest", default="prepared/manifest.csv")
    scoring.add_argument("--selection", default="selection.json")
    scoring.add_argument("--out", default="test_results")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.root, args.out, args.patient_map)
    else:
        {"train": train, "select": select, "test": test}[args.command](args)


if __name__ == "__main__":
    main()
