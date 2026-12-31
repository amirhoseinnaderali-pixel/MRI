"""MRI07 Isolated Single-GPU Training & Inference Worker (Invoked by Dual-T4 Scheduler)."""
from __future__ import annotations
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, f1_score

from mri07_data import (
    CONDITIONS, LABELS, MASK_SIDE, read_json, sha256_file, write_json,
)
from mri07_models import (
    MultiTaskSpatialMRIModel,
    apply_anti_shortcut_train_aug,
    apply_eval_condition,
    contralateral_lesion_inpaint,
    multitask_safety_loss,
    prepare_batch_tensor,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_domain_balanced_weights(df_train: pd.DataFrame) -> np.ndarray:
    """
    Inverse-propensity weights across (class y, domain_512) cells so rare non-512 positive tumors
    receive strong gradient signal rather than letting 512px dominate positive tumor features.
    Clipped to [0.5, 4.0] for low variance.
    """
    y = df_train["y"].to_numpy()
    dom = df_train["domain_512"].to_numpy()
    cell = y * 2 + dom
    counts = np.bincount(cell, minlength=8).astype(np.float64)
    active = counts[counts > 0]
    median_c = float(np.median(active)) if active.size else 1.0
    w_cell = np.where(counts > 0, median_c / np.maximum(counts, 1.0), 1.0)
    w = np.clip(w_cell[cell], 0.5, 4.0)
    return (w / w.mean()).astype(np.float32)


@torch.no_grad()
def predict_dataset(
    model: MultiTaskSpatialMRIModel,
    imgs_mm: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
    condition: str = "clean",
    collect_seg_and_emb: bool = False,
    counterfactual_masks: np.ndarray | None = None,
) -> dict:
    """Predict two views (normal + horizontal flip) logits, plus optional embeddings, 64x64 seg probs, and Grad/Attn peak."""
    model.eval()
    n = len(indices)
    logits_2v = np.zeros((n, 2, 4), dtype=np.float32)
    embs = np.zeros((n, 384), dtype=np.float32) if collect_seg_and_emb else None
    segs = np.zeros((n, MASK_SIDE, MASK_SIDE), dtype=np.float16) if collect_seg_and_emb else None
    attn_peaks_in_head = np.zeros(n, dtype=bool) if collect_seg_and_emb else None

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        batch_idx = indices[start:end]
        arr = np.empty((end - start, imgs_mm.shape[1], imgs_mm.shape[2]), dtype=np.uint8)
        for k, ridx in enumerate(batch_idx):
            im = imgs_mm[ridx]
            if counterfactual_masks is not None:
                im = contralateral_lesion_inpaint(im, counterfactual_masks[ridx])
            elif condition != "clean":
                im = apply_eval_condition(im, condition)
            arr[k] = im

        x0 = prepare_batch_tensor(arr, device)
        x1 = torch.flip(x0, dims=[3])
        with torch.autocast(device.type, enabled=(device.type == "cuda")):
            out0 = model(x0)
            out1 = model(x1)
        logits_2v[start:end, 0] = out0["logits"].float().cpu().numpy()
        logits_2v[start:end, 1] = out1["logits"].float().cpu().numpy()

        if collect_seg_and_emb:
            embs[start:end] = out0["embedding"].float().cpu().numpy()
            seg_p0 = torch.sigmoid(out0["seg_logits"]).float()
            seg_p1 = torch.flip(torch.sigmoid(out1["seg_logits"]).float(), dims=[2])
            seg_avg = 0.5 * (seg_p0 + seg_p1)
            segs[start:end] = seg_avg.cpu().numpy().astype(np.float16)

            # Spatial pointing-game check: does peak activation fall inside cranial foreground?
            up_attn = torch.nn.functional.interpolate(
                out0["attn_map"].unsqueeze(1).float(), size=(MASK_SIDE, MASK_SIDE), mode="bilinear", align_corners=False
            ).squeeze(1)
            comb_sal = 0.5 * seg_avg + 0.5 * torch.sigmoid(up_attn)
            sal_np = comb_sal.cpu().numpy()
            for k in range(end - start):
                fg64 = np.asarray(
                    Image_resize_fg(arr[k]), dtype=bool
                )
                flat_arg = int(np.argmax(sal_np[k]))
                pr, pc = divmod(flat_arg, MASK_SIDE)
                attn_peaks_in_head[start + k] = bool(fg64[pr, pc])

    return dict(logits=logits_2v, embeddings=embs, seg_probs=segs, peaks_in_head=attn_peaks_in_head)


def Image_resize_fg(img_u8: np.ndarray) -> np.ndarray:
    from PIL import Image
    return np.asarray(
        Image.fromarray((img_u8 > 0).astype(np.uint8) * 255).resize((MASK_SIDE, MASK_SIDE), Image.Resampling.NEAREST)
    ) > 127


def train_job(cache_dir: Path, weights_dir: Path, out_dir: Path, cfg: dict, job: str, device: torch.device) -> None:
    arch_key, seed_str = job.rsplit("_", 1)
    seed = int(seed_str)
    seed_everything(seed)

    job_dir = out_dir / job
    job_dir.mkdir(parents=True, exist_ok=True)
    done_file = job_dir / "done.json"
    best_ckpt = job_dir / "best.pt"
    if done_file.is_file() and best_ckpt.is_file():
        if sha256_file(best_ckpt) == read_json(done_file)["best_sha256"]:
            print(f"[Worker] Verified already complete: {job}", flush=True)
            return

    df = pd.read_csv(cache_dir / "manifest.csv")
    is_raw_control = arch_key == "raw_control"
    img_file = "images_raw_lb.npy" if is_raw_control else "images_canon.npy"
    imgs_mm = np.load(cache_dir / img_file, mmap_mode="r")
    masks_mm = np.load(cache_dir / "masks.npy", mmap_mode="r")

    # Exclude mixed-label duplicate groups ONLY from training so corrupted duplicate labels do not poison weights
    tr_df = df[(df["split"] == "train") & (~df["mixed_label_group"])].reset_index(drop=True)
    va_df = df[df["split"] == "val"].reset_index(drop=True)
    ca_df = df[df["split"] == "cal"].reset_index(drop=True)

    use_pretrained = cfg["mode"] != "smoke"
    model = MultiTaskSpatialMRIModel(arch_key, pretrained=use_pretrained, cache_dir=weights_dir).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    # Optional Phase 1: Label-Free Domain-Adaptive Masked Autoencoding (SSL) on ALL training slices
    ssl_epochs = cfg.get("ssl_epochs", 0) if arch_key == "damae_conv" else 0
    if ssl_epochs > 0:
        opt_ssl = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=0.02)
        tr_indices = tr_df["idx"].to_numpy()
        for ep in range(ssl_epochs):
            model.train()
            rng = np.random.default_rng(seed + 100 + ep)
            perm = rng.permutation(len(tr_indices))
            ssl_loss_acc = 0.0
            bs = cfg["batch"]
            for s in range(0, len(perm), bs):
                b_ids = tr_indices[perm[s : s + bs]]
                arr = np.stack([
                    apply_anti_shortcut_train_aug(imgs_mm[i], masks_mm[i], rng, harmonize=True)[0]
                    for i in b_ids
                ])
                x = prepare_batch_tensor(arr, device)
                opt_ssl.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=(device.type == "cuda")):
                    loss = model.forward_ssl_masked_recon(x, mask_ratio=0.55)
                scaler.scale(loss).backward()
                scaler.unscale_(opt_ssl)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                scaler.step(opt_ssl)
                scaler.update()
                ssl_loss_acc += float(loss.detach()) * len(b_ids)
            print(f"[{job}] SSL-MAE epoch {ep+1}/{ssl_epochs} | recon_l1={ssl_loss_acc/len(tr_indices):.4f}", flush=True)

    # Phase 2: Supervised Multi-Task Deconfounded Training
    # Discriminative learning rate: lower LR on pretrained backbone, 2.5x higher on spatial/classifier heads
    backbone_params = list(model.backbone.parameters())
    head_params = (
        list(model.seg_decoder.parameters())
        + list(model.spatial_attn.parameters())
        + list(model.embedding_proj.parameters())
        + list(model.classifier.parameters())
    )
    base_lr = 1.2e-4
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": base_lr},
        {"params": head_params, "lr": base_lr * 2.5},
    ], weight_decay=0.02)

    domain_weights = np.ones(len(tr_df), dtype=np.float32) if is_raw_control else compute_domain_balanced_weights(tr_df)
    epochs = cfg["epochs"]
    patience = cfg["patience"]
    best_score = -1e9
    stale = 0
    history = []

    tr_idx_arr = tr_df["idx"].to_numpy()
    tr_y_arr = tr_df["y"].to_numpy()
    tr_has_mask = ((tr_df["mask_id"].to_numpy() >= 0) | (tr_y_arr == 3))

    for epoch in range(epochs):
        if stale >= patience:
            break
        rng = np.random.default_rng(seed + epoch * 31)
        warmup = min(1.0, (epoch + 1) / 2.0)
        cosine = 0.55 + 0.45 * math.cos(math.pi * epoch / max(epochs, 1))
        for pg_i, pg in enumerate(optimizer.param_groups):
            mult = 1.0 if pg_i == 0 else 2.5
            pg["lr"] = base_lr * mult * warmup * cosine

        model.train()
        perm = rng.permutation(len(tr_df))
        bs = cfg["batch"]
        loss_sum = 0.0

        for s in range(0, len(perm), bs):
            sel = perm[s : s + bs]
            b_idx = tr_idx_arr[sel]
            b_y = torch.from_numpy(tr_y_arr[sel]).to(device=device, dtype=torch.long)
            b_w = torch.from_numpy(domain_weights[sel]).to(device=device, dtype=torch.float32)
            b_has_m = torch.from_numpy(tr_has_mask[sel]).to(device=device, dtype=torch.bool)

            imgs_b = np.empty((len(sel), imgs_mm.shape[1], imgs_mm.shape[2]), dtype=np.uint8)
            masks_b = np.empty((len(sel), MASK_SIDE, MASK_SIDE), dtype=np.uint8)
            for k, ridx in enumerate(b_idx):
                im_aug, mk_aug = apply_anti_shortcut_train_aug(
                    imgs_mm[ridx], masks_mm[ridx], rng, harmonize=(not is_raw_control)
                )
                imgs_b[k] = im_aug
                masks_b[k] = mk_aug

            x = prepare_batch_tensor(imgs_b, device)
            m_t = torch.from_numpy(masks_b).to(device=device, dtype=torch.float32)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=(device.type == "cuda")):
                out = model(x)
                loss = multitask_safety_loss(
                    out, b_y, m_t, b_has_m, b_w,
                    fn_penalty_weight=0.0 if is_raw_control else 0.75,
                    seg_loss_weight=0.0 if is_raw_control else 0.35,
                )
            if not torch.isfinite(loss):
                raise ArithmeticError(f"Non-finite training loss in {job} at epoch {epoch+1}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach()) * len(sel)

        # Threshold-free safety-aligned validation checkpoint selection:
        # Combines binary tumor AUROC + hard non-512 subgroup AUROC + 4-class Macro-F1
        val_pred = predict_dataset(model, imgs_mm, va_df["idx"].to_numpy(), bs * 2, device)
        v_logits = val_pred["logits"][:, 0]
        v_probs = np.exp(v_logits - v_logits.max(1, keepdims=True))
        v_probs /= v_probs.sum(1, keepdims=True)
        vy = va_df["y"].to_numpy()
        v_tscore = 1.0 - v_probs[:, 3]
        auroc_all = float(roc_auc_score((vy != 3).astype(int), v_tscore))

        hard_mask = va_df["domain_512"].to_numpy() == 0
        if hard_mask.sum() >= 6 and len(np.unique((vy[hard_mask] != 3).astype(int))) == 2:
            auroc_hard = float(roc_auc_score((vy[hard_mask] != 3).astype(int), v_tscore[hard_mask]))
        else:
            auroc_hard = auroc_all

        mf1 = float(f1_score(vy, v_probs.argmax(1), labels=[0, 1, 2, 3], average="macro", zero_division=0))
        composite_score = 0.40 * auroc_all + 0.35 * auroc_hard + 0.25 * mf1

        rec = dict(
            epoch=epoch + 1,
            loss=round(loss_sum / len(tr_df), 5),
            val_auroc=round(auroc_all, 5),
            val_hard_other_size_auroc=round(auroc_hard, 5),
            val_macro_f1=round(mf1, 5),
            composite_score=round(composite_score, 5),
        )
        history.append(rec)
        print(f"[{job}] {json.dumps(rec)}", flush=True)

        if composite_score > best_score:
            best_score = composite_score
            stale = 0
            tmp_pt = best_ckpt.with_suffix(".tmp")
            torch.save(dict(
                arch_key=arch_key,
                seed=seed,
                epoch=epoch + 1,
                fingerprint=cfg["fingerprint"],
                model=model.state_dict(),
                score=best_score,
            ), tmp_pt)
            tmp_pt.replace(best_ckpt)
        else:
            stale += 1
        write_json(job_dir / "history.json", history)

    # Reload best validation checkpoint and export development embeddings & logits (val, cal, and subsampled train for OOD)
    ck = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    bs_eval = cfg["batch"] * 2
    dev_hashes = {}

    for part_name, part_df in [("val", va_df), ("cal", ca_df)]:
        res = predict_dataset(
            model, imgs_mm, part_df["idx"].to_numpy(), bs_eval, device, collect_seg_and_emb=True
        )
        dest = job_dir / f"{part_name}.npz"
        np.savez_compressed(dest, idx=part_df["idx"].to_numpy(), logits=res["logits"], embeddings=res["embeddings"])
        dev_hashes[part_name] = sha256_file(dest)

    # Export clean training penultimate embeddings (max 1500 stratified slices) for Mahalanobis OOD fit
    rng_ood = np.random.default_rng(seed)
    ood_sub = tr_df.iloc[rng_ood.permutation(len(tr_df))[: min(1500, len(tr_df))]].sort_values("idx")
    tr_res = predict_dataset(
        model, imgs_mm, ood_sub["idx"].to_numpy(), bs_eval, device, collect_seg_and_emb=True
    )
    ood_dest = job_dir / "train_emb.npz"
    np.savez_compressed(ood_dest, idx=ood_sub["idx"].to_numpy(), y=ood_sub["y"].to_numpy(), embeddings=tr_res["embeddings"])
    dev_hashes["train_emb"] = sha256_file(ood_dest)

    write_json(done_file, dict(
        job=job,
        arch_key=arch_key,
        seed=seed,
        best_epoch=ck["epoch"],
        best_score=best_score,
        best_sha256=sha256_file(best_ckpt),
        dev_hashes=dev_hashes,
        fingerprint=cfg["fingerprint"],
    ))


def infer_job(cache_dir: Path, weights_dir: Path, out_dir: Path, cfg: dict, job: str,
              device: torch.device, external: bool = False) -> None:
    locked = read_json(out_dir / "locked.json")
    lock_sha = sha256_file(out_dir / "locked.json")
    if locked["fingerprint"] != cfg["fingerprint"]:
        raise ValueError("Protocol fingerprint mismatch!")

    arch_key, _ = job.rsplit("_", 1)
    best_ckpt = out_dir / job / "best.pt"
    if sha256_file(best_ckpt) != locked["checkpoints"][job]:
        raise ValueError(f"Checkpoint SHA-256 mismatch for {job}")

    df = pd.read_csv(cache_dir / "manifest.csv")
    eval_df = df.reset_index(drop=True) if external else df[df["split"] == "test"].reset_index(drop=True)
    pred_dir = (cache_dir if external else out_dir) / "pred"
    pred_dir.mkdir(parents=True, exist_ok=True)
    target = pred_dir / f"{job}.npz"
    if target.is_file():
        with np.load(target, allow_pickle=False) as z:
            if str(z["lock_sha"]) == lock_sha and np.array_equal(z["idx"], eval_df["idx"].to_numpy()):
                return

    is_raw_control = arch_key == "raw_control"
    img_file = "images_raw_lb.npy" if is_raw_control else "images_canon.npy"
    imgs_mm = np.load(cache_dir / img_file, mmap_mode="r")
    masks_mm = np.load(cache_dir / "masks.npy", mmap_mode="r") if (cache_dir / "masks.npy").is_file() else None

    model = MultiTaskSpatialMRIModel(arch_key, pretrained=False, cache_dir=weights_dir).to(device)
    ck = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])

    bs_eval = cfg["batch"] * 2
    indices = eval_df["idx"].to_numpy()
    payload = dict(idx=indices, lock_sha=lock_sha)

    conds = ["clean"] if external else CONDITIONS
    for cond in conds:
        res = predict_dataset(
            model, imgs_mm, indices, bs_eval, device,
            condition=cond, collect_seg_and_emb=(cond == "clean"),
        )
        payload[f"logits_{cond}"] = res["logits"]
        if cond == "clean":
            payload["embeddings_clean"] = res["embeddings"]
            payload["seg_clean"] = res["seg_probs"]
            payload["peaks_in_head"] = res["peaks_in_head"]

    # Falsification Experiment E2: Counterfactual lesion-inpainting on masked test positives
    if not external and masks_mm is not None and not is_raw_control:
        has_m = eval_df["mask_id"].to_numpy() >= 0
        if has_m.any():
            cf_indices = indices[has_m]
            cf_res = predict_dataset(
                model, imgs_mm, cf_indices, bs_eval, device,
                condition="clean", counterfactual_masks=masks_mm,
            )
            payload["cf_idx"] = cf_indices
            payload["cf_logits"] = cf_res["logits"]

    tmp = target.with_suffix(".writing.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(target)
    print(f"[Worker] Inference saved: {job} -> {target.name}", flush=True)


if __name__ == "__main__":
    stage_arg, out_arg, cache_arg, weights_arg, job_arg, gpu_flag = sys.argv[1:7]
    dev = torch.device("cuda:0" if (gpu_flag == "yes" and torch.cuda.is_available()) else "cpu")
    torch.set_num_threads(2 if dev.type == "cuda" else 3)
    cfg_obj = read_json(Path(out_arg) / "config.json")
    if stage_arg == "train":
        train_job(Path(cache_arg), Path(weights_arg), Path(out_arg), cfg_obj, job_arg, dev)
    else:
        infer_job(Path(cache_arg), Path(weights_arg), Path(out_arg), cfg_obj, job_arg, dev, external=(stage_arg == "external"))
