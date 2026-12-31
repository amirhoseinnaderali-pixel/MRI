"""MRI07 Dual-T4 Orchestrator, Lock Protocol, Falsification Reports & Multi-Center External Assessment."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import log_softmax

from mri07_data import (
    CANON_SIDE, CONDITIONS, LABELS, MASK_SIDE,
    build_synthetic_smoke_cache, canonicalize_slice, prepare_real_dataset,
    read_json, sha256_bytes, sha256_file, write_json,
)
from mri07_calibration import (
    MahalanobisEnergyOOD,
    calibrated_log_linear_pool,
    clustered_bootstrap_ci,
    compute_comprehensive_metrics,
    contiguous_patient_level_aggregation,
    fit_mondrian_conformal,
    fit_temperature,
    predict_conformal_sets,
    select_operating_thresholds,
)

HERE = Path(__file__).resolve().parent


def build_config(mode: str, batch: int, workers: int) -> dict:
    if mode == "full":
        families = ["conv_tiny", "eff_s", "swin_t", "damae_conv"]
        seeds = [431, 1729, 2027]
        jobs = [f"{fam}_{s}" for s in seeds for fam in families] + ["raw_control_431"]
        epochs, ssl_epochs, patience, n_boot = 14, 6, 4, 2500
    elif mode == "quick":
        families = ["conv_tiny", "eff_s", "swin_t"]
        seeds = [431]
        jobs = [f"{fam}_431" for fam in families] + ["raw_control_431"]
        epochs, ssl_epochs, patience, n_boot = 8, 2, 3, 1000
    else:  # smoke
        families = ["conv_tiny", "eff_s", "damae_conv"]
        seeds = [431]
        jobs = [f"{fam}_431" for fam in families] + ["raw_control_431"]
        epochs, ssl_epochs, patience, n_boot = 2, 1, 2, 200

    spec = dict(
        protocol="MRI07_DECONFOUNDED_CONFORMAL_V1",
        mode=mode,
        families=families,
        seeds=seeds,
        jobs=jobs,
        epochs=epochs,
        ssl_epochs=ssl_epochs,
        patience=patience,
        batch=batch,
        workers=workers,
        bootstrap=n_boot,
        target_sensitivity=0.990,
        conformal_alpha=0.02,
    )
    fp = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    spec["fingerprint"] = fp
    return spec


def run_parallel_pool(stage: str, jobs: List[str], devices: str, out_dir: Path, cache_dir: Path, weights_dir: Path) -> None:
    """Schedule isolated worker subprocesses across 2 GPUs (CUDA_VISIBLE_DEVICES=0 and 1) concurrently."""
    if devices == "cpu":
        slots = [("cpu", None)]
    else:
        gpu_ids = [d.strip() for d in devices.split(",") if d.strip()]
        slots = [("yes", gid) for gid in gpu_ids]

    queue = list(jobs)
    running: List[tuple] = []

    while queue or running:
        # Fill free GPU slots
        busy_slots = {slot_idx for slot_idx, _, _ in running}
        for slot_idx, (use_gpu, gid) in enumerate(slots):
            if slot_idx not in busy_slots and queue:
                job = queue.pop(0)
                env = os.environ.copy()
                if gid is not None:
                    env["CUDA_VISIBLE_DEVICES"] = gid
                cmd = [
                    sys.executable, "-u", str(HERE / "mri07_worker.py"),
                    stage, str(out_dir), str(cache_dir), str(weights_dir), job, use_gpu,
                ]
                log_file = open(out_dir / f"worker_{stage}_{job}.log", "a")
                proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
                running.append((slot_idx, job, (proc, log_file)))
                print(f"[Scheduler] Launched {stage}:{job} on slot={gid or 'cpu'}", flush=True)

        time.sleep(0.5)
        still_running = []
        for slot_idx, job, (proc, log_file) in running:
            ret = proc.poll()
            if ret is None:
                still_running.append((slot_idx, job, (proc, log_file)))
            else:
                log_file.close()
                if ret != 0:
                    tail = (out_dir / f"worker_{stage}_{job}.log").read_text()[-2500:]
                    raise RuntimeError(f"Worker failed ({stage}:{job}, exit={ret}):\n{tail}")
                print(f"[Scheduler] Completed {stage}:{job}", flush=True)
        running = still_running


def reduce_views_logits(logits_2v: np.ndarray, tta: bool) -> np.ndarray:
    return 0.5 * (logits_2v[:, 0] + logits_2v[:, 1]) if tta else logits_2v[:, 0]


def lock_protocol_before_test(out_dir: Path, cache_dir: Path, cfg: dict) -> dict:
    """
    Fit TTA choice on `val`, fit per-model temperatures, Neyman-Pearson / Cost / Legacy thresholds,
    Mondrian Conformal prediction quantiles, and Ledoit-Wolf Mahalanobis+Energy OOD detector strictly on `cal`.
    Cryptographically hash and lock before any `test` inference is permitted.
    """
    df = pd.read_csv(cache_dir / "manifest.csv")
    va_df = df[df["split"] == "val"].reset_index(drop=True)
    ca_df = df[df["split"] == "cal"].reset_index(drop=True)
    yv = va_df["y"].to_numpy()
    yc = ca_df["y"].to_numpy()

    checkpoints = {}
    val_logits, cal_logits = {}, {}
    cal_embs, train_embs = {}, {}

    for job in cfg["jobs"]:
        done = read_json(out_dir / job / "done.json")
        best_pt = out_dir / job / "best.pt"
        if done["fingerprint"] != cfg["fingerprint"] or sha256_file(best_pt) != done["best_sha256"]:
            raise ValueError(f"Integrity failure on {job}")
        checkpoints[job] = done["best_sha256"]

        for part, expected_idx, store_l, store_e in [
            ("val", va_df["idx"].to_numpy(), val_logits, None),
            ("cal", ca_df["idx"].to_numpy(), cal_logits, cal_embs),
        ]:
            npz_path = out_dir / job / f"{part}.npz"
            if sha256_file(npz_path) != done["dev_hashes"][part]:
                raise ValueError(f"Modified development outputs in {job}/{part}.npz")
            with np.load(npz_path, allow_pickle=False) as z:
                if not np.array_equal(z["idx"], expected_idx):
                    raise ValueError(f"Index misalignment in {job}/{part}.npz")
                store_l[job] = z["logits"]
                if store_e is not None:
                    store_e[job] = z["embeddings"]

        with np.load(out_dir / job / "train_emb.npz", allow_pickle=False) as z:
            train_embs[job] = (z["embeddings"], z["y"])

    ensemble_members = [j for j in cfg["jobs"] if not j.startswith("raw_control")]
    method_groups: Dict[str, List[str]] = {
        fam: [j for j in ensemble_members if j.rsplit("_", 1)[0] == fam]
        for fam in cfg["families"]
    }
    method_groups["ensemble"] = ensemble_members
    if any(j.startswith("raw_control") for j in cfg["jobs"]):
        method_groups["raw_control"] = [j for j in cfg["jobs"] if j.startswith("raw_control")]

    methods_locked = {}
    for m_name, m_jobs in method_groups.items():
        # 1. Decide horizontal-flip TTA strictly on val NLL
        nlls = []
        for use_tta in (False, True):
            pooled_v = np.mean([reduce_views_logits(val_logits[j], use_tta) for j in m_jobs], axis=0)
            lp = log_softmax(pooled_v.astype(np.float64), axis=1)
            nlls.append(float(-lp[np.arange(len(yv)), yv].mean()))
        tta_choice = bool(nlls[1] < nlls[0])

        # 2. Fit per-member temperature T_m strictly on cal
        temps = [fit_temperature(reduce_views_logits(cal_logits[j], tta_choice), yc) for j in m_jobs]
        q_cal, jsd_cal, _ = calibrated_log_linear_pool(
            [reduce_views_logits(cal_logits[j], tta_choice) for j in m_jobs], temps
        )
        tscore_cal = 1.0 - q_cal[:, 3]

        # 3. Lock operating thresholds & Mondrian conformal quantiles on cal
        op_rules = select_operating_thresholds(yc, tscore_cal, target_sensitivity=cfg["target_sensitivity"])
        mondrian_q = fit_mondrian_conformal(q_cal, yc, alpha=cfg["conformal_alpha"])
        jsd_thresh = float(np.quantile(jsd_cal, 0.95))

        methods_locked[m_name] = dict(
            jobs=m_jobs,
            tta_flip=tta_choice,
            val_nll_no_tta_vs_tta=[round(nlls[0], 5), round(nlls[1], 5)],
            temperatures=[round(t, 5) for t in temps],
            operating_rules=op_rules,
            mondrian_quantiles=[round(q, 5) for q in mondrian_q],
            jsd_95_threshold=round(jsd_thresh, 5),
        )

    # 4. Fit Mahalanobis + Free-Energy OOD detector on concatenated normalized ensemble embeddings
    tr_y_ref = train_embs[ensemble_members[0]][1]
    emb_tr_cat = np.concatenate([train_embs[j][0] for j in ensemble_members], axis=1)
    emb_ca_cat = np.concatenate([cal_embs[j] for j in ensemble_members], axis=1)
    logits_ca_mean = np.mean(
        [reduce_views_logits(cal_logits[j], methods_locked["ensemble"]["tta_flip"]) for j in ensemble_members], axis=0
    )
    ood_detector = MahalanobisEnergyOOD.fit(emb_tr_cat, tr_y_ref, emb_ca_cat, logits_ca_mean)

    plan = dict(
        fingerprint=cfg["fingerprint"],
        mode=cfg["mode"],
        labels=LABELS,
        validation_n=int(len(va_df)),
        calibration_n=int(len(ca_df)),
        checkpoints=checkpoints,
        methods=methods_locked,
        ood_detector=ood_detector.to_dict(),
        safety_note=(
            "All temperatures, Neyman-Pearson FNR thresholds, Mondrian conformal quantiles, and OOD thresholds "
            "locked on calibration prior to test evaluation. Research use only."
        ),
    )
    write_json(out_dir / "locked.json", plan)
    write_json(out_dir / "lock_sha.json", {"sha256": sha256_file(out_dir / "locked.json")})
    print("[Lock] Locked primary safety operating rule:", plan["methods"]["ensemble"]["operating_rules"]["primary_safety_np99"], flush=True)
    return plan


def summarize_and_audit_results(out_dir: Path, cache_dir: Path, cfg: dict, external: bool = False) -> dict:
    plan = read_json(out_dir / "locked.json")
    lock_sha = sha256_file(out_dir / "locked.json")
    if lock_sha != read_json(out_dir / "lock_sha.json")["sha256"]:
        raise ValueError("CRITICAL: locked.json was mutated after locking!")

    source_root = cache_dir if external else out_dir
    report_dir = source_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    df_all = pd.read_csv(cache_dir / "manifest.csv")
    df = df_all.reset_index(drop=True) if external else df_all[df_all["split"] == "test"].reset_index(drop=True)
    y = df["y"].to_numpy()
    ood_model = MahalanobisEnergyOOD.from_dict(plan["ood_detector"])
    ens_rule = plan["methods"]["ensemble"]
    ens_jobs = ens_rule["jobs"]

    summary_rows = []
    operating_point_rows = []
    conds = ["clean"] if external else CONDITIONS

    # Load all prediction archives once
    loaded_npz = {j: np.load(source_root / "pred" / f"{j}.npz", allow_pickle=False) for j in plan["checkpoints"]}
    for j, z in loaded_npz.items():
        if str(z["lock_sha"]) != lock_sha or not np.array_equal(z["idx"], df["idx"].to_numpy()):
            raise ValueError(f"Prediction alignment/hash check failed on {j}")

    clean_ens_binary_primary = None
    clean_raw_ctrl_binary = None

    for cond in conds:
        for m_name, m_rule in plan["methods"].items():
            m_jobs = m_rule["jobs"]
            m_logits = [reduce_views_logits(loaded_npz[j][f"logits_{cond}"], m_rule["tta_flip"]) for j in m_jobs]
            q_prob, jsd, member_tscores = calibrated_log_linear_pool(m_logits, m_rule["temperatures"])
            tscore = 1.0 - q_prob[:, 3]

            # Conformal sets & OOD flags for primary ensemble
            conf_sets = predict_conformal_sets(q_prob, m_rule["mondrian_quantiles"])
            ambiguous_conformal = conf_sets[:, 3] & conf_sets[:, :3].any(axis=1)
            empty_conformal = ~conf_sets.any(axis=1)

            if m_name == "ensemble" and cond == "clean":
                emb_cat = np.concatenate([loaded_npz[j]["embeddings_clean"] for j in ens_jobs], axis=1)
                ood_scores, ood_flags = ood_model.score(emb_cat, np.mean(m_logits, axis=0))
            else:
                ood_scores = np.zeros(len(df), dtype=np.float64)
                ood_flags = np.zeros(len(df), dtype=bool)

            prim_thresh = m_rule["operating_rules"]["primary_safety_np99"]["threshold"]
            bin_prim = tscore >= prim_thresh
            disagree_std = member_tscores.std(axis=0) if len(m_jobs) > 1 else np.zeros(len(df))
            conflict_4vs2 = (q_prob.argmax(axis=1) == 3) != (~bin_prim)

            review_flag = (
                ambiguous_conformal
                | empty_conformal
                | (jsd > m_rule["jsd_95_threshold"])
                | (disagree_std > 0.12)
                | conflict_4vs2
                | ood_flags
                | df["qc"].to_numpy().astype(bool)
            )

            met = compute_comprehensive_metrics(y, q_prob, bin_prim, review_flag if m_name == "ensemble" else None)
            summary_rows.append(dict(condition=cond, method=m_name, operating_rule="primary_safety_np99", **met))

            if m_name == "ensemble" and cond == "clean":
                clean_ens_binary_primary = bin_prim
                # Record all 3 pre-specified operating points transparently
                for r_key, r_info in m_rule["operating_rules"].items():
                    b_r = tscore >= r_info["threshold"]
                    m_r = compute_comprehensive_metrics(y, q_prob, b_r, review_flag)
                    operating_point_rows.append(dict(operating_rule=r_key, threshold=r_info["threshold"], **m_r))

                # Save per-image predictions + conformal sets + triage zone
                pred_df = df[["idx", "group", "label"]].copy()
                pred_df["score_tumor"] = np.round(tscore, 6)
                pred_df["binary_positive_np99"] = bin_prim
                pred_df["top4"] = np.array(LABELS)[q_prob.argmax(axis=1)]
                pred_df["conformal_set"] = [
                    "|".join(LABELS[c] for c in range(4) if conf_sets[i, c]) or "EMPTY_ABSTAIN"
                    for i in range(len(df))
                ]
                pred_df["epistemic_jsd"] = np.round(jsd, 6)
                pred_df["ood_score"] = np.round(ood_scores, 5)
                pred_df["flag_ood"] = ood_flags
                pred_df["review_escalate"] = review_flag
                pred_df["triage_zone"] = np.where(
                    bin_prim & (~review_flag),
                    "HIGH_CONFIDENCE_TUMOR",
                    np.where(review_flag, "MANDATORY_RADIOLOGIST_ESCALATION", "LOW_RISK_NEGATIVE_STANDARD_READ"),
                )
                for c_idx, lbl in enumerate(LABELS):
                    pred_df[f"p_{lbl}"] = np.round(q_prob[:, c_idx], 6)
                pred_df.to_csv(report_dir / "clean_predictions.csv", index=False)

                # Subgroup Disparity Audit (size512 vs hard other_size, mapped vs unmapped, clean consensus groups)
                subgroups = {}
                if external:
                    for site_code in sorted(df["site"].unique()):
                        sm = df["site"].to_numpy() == site_code
                        subgroups[f"site_{site_code}"] = compute_comprehensive_metrics(
                            y[sm], q_prob[sm], bin_prim[sm], review_flag[sm]
                        )
                else:
                    sg_masks = {
                        "domain_512_square": df["domain_512"].to_numpy() == 1,
                        "domain_other_size_HARD": df["domain_512"].to_numpy() == 0,
                        "mapped_patient_id": df["case_code"].to_numpy() >= 0,
                        "unmapped_identity": df["case_code"].to_numpy() < 0,
                        "consensus_non_mixed_groups": ~df["mixed_label_group"].to_numpy().astype(bool),
                    }
                    for sg_name, sg_m in sg_masks.items():
                        if sg_m.any():
                            subgroups[sg_name] = compute_comprehensive_metrics(
                                y[sg_m], q_prob[sg_m], bin_prim[sg_m], review_flag[sg_m]
                            )
                write_json(report_dir / "subgroups.json", subgroups)

                if external:
                    pat_df = contiguous_patient_level_aggregation(df, tscore, prim_thresh, review_flag)
                    pat_df.to_csv(report_dir / "external_patients.csv", index=False)
                    ext_summary = {}
                    for tag, g_pat in [("all_sites", pat_df)] + [(f"site_{s}", x) for s, x in pat_df.groupby("site")]:
                        pos_p = g_pat["positive"].to_numpy()
                        cal_c = g_pat["called_contiguous"].to_numpy()
                        cal_m = g_pat["called_naive_max"].to_numpy()
                        ext_summary[tag] = dict(
                            n_patients=int(len(g_pat)),
                            positive_patients=int(pos_p.sum()),
                            negative_patients=int((~pos_p).sum()),
                            contiguous_fn=int((pos_p & ~cal_c).sum()),
                            contiguous_fp=int((~pos_p & cal_c).sum()),
                            contiguous_sensitivity=round(float(cal_c[pos_p].mean()), 4) if pos_p.any() else None,
                            contiguous_specificity=round(float((~cal_c[~pos_p]).mean()), 4) if (~pos_p).any() else None,
                            naive_max_fp=int((~pos_p & cal_m).sum()),
                            naive_max_specificity=round(float((~cal_m[~pos_p]).mean()), 4) if (~pos_p).any() else None,
                        )
                    write_json(report_dir / "external_patient_metrics.json", ext_summary)

            if m_name == "raw_control" and cond == "clean":
                clean_raw_ctrl_binary = bin_prim

    # Falsification Experiments E2 & E3: Counterfactual Lesion-Inpainting Drop & Spatial Pointing Game
    falsification = {}
    if not external:
        seg_stack = np.mean([loaded_npz[j]["seg_clean"].astype(np.float32) for j in ens_jobs], axis=0)
        peaks_head = np.mean([loaded_npz[j]["peaks_in_head"].astype(np.float32) for j in ens_jobs], axis=0)
        np.savez_compressed(report_dir / "localization.npz", idx=df["idx"].to_numpy(), seg_probs=seg_stack.astype(np.float16))

        falsification["spatial_peak_inside_cranium_rate"] = round(float((peaks_head >= 0.5).mean()), 4)

        has_ref_m = df["mask_id"].to_numpy() >= 0
        if has_ref_m.any() and (cache_dir / "masks.npy").is_file():
            masks_gt = np.load(cache_dir / "masks.npy", mmap_mode="r")[df.loc[has_ref_m, "idx"].to_numpy()] > 0
            pred_m = seg_stack[has_ref_m] >= 0.5
            inter = (pred_m & masks_gt).sum(axis=(1, 2))
            denom = pred_m.sum(axis=(1, 2)) + masks_gt.sum(axis=(1, 2))
            dice_vals = np.divide(2.0 * inter, denom, out=np.ones(len(inter), dtype=np.float64), where=(denom > 0))

            # Pointing game: does peak predicted tumor localization fall inside ground-truth tumor mask?
            hits = []
            sub_seg = seg_stack[has_ref_m]
            for k in range(len(sub_seg)):
                if masks_gt[k].any():
                    pr, pc = divmod(int(np.argmax(sub_seg[k])), MASK_SIDE)
                    hits.append(bool(masks_gt[k, pr, pc]))
            falsification["matched_positive_masks_n"] = int(has_ref_m.sum())
            falsification["localization_mean_dice"] = round(float(dice_vals.mean()), 4)
            falsification["pointing_game_lesion_hit_rate"] = round(float(np.mean(hits)), 4) if hits else None

            # Counterfactual lesion-inpainting tumor probability drop
            if "cf_logits" in loaded_npz[ens_jobs[0]]:
                cf_logits_list = [
                    reduce_views_logits(loaded_npz[j]["cf_logits"], ens_rule["tta_flip"]) for j in ens_jobs
                ]
                q_cf, _, _ = calibrated_log_linear_pool(cf_logits_list, ens_rule["temperatures"])
                orig_logits_list = [
                    reduce_views_logits(loaded_npz[j]["logits_clean"][has_ref_m], ens_rule["tta_flip"]) for j in ens_jobs
                ]
                q_orig, _, _ = calibrated_log_linear_pool(orig_logits_list, ens_rule["temperatures"])
                p_tum_orig = 1.0 - q_orig[:, 3]
                p_tum_cf = 1.0 - q_cf[:, 3]
                drops = p_tum_orig - p_tum_cf
                falsification["counterfactual_lesion_inpaint"] = dict(
                    n_evaluated=int(len(drops)),
                    mean_tumor_prob_before=round(float(p_tum_orig.mean()), 4),
                    mean_tumor_prob_after_inpaint=round(float(p_tum_cf.mean()), 4),
                    mean_probability_drop=round(float(drops.mean()), 4),
                    median_probability_drop=round(float(np.median(drops)), 4),
                )

    # Clustered bootstrap CIs
    ci_report = {}
    if clean_ens_binary_primary is not None:
        ci_report["ensemble_primary_np99"] = clustered_bootstrap_ci(
            df["group"].to_numpy(), y, clean_ens_binary_primary, n_boot=cfg["bootstrap"]
        )
        if clean_raw_ctrl_binary is not None:
            ci_report["ensemble_minus_raw_control"] = clustered_bootstrap_ci(
                df["group"].to_numpy(), y, clean_ens_binary_primary, clean_raw_ctrl_binary, n_boot=cfg["bootstrap"]
            )

    write_json(report_dir / "falsification_and_localization.json", falsification)
    write_json(report_dir / "clustered_intervals.json", ci_report)
    pd.DataFrame(summary_rows).to_csv(report_dir / "summary.csv", index=False)
    pd.DataFrame(operating_point_rows).to_csv(report_dir / "operating_points.csv", index=False)

    # Bundle lightweight reproducible report archive (without raw patient images)
    zip_dest = source_root / "MRI07_report.zip"
    with zipfile.ZipFile(zip_dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(report_dir.glob("*")):
            if f.is_file():
                zf.write(f, arcname=f"report/{f.name}")
        for meta_f in ["config.json", "locked.json", "lock_sha.json", "environment.json"]:
            if (out_dir / meta_f).is_file():
                zf.write(out_dir / meta_f, arcname=meta_f)
        if (cache_dir / "audit.json").is_file():
            zf.write(cache_dir / "audit.json", arcname="audit.json")

    for z in loaded_npz.values():
        z.close()
    print(f"[Report] Complete -> {zip_dest}", flush=True)
    return dict(operating_points=operating_point_rows, falsification=falsification, intervals=ci_report)


def prepare_external_cohort(csv_path: Path, ext_cache: Path, public_manifest: Optional[Path]) -> None:
    """Ingest authorized multi-center external CSV (`path,patient,site,label[,slice_index]`)."""
    data = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    req = {"path", "patient", "site", "label"}
    if not len(data) or not req.issubset(set(data.columns)):
        raise ValueError(f"External CSV must contain columns: {req}")
    if not data["label"].isin(LABELS).all() or data["path"].duplicated().any():
        raise ValueError("Invalid label or duplicate path in external CSV")
    if (data.groupby("patient")["site"].nunique() > 1).any():
        raise ValueError("Each patient ID must belong to exactly one site")

    known_sha = set()
    if public_manifest is not None and public_manifest.is_file():
        known_sha = set(pd.read_csv(public_manifest)["sha256"].tolist())

    ext_cache.mkdir(parents=True, exist_ok=True)
    canon_mm = np.lib.format.open_memmap(
        ext_cache / "images_canon.npy", mode="w+", dtype=np.uint8, shape=(len(data), CANON_SIDE, CANON_SIDE)
    )
    raw_mm = np.lib.format.open_memmap(
        ext_cache / "images_raw_lb.npy", mode="w+", dtype=np.uint8, shape=(len(data), CANON_SIDE, CANON_SIDE)
    )

    rows = []
    for i, row in data.iterrows():
        fpath = (csv_path.parent / row["path"]).resolve()
        if not fpath.is_relative_to(csv_path.parent.resolve()):
            raise ValueError(f"External image path escapes study root: {fpath}")
        raw_bytes = fpath.read_bytes()
        dig = sha256_bytes(raw_bytes)
        if dig in known_sha:
            raise ValueError(f"Public benchmark image detected in external cohort: {row['path']}")
        canon_u8, lb_u8, _, meta = canonicalize_slice(raw_bytes, None, deconfound=True)
        canon_mm[i] = canon_u8
        raw_mm[i] = lb_u8
        rows.append(dict(
            idx=i,
            path=row["path"],
            patient=row["patient"],
            site=row["site"],
            slice_index=int(row["slice_index"]) if "slice_index" in data.columns and row["slice_index"] != "" else i,
            label=row["label"],
            y=LABELS.index(row["label"]),
            mask_id=-1,
            sha256=dig,
            domain_512=int(meta["width"] == 512 and meta["height"] == 512),
            **meta,
        ))
    canon_mm.flush()
    raw_mm.flush()
    df_ext = pd.DataFrame(rows)
    df_ext["group"] = pd.factorize(df_ext["patient"])[0]
    df_ext.to_csv(ext_cache / "manifest.csv", index=False)

    # Audit per-site class balance (warn if any site lacks same-scanner negative controls!)
    site_warnings = []
    for s_code, g_s in df_ext.groupby("site"):
        n_pos = int((g_s["y"] != 3).sum())
        n_neg = int((g_s["y"] == 3).sum())
        if n_pos == 0 or n_neg == 0:
            site_warnings.append(f"Site {s_code} lacks same-scanner positives ({n_pos}) or negatives ({n_neg})!")
    write_json(ext_cache / "external_audit.json", dict(
        n_images=int(len(df_ext)),
        n_patients=int(df_ext["patient"].nunique()),
        n_sites=int(df_ext["site"].nunique()),
        site_balance_warnings=site_warnings,
    ))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "quick", "smoke"], required=True)
    ap.add_argument("--stage", choices=["prepare", "fit", "all", "external"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--devices", type=str, default="0,1")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--ref-zip", type=Path, default=None)
    ap.add_argument("--external-csv", type=Path, default=None)
    ap.add_argument("--external-out", type=Path, default=None)
    args = ap.parse_args()

    out_dir = args.out.resolve()
    cache_dir = args.cache.resolve()
    weights_dir = args.weights.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    cfg = build_config(args.mode, args.batch, args.workers)
    if (out_dir / "config.json").is_file():
        old_cfg = read_json(out_dir / "config.json")
        if old_cfg["fingerprint"] != cfg["fingerprint"]:
            raise ValueError("Existing output directory has a different protocol fingerprint. Use a clean folder.")
    else:
        write_json(out_dir / "config.json", cfg)

    import torch
    if not (out_dir / "environment.json").is_file():
        write_json(out_dir / "environment.json", dict(
            python=sys.version,
            platform=platform.platform(),
            pytorch=torch.__version__,
            cuda=torch.version.cuda,
            gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        ))

    if args.stage == "external":
        if args.external_csv is None or args.external_out is None:
            raise ValueError("--external-csv and --external-out are required for --stage external")
        ext_out = args.external_out.resolve()
        prepare_external_cohort(args.external_csv.resolve(), ext_out, cache_dir / "manifest.csv")
        run_parallel_pool("external", cfg["jobs"], args.devices, out_dir, ext_out, weights_dir)
        summarize_and_audit_results(out_dir, ext_out, cfg, external=True)
        return

    # Stage 1: Prepare & Shortcut Probe Audit
    if args.mode == "smoke":
        audit = build_synthetic_smoke_cache(cache_dir)
    else:
        audit = prepare_real_dataset(cache_dir, args.data, args.ref_zip)
    write_json(out_dir / "audit.json", audit)
    print("[Audit] Shortcut probe AUROCs (Before vs After MRI07 Canonicalization):",
          json.dumps(audit["shortcut_probes_val"], indent=2), flush=True)

    if args.stage == "prepare":
        return

    # Stage 2: Fit & Cryptographic Calibration Lock (no test access)
    if not (out_dir / "locked.json").is_file():
        run_parallel_pool("train", cfg["jobs"], args.devices, out_dir, cache_dir, weights_dir)
        lock_protocol_before_test(out_dir, cache_dir, cfg)

    if args.stage == "fit":
        return

    # Stage 3: Locked Test Inference, Counterfactual Falsification & Clustered Intervals
    run_parallel_pool("infer", cfg["jobs"], args.devices, out_dir, cache_dir, weights_dir)
    summarize_and_audit_results(out_dir, cache_dir, cfg, external=False)


if __name__ == "__main__":
    main()
