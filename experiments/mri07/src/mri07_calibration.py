"""MRI07 Per-Model Temperature Scaling, Neyman-Pearson FNR Control, Mondrian Conformal & OOD."""
from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.covariance import LedoitWolf
from sklearn.metrics import f1_score, roc_auc_score

from mri07_data import LABELS


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Optimize scalar temperature T > 0 on calibration logits by minimizing 4-class NLL."""
    logits64 = logits.astype(np.float64)

    def nll_obj(log_t: float) -> float:
        t = math.exp(log_t)
        lprobs = log_softmax(logits64 / t, axis=1)
        return float(-lprobs[np.arange(len(y)), y].mean())

    res = minimize_scalar(nll_obj, bounds=(math.log(0.25), math.log(8.0)), method="bounded")
    return float(math.exp(res.x))


def calibrated_log_linear_pool(
    member_logits: List[np.ndarray],
    temperatures: List[float],
    weights: Optional[List[float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calibrate each model individually in log-probability space, then compute weighted log-linear pool
    (minimum KL-divergence consensus) + Jensen-Shannon epistemic disagreement across members.
    """
    m = len(member_logits)
    if weights is None:
        w = np.full(m, 1.0 / m, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()

    member_lprobs = [log_softmax(z.astype(np.float64) / t, axis=1) for z, t in zip(member_logits, temperatures)]
    member_probs = [np.exp(lp) for lp in member_lprobs]

    pooled_log = sum(wi * lp for wi, lp in zip(w, member_lprobs))
    q_ens = softmax(pooled_log, axis=1)

    # Jensen-Shannon divergence across calibrated members (bounded in [0, ln(4)])
    mean_prob = sum(wi * p for wi, p in zip(w, member_probs))
    h_mean = -np.sum(mean_prob * np.log(np.clip(mean_prob, 1e-12, 1.0)), axis=1)
    h_members = sum(
        wi * (-np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=1))
        for wi, p in zip(w, member_probs)
    )
    jsd = np.clip(h_mean - h_members, 0.0, None)
    member_tumor_scores = np.stack([1.0 - p[:, 3] for p in member_probs], axis=0)
    return q_ens, jsd, member_tumor_scores


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 12) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= b0) & (conf <= b1)
        if mask.any():
            ece += mask.mean() * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)


def select_operating_thresholds(
    y_cal: np.ndarray,
    tumor_scores_cal: np.ndarray,
    target_sensitivity: float = 0.990,
    min_nondegenerate_spec: float = 0.850,
    legacy_spec_floor: float = 0.980,
) -> dict:
    """
    Lock THREE pre-specified operating thresholds strictly on `cal`:
      1) primary_safety_np99: Neyman-Pearson / Conformal FNR-controlled rule targeting >=99.0% sensitivity
         (picks highest specificity among thresholds achieving sensitivity >= target_sensitivity)
      2) balanced_cost_5to1: Bayes decision threshold with explicit clinical cost ratio C_FN : C_FP = 5 : 1
      3) mri06_compat_spec98: Legacy MRI06 specificity >= 98% rule for historical benchmark comparison
    """
    is_pos = y_cal != 3
    is_neg = y_cal == 3
    pos_scores = tumor_scores_cal[is_pos]
    neg_scores = tumor_scores_cal[is_neg]

    candidates = np.unique(np.concatenate([[0.01, 0.05, 0.10, 0.1667, 0.50, 0.95], tumor_scores_cal]))
    candidates = np.sort(candidates)

    # 1. Primary safety-first Neyman-Pearson rule (Sensitivity >= 99%)
    best_np_thresh = 0.1667
    best_np_spec = -1.0
    best_np_sens = 0.0
    degenerate_np = False
    for t in candidates:
        sens = float((pos_scores >= t).mean()) if pos_scores.size else 1.0
        spec = float((neg_scores < t).mean()) if neg_scores.size else 1.0
        if sens >= target_sensitivity and spec >= best_np_spec:
            best_np_spec = spec
            best_np_sens = sens
            best_np_thresh = float(t)

    if best_np_spec < min_nondegenerate_spec:
        degenerate_np = True
        # Fallback to maximizing Youden with 4x sensitivity weight on cal
        best_j = -1e9
        for t in candidates:
            sens = float((pos_scores >= t).mean()) if pos_scores.size else 1.0
            spec = float((neg_scores < t).mean()) if neg_scores.size else 1.0
            j = 4.0 * sens + spec
            if j > best_j:
                best_j, best_np_thresh, best_np_sens, best_np_spec = j, float(t), sens, spec

    # 2. Cost-sensitive 5:1 rule (C_FN=5, C_FP=1 -> posterior cutoff 1/(1+5) = 0.1667)
    cost_thresh = 1.0 / 6.0

    # 3. Legacy MRI06 specificity >= 98% rule
    best_leg_thresh = 0.50
    best_leg_sens = -1.0
    best_leg_spec = 0.0
    for t in candidates:
        sens = float((pos_scores >= t).mean()) if pos_scores.size else 1.0
        spec = float((neg_scores < t).mean()) if neg_scores.size else 1.0
        if spec >= legacy_spec_floor:
            if sens > best_leg_sens or (sens == best_leg_sens and spec > best_leg_spec):
                best_leg_sens, best_leg_spec, best_leg_thresh = sens, spec, float(t)

    return dict(
        primary_safety_np99=dict(
            threshold=best_np_thresh,
            cal_sensitivity=round(best_np_sens, 4),
            cal_specificity=round(best_np_spec, 4),
            degenerate=degenerate_np,
        ),
        balanced_cost_5to1=dict(
            threshold=round(cost_thresh, 6),
            cal_sensitivity=round(float((pos_scores >= cost_thresh).mean()), 4),
            cal_specificity=round(float((neg_scores < cost_thresh).mean()), 4),
            degenerate=False,
        ),
        mri06_compat_spec98=dict(
            threshold=best_leg_thresh,
            cal_sensitivity=round(max(best_leg_sens, 0.0), 4),
            cal_specificity=round(best_leg_spec, 4),
            degenerate=bool(best_leg_sens < 0),
        ),
    )


def fit_mondrian_conformal(probs_cal: np.ndarray, y_cal: np.ndarray, alpha: float = 0.02) -> List[float]:
    """
    Class-conditional (Mondrian) split conformal prediction quantiles at coverage 1 - alpha (default 98%).
    Guarantees finite-sample marginal coverage per class without letting majority classes starve rare subtypes.
    """
    quantiles = []
    for c in range(4):
        mask = y_cal == c
        if not mask.any():
            quantiles.append(1.0)
            continue
        scores = 1.0 - probs_cal[mask, c]
        n_c = len(scores)
        level = min(1.0, math.ceil((n_c + 1) * (1.0 - alpha)) / n_c)
        q_c = float(np.quantile(scores, level, method="higher"))
        quantiles.append(q_c)
    return quantiles


def predict_conformal_sets(probs: np.ndarray, quantiles: List[float]) -> np.ndarray:
    """Boolean membership matrix (N, 4) for Mondrian conformal prediction sets."""
    nonconf = 1.0 - probs
    q_arr = np.asarray(quantiles, dtype=np.float64)[None, :]
    return nonconf <= q_arr


class MahalanobisEnergyOOD:
    """Penultimate-embedding Ledoit-Wolf shrunk Mahalanobis + Free-Energy OOD detector locked on train/cal."""
    def __init__(self, means: np.ndarray, precision: np.ndarray, energy_mean: float, energy_std: float,
                 maha_mean: float, maha_std: float, threshold_975: float):
        self.means = means
        self.precision = precision
        self.energy_mean = energy_mean
        self.energy_std = max(energy_std, 1e-6)
        self.maha_mean = maha_mean
        self.maha_std = max(maha_std, 1e-6)
        self.threshold_975 = threshold_975

    @classmethod
    def fit(cls, emb_train: np.ndarray, y_train: np.ndarray,
            emb_cal: np.ndarray, logits_cal: np.ndarray) -> "MahalanobisEnergyOOD":
        emb_tr = emb_train / np.maximum(np.linalg.norm(emb_train, axis=1, keepdims=True), 1e-8)
        emb_ca = emb_cal / np.maximum(np.linalg.norm(emb_cal, axis=1, keepdims=True), 1e-8)

        means = []
        centered = []
        for c in range(4):
            m = emb_tr[y_train == c]
            mu = m.mean(axis=0) if len(m) > 0 else emb_tr.mean(axis=0)
            means.append(mu)
            if len(m) > 0:
                centered.append(m - mu)
        means_arr = np.stack(means, axis=0)
        lw = LedoitWolf().fit(np.concatenate(centered, axis=0))
        precision = lw.precision_.astype(np.float64)

        maha_cal = cls._raw_maha(emb_ca, means_arr, precision)
        energy_cal = -np.log(np.sum(np.exp(logits_cal - logits_cal.max(1, keepdims=True)), axis=1)) - logits_cal.max(1)

        m_mu, m_sd = float(maha_cal.mean()), float(max(maha_cal.std(), 1e-6))
        e_mu, e_sd = float(energy_cal.mean()), float(max(energy_cal.std(), 1e-6))
        combined_cal = 0.65 * ((maha_cal - m_mu) / m_sd) + 0.35 * ((energy_cal - e_mu) / e_sd)
        thresh = float(np.quantile(combined_cal, 0.975))
        return cls(means_arr, precision, e_mu, e_sd, m_mu, m_sd, thresh)

    @staticmethod
    def _raw_maha(emb_norm: np.ndarray, means: np.ndarray, precision: np.ndarray) -> np.ndarray:
        dists = []
        for c in range(4):
            diff = emb_norm - means[c]
            d = np.einsum("ni,ij,nj->n", diff, precision, diff)
            dists.append(d)
        return np.min(np.stack(dists, axis=1), axis=1)

    def score(self, emb: np.ndarray, logits: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        emb_n = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
        maha = self._raw_maha(emb_n, self.means, self.precision)
        energy = -np.log(np.sum(np.exp(logits - logits.max(1, keepdims=True)), axis=1)) - logits.max(1)
        comb = 0.65 * ((maha - self.maha_mean) / self.maha_std) + 0.35 * ((energy - self.energy_mean) / self.energy_std)
        return comb, comb > self.threshold_975

    def to_dict(self) -> dict:
        return dict(
            means=self.means.tolist(),
            precision=self.precision.tolist(),
            energy_mean=self.energy_mean,
            energy_std=self.energy_std,
            maha_mean=self.maha_mean,
            maha_std=self.maha_std,
            threshold_975=self.threshold_975,
        )

    @classmethod
    def from_dict(cls, d: dict) -> "MahalanobisEnergyOOD":
        return cls(
            means=np.asarray(d["means"], dtype=np.float64),
            precision=np.asarray(d["precision"], dtype=np.float64),
            energy_mean=float(d["energy_mean"]),
            energy_std=float(d["energy_std"]),
            maha_mean=float(d["maha_mean"]),
            maha_std=float(d["maha_std"]),
            threshold_975=float(d["threshold_975"]),
        )


def compute_comprehensive_metrics(
    y: np.ndarray,
    probs: np.ndarray,
    binary_pos: np.ndarray,
    review_flag: Optional[np.ndarray] = None,
) -> dict:
    """Full-denominator clinical & multi-class evaluation metrics (never drops abstained/flagged cases!)."""
    is_pos = y != 3
    is_neg = y == 3
    n_pos = int(is_pos.sum())
    n_neg = int(is_neg.sum())
    tp = int((is_pos & binary_pos).sum())
    fn = int((is_pos & ~binary_pos).sum())
    fp = int((is_neg & binary_pos).sum())
    tn = int((is_neg & ~binary_pos).sum())

    tumor_score = 1.0 - probs[:, 3]
    auroc = float(roc_auc_score(is_pos.astype(int), tumor_score)) if (n_pos > 0 and n_neg > 0) else float("nan")
    pred4 = probs.argmax(axis=1)
    acc4 = float((pred4 == y).mean()) if len(y) else float("nan")
    mf1 = float(f1_score(y, pred4, labels=[0, 1, 2, 3], average="macro", zero_division=0)) if len(y) else float("nan")
    ece = expected_calibration_error(probs, y) if len(y) else float("nan")

    out = dict(
        n=int(len(y)),
        positives=n_pos,
        negatives=n_neg,
        tp=tp,
        fn=fn,
        fp=fp,
        tn=tn,
        sensitivity=round(tp / n_pos, 4) if n_pos else float("nan"),
        specificity=round(tn / n_neg, 4) if n_neg else float("nan"),
        fpr=round(fp / n_neg, 4) if n_neg else float("nan"),
        fnr=round(fn / n_pos, 4) if n_pos else float("nan"),
        ppv=round(tp / (tp + fp), 4) if (tp + fp) else float("nan"),
        npv=round(tn / (tn + fn), 4) if (tn + fn) else float("nan"),
        auroc=round(auroc, 4) if not math.isnan(auroc) else None,
        accuracy4=round(acc4, 4),
        macro_f1=round(mf1, 4),
        ece=round(ece, 4),
    )
    if review_flag is not None:
        rev = review_flag.astype(bool)
        out["review_count"] = int(rev.sum())
        out["review_rate"] = round(float(rev.mean()), 4)
        out["fn_unflagged"] = int((is_pos & ~binary_pos & ~rev).sum())
    return out


def clustered_bootstrap_ci(
    groups: np.ndarray,
    y: np.ndarray,
    binary_pos_a: np.ndarray,
    binary_pos_b: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    seed: int = 2027,
) -> dict:
    """Cluster-level bootstrap 95% confidence intervals (and paired difference A - B if B is supplied)."""
    uniq_g, inv = np.unique(groups, return_inverse=True)
    n_g = len(uniq_g)
    rng = np.random.default_rng(seed)
    sens_list, spec_list = [], []
    is_pos = y != 3
    is_neg = y == 3

    # Pre-index slices per group for fast vectorized cluster resampling
    grp_indices = [np.where(inv == g)[0] for g in range(n_g)]
    for _ in range(n_boot):
        sampled = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([grp_indices[g] for g in sampled])
        p_idx = is_pos[idx]
        n_idx = is_neg[idx]
        if p_idx.any():
            sa = float(binary_pos_a[idx][p_idx].mean())
            sb = float(binary_pos_b[idx][p_idx].mean()) if binary_pos_b is not None else 0.0
            sens_list.append(sa - sb if binary_pos_b is not None else sa)
        if n_idx.any():
            spa = float((~binary_pos_a[idx][n_idx]).mean())
            spb = float((~binary_pos_b[idx][n_idx]).mean()) if binary_pos_b is not None else 0.0
            spec_list.append(spa - spb if binary_pos_b is not None else spa)

    def pct(vals: List[float]) -> Optional[List[float]]:
        if len(vals) < 20:
            return None
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return dict(sensitivity_ci95=pct(sens_list), specificity_ci95=pct(spec_list))


def contiguous_patient_level_aggregation(
    df_ext: pd.DataFrame,
    slice_scores: np.ndarray,
    slice_thresh: float,
    review_flags: np.ndarray,
) -> pd.DataFrame:
    """
    Slice-count-robust patient-level aggregation for 3D multi-slice external hospital cohorts:
      - Orders slices within each patient (`slice_index` if provided, else path sort).
      - Computes Top-2 Contiguous Z-Window Mean score S_pat = max_z 0.5*(s_z + s_{z+1}) when K >= 4
        (preventing single-slice noise on 150-slice 1mm 3D scans from destroying patient specificity!),
        plus single-slice ultra-high-confidence override (s_z >= max(0.85, slice_thresh + 0.35)) for tiny focal lesions.
    """
    rows = []
    work = df_ext.copy()
    work["score"] = slice_scores
    work["slice_called"] = slice_scores >= slice_thresh
    work["review"] = review_flags
    sort_cols = ["patient", "slice_index"] if "slice_index" in work.columns else ["patient", "path"]
    work = work.sort_values(sort_cols)

    for pat_id, g in work.groupby("patient", sort=False):
        s = g["score"].to_numpy(dtype=np.float64)
        k = len(s)
        if k >= 4:
            contig2 = 0.5 * (s[:-1] + s[1:])
            pat_score = float(max(contig2.max(), s.max() - 0.18))
        else:
            pat_score = float(s.max())
        focal_override = bool(s.max() >= max(0.85, slice_thresh + 0.35))
        called = bool((pat_score >= slice_thresh) or focal_override)
        rows.append(dict(
            patient=pat_id,
            site=str(g["site"].iloc[0]),
            n_slices=k,
            positive=bool((g["y"] != 3).any()),
            patient_score=round(pat_score, 5),
            called_contiguous=called,
            called_naive_max=bool(g["slice_called"].any()),
            review=bool(g["review"].any()),
        ))
    return pd.DataFrame(rows)
