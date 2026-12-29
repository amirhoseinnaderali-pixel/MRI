"""Supplementary uncertainty audit; does not change model selection or predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from brain_mri import CONDITIONS, LABELS, interval, write_json


def summarize(files, repetitions=2000):
    files = list(files)
    if not files:
        raise ValueError("No prediction files")
    if repetitions < 1:
        raise ValueError("At least one bootstrap replicate is required")
    result = {}
    reference = None
    rng = np.random.default_rng(431)
    alpha_each = .05 / len(files)
    for file in files:
        df = pd.read_csv(file, dtype={"group": str})
        for column in ("label", "prediction", "group", "image_path"):
            if column not in df:
                raise ValueError(f"Missing {column}: {file}")
        if df.image_path.duplicated().any() or not set(df.label).issubset(LABELS) or not set(df.prediction).issubset(LABELS):
            raise ValueError("Invalid evaluation rows")
        if df.empty or df[["group", "image_path"]].isna().any().any():
            raise ValueError(f"Missing evaluation data: {file}")
        identities = df.set_index("image_path")[["label", "group"]].sort_index()
        if reference is None:
            reference = identities
        elif not identities.equals(reference):
            raise ValueError("Conditions must cover the same images, labels and groups")
        errors = (df.label != df.prediction).astype(int)
        groups = pd.DataFrame(dict(group=df.group, error=errors)).groupby("group").error.agg(["sum", "count"])
        boot = []
        for _ in range(repetitions):
            selected = rng.integers(0, len(groups), len(groups))
            boot.append(float(groups["sum"].to_numpy()[selected].sum() / groups["count"].to_numpy()[selected].sum()))
        n, e = len(df), int(errors.sum())
        # One-sided simultaneous upper bound across all listed conditions, under image independence.
        upper = float(beta.ppf(1-alpha_each, e+1, n-e)) if e < n else 1.
        tumor = df.label != "notumor"
        missed = int((tumor & (df.prediction == "notumor")).sum())
        positives = int(tumor.sum())
        if not positives or positives == n:
            raise ValueError("Both tumor and no-tumor examples are required")
        false_alarms = int((~tumor & (df.prediction != "notumor")).sum())
        missed_upper = float(beta.ppf(1-alpha_each, missed+1, positives-missed)) if missed < positives else 1.
        result[Path(file).stem] = dict(n=n, groups=len(groups), errors=e,
              duplicate_group_bootstrap_error_ci95=np.quantile(boot,[.025,.975]).tolist(),
              simultaneous_one_sided_image_independence_error_upper95=upper,
              simultaneous_upper_below_1pct=upper < .01,
              tumor_to_notumor_errors=missed, tumor_images=positives,
              missed_tumor_rate=missed/positives, missed_tumor_image_ci95=interval(missed, positives),
              simultaneous_missed_tumor_image_upper95=missed_upper,
              false_alarms=false_alarms, no_tumor_images=n-positives,
              false_alarm_rate=false_alarms/(n-positives),
              observed_accuracy_at_least_98pct=e*100 <= 2*n,
              notes="Image-level estimates. Bounds assume independent images. Duplicate groups do not establish patient independence. Bootstrap with zero observed errors is degenerate.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="test_results")
    parser.add_argument("--out", default="supplementary_uncertainty.json")
    args = parser.parse_args()
    files = sorted(Path(args.results).glob("*_predictions.csv"))
    if {file.name for file in files} != {c + "_predictions.csv" for c in CONDITIONS}:
        raise ValueError("All eight condition files are required for the full report")
    write_json(args.out, summarize(files))
