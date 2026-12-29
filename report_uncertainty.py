"""Supplementary uncertainty audit; does not change model selection or predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from brain_mri import LABELS, write_json


def summarize(files, repetitions=2000):
    result = {}
    rng = np.random.default_rng(431)
    alpha_each = .05 / len(files)
    for file in files:
        df = pd.read_csv(file, dtype={"group": str})
        for column in ("label", "prediction", "group", "image_path"):
            if column not in df:
                raise ValueError(f"Missing {column}: {file}")
        if df.image_path.duplicated().any() or not set(df.label).issubset(LABELS) or not set(df.prediction).issubset(LABELS):
            raise ValueError("Invalid evaluation rows")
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
        result[Path(file).stem] = dict(n=n, groups=len(groups), errors=e,
              duplicate_group_bootstrap_error_ci95=np.quantile(boot,[.025,.975]).tolist(),
              simultaneous_one_sided_image_independence_error_upper95=upper,
              simultaneous_upper_below_1pct=upper < .01,
              tumor_to_notumor_errors=int((tumor & (df.prediction == "notumor")).sum()),
              tumor_images=int(tumor.sum()), notes="Groups are heuristic duplicate groups unless real patient IDs supplied. Bootstrap with zero observed errors is degenerate; it does not prove zero risk. Binomial simultaneous bound assumes independent images, which is not established by pHash.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="test_results")
    parser.add_argument("--out", default="supplementary_uncertainty.json")
    args = parser.parse_args()
    files = sorted(Path(args.results).glob("*_predictions.csv"))
    if not files:
        raise ValueError("No prediction files; finish the real test first")
    write_json(args.out, summarize(files))
