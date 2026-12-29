"""Aggregate a results directory into ranks and relative MAE changes."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CORRECTION = ("vanilla", "resishrink", "quinlan", "resmem", "gp_resid", "gbm_resid", "cs_correct")
IMBALANCE = ("smoter", "smogn", "lds", "balanced_mse", "conr", "prime", "cems")
CONTROLS = ("resishrink_euclid", "resishrink_full", "resishrink_mean", "quinlan_shrunk", "resmem_shrunk", "shift")
TABULAR = ("catboost", "extratrees", "gp", "realmlp", "tabm", "tabpfn")
GROUPS = {
    "shared_backbone": CORRECTION + IMBALANCE,
    "correction": CORRECTION,
    "imbalance": ("vanilla", "resishrink") + IMBALANCE,
    "controls": ("vanilla", "resishrink") + CONTROLS,
    "with_tabular": CORRECTION + TABULAR,
}
METRICS = ("overall", "sparse", "dense")
KEY = ["dataset", "split", "seed", "method"]


def check_grid(df, datasets, splits, seeds, methods):
    if df.empty:
        return ["empty ledger"]
    problems = []
    expected = {(d, int(s), int(seed), m) for d in datasets for s in splits for seed in seeds for m in methods}
    seen = [(a, int(b), int(c), d) for a, b, c, d in df[KEY].itertuples(index=False, name=None)]
    if len(seen) != len(set(seen)):
        problems.append(f"{len(seen) - len(set(seen))} duplicate rows")
    missing, extra = expected - set(seen), set(seen) - expected
    if missing:
        problems.append(f"{len(missing)} missing rows, e.g. {sorted(missing)[:3]}")
    if extra:
        problems.append(f"{len(extra)} unexpected rows, e.g. {sorted(extra)[:3]}")
    vals = df[list(METRICS) + ["tuning_mae", "seconds"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        problems.append(f"{int((~np.isfinite(vals).all(axis=1)).sum())} rows with non-finite values")
    return problems


def aggregate(df, by=("dataset",)):
    """Average over seeds within a split, then over splits."""
    per_split = df.groupby(["dataset", "split", "method"])[list(METRICS)].mean()
    return per_split.groupby(list(by) + ["method"]).mean().reset_index()


def rank_table(cells, methods):
    """Mean rank over datasets and percent change in MAE relative to vanilla."""
    sub = cells[cells["method"].isin(methods)].copy()
    base = sub[sub["method"] == "vanilla"].set_index("dataset")
    if base.empty:
        raise ValueError("vanilla rows missing")
    for m in METRICS:
        sub[f"{m}_rank"] = sub.groupby("dataset")[m].rank(method="average")
        sub[f"{m}_rel"] = 100.0 * (sub[m].to_numpy() / base.loc[sub["dataset"], m].to_numpy() - 1.0)
    rows = []
    for method, part in sub.groupby("method"):
        row = {"method": method}
        for m in METRICS:
            row[f"{m}_rank"] = float(part[f"{m}_rank"].mean())
            row[f"{m}_rel_mean"] = float(part[f"{m}_rel"].mean())
            row[f"{m}_rel_median"] = float(part[f"{m}_rel"].median())
            row[f"{m}_rel_worst"] = float(part[f"{m}_rel"].max())
            row[f"{m}_improved"] = int((part[f"{m}_rel"] < 0).sum())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["overall_rank", "method"]).reset_index(drop=True), sub


def pairwise_vs_resishrink(cells, methods):
    rows = []
    ours = cells[cells["method"] == "resishrink"].set_index("dataset")["overall"]
    for method in methods:
        if method == "resishrink":
            continue
        other = cells[cells["method"] == method].set_index("dataset")["overall"]
        pair = pd.concat([ours, other], axis=1, keys=["resishrink", "other"]).dropna()
        diff = pair["resishrink"] - pair["other"]
        p = 1.0 if np.allclose(diff, 0) else float(wilcoxon(pair["resishrink"], pair["other"]).pvalue)
        rows.append({"comparator": method, "resishrink_wins": int((diff < 0).sum()),
                     "resishrink_losses": int((diff > 0).sum()), "ties": int((diff == 0).sum()),
                     "n_datasets": len(pair), "wilcoxon_p": p})
    return pd.DataFrame(rows)


def score_dir(outdir):
    outdir = Path(outdir)
    design = json.loads((outdir / "manifest.json").read_text(encoding="utf-8"))["design"]
    status = json.loads((outdir / "status.json").read_text(encoding="utf-8"))
    ledger = outdir / "ledger.csv"
    df = pd.read_csv(ledger, float_precision="round_trip") if ledger.exists() else pd.DataFrame()
    problems = [] if status.get("state") == "complete" else [f"run state is {status.get('state')}"]
    problems += check_grid(df, design["datasets"], design["splits"], design["seeds"], design["methods"])
    if problems:
        raise SystemExit("Cannot score an incomplete run: " + "; ".join(problems))
    methods = design["methods"]
    if "vanilla" not in methods:
        raise SystemExit("Scoring needs the vanilla method as reference")

    dest = outdir / "scores"
    dest.mkdir(exist_ok=True)
    cells = aggregate(df)
    cells.to_csv(dest / "per_dataset_mae.csv", index=False)
    shown = ["method", "overall_rank", "overall_rel_mean", "overall_rel_worst", "sparse_rank",
             "sparse_rel_mean", "dense_rank", "dense_rel_mean"]
    seen = set()
    for group, members in GROUPS.items():
        present = tuple(m for m in members if m in methods)
        if len([m for m in present if m not in ("vanilla", "resishrink")]) == 0 and group != "correction":
            continue
        if present in seen or (group == "shared_backbone" and not set(IMBALANCE) & set(present)):
            continue
        seen.add(present)
        table, detail = rank_table(cells, present)
        table.to_csv(dest / f"{group}_summary.csv", index=False)
        detail.to_csv(dest / f"{group}_per_dataset.csv", index=False)
        print(f"\n[{group}]  relative MAE in % versus vanilla; lower is better")
        print(table[shown].round(2).to_string(index=False))
    if "resishrink" in methods:
        pairwise_vs_resishrink(cells, methods).to_csv(dest / "pairwise_vs_resishrink.csv", index=False)
        if "alpha" in df:
            df[df["method"] == "resishrink"].groupby("dataset")["alpha"].mean().to_csv(dest / "trust_level.csv")
    print(f"\nWrote {dest}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", type=Path, default=Path("results/main"))
    score_dir(ap.parse_args().outdir)


if __name__ == "__main__":
    sys.exit(main())
