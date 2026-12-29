"""Pinned benchmark datasets and the fixed train/tune/test splits.

Each dataset has one fixed source, target, row count and column count.
A download that does not match raises instead of falling back to another source.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing, fetch_openml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("RESISHRINK_DATA_DIR", ROOT / "data"))

UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases"
MONTHS = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}
DAYS = {d: i + 1 for i, d in enumerate("mon tue wed thu fri sat sun".split())}

# name: (source, target, rows, inputs, categorical columns, excluded columns)
SPECS = {
    "abalone": (183, "Class_number_of_rings", 4177, 8, ("Sex",), ()),
    "california": ("sklearn", "MedHouseVal", 20640, 8, (), ()),
    "bike": (44063, "count", 17379, 11,
             ("season", "year", "month", "hour", "holiday", "weekday", "workingday", "weather"), ()),
    "wine": (287, "quality", 6497, 11, (), ()),
    "energy": (1472, "y1", 768, 8, ("V6", "V8"), ("y2",)),
    "airfoil": ("uci", "sound", 1503, 5, (), ()),
    "superconductor": (44964, "critical_temp", 21263, 81, (), ()),
    "cpu": (573, "usr", 8192, 21, (), ()),
    "forest_fires": ("uci", "Area", 517, 12, ("Month", "Day"), ()),
}
DATASETS = tuple(SPECS)
SPLITS = (101, 202, 303, 404, 505)


def _download(path):
    with urlopen(f"{UCI}/{path}", timeout=120) as response:
        return io.BytesIO(response.read())


def _fetch(name):
    source, target, _, _, categorical, excluded = SPECS[name]
    if isinstance(source, int):
        bunch = fetch_openml(data_id=source, as_frame=True)
        frame, origin = bunch.frame, {"provider": "OpenML", "data_id": source}
        if bunch.target.name != target:
            raise ValueError(f"{name}: expected target {target}, got {bunch.target.name}")
    elif name == "california":
        frame, origin = fetch_california_housing(as_frame=True).frame, {"provider": "scikit-learn"}
    elif name == "airfoil":
        frame = pd.read_csv(_download("00291/airfoil_self_noise.dat"), sep=r"\s+", header=None,
                            names=["frequency", "angle", "chord", "velocity", "displacement", "sound"])
        origin = {"provider": "UCI", "dataset": "Airfoil self noise"}
    else:
        raw = pd.read_csv(_download("forest-fires/forestfires.csv"))
        raw["month"] = raw["month"].map(MONTHS)
        raw["day"] = raw["day"].map(DAYS)
        frame = raw[["area"] + [c for c in raw.columns if c != "area"]].copy()
        frame.columns = ["Area", "X", "Y", "Month", "Day", "FFMC", "DMC", "DC", "ISI", "Temp", "RH", "Wind", "Rain"]
        # The splits index rows, so the fixed row order of this benchmark is restored here.
        order = np.array(Path(__file__).with_name("forest_fires_order.txt").read_text().split(), dtype=int)
        frame = frame.iloc[order].reset_index(drop=True)
        origin = {"provider": "UCI", "dataset": "Forest fires"}

    frame = frame.drop(columns=[c for c in frame if c in excluded
                                or str(c).lower().startswith(("unnamed:", "rownames"))])
    y = pd.to_numeric(frame[target], errors="coerce")
    keep = np.isfinite(y)
    frame = frame.loc[keep].reset_index(drop=True)
    frame[target] = y.loc[keep].to_numpy(dtype=float)
    cats = [c for c in categorical if c in frame]
    cats += [c for c in frame if c != target and str(frame[c].dtype) == "category" and c not in cats]
    meta = {"dataset": name, "target": target, "source": origin, "n": len(frame),
            "d": frame.shape[1] - 1, "categorical": cats, "excluded_columns": list(excluded)}
    return frame, meta


def _check(name, frame, meta):
    _, target, rows, inputs, _, excluded = SPECS[name]
    if meta["target"] != target or frame.shape != (rows, inputs + 1):
        raise ValueError(f"{name}: expected {rows} rows and {inputs} inputs for target {target}, "
                         f"got shape {frame.shape} and target {meta['target']}")
    if any(c in frame for c in excluded):
        raise ValueError(f"{name}: excluded columns {excluded} are present")


def prepare_dataset(name, force=False):
    """Download one dataset into the cache unless it is already there."""
    if name not in SPECS:
        raise ValueError(f"Unknown dataset: {name}. Choose from {', '.join(DATASETS)}")
    table, info = CACHE / f"{name}.pkl", CACHE / f"{name}_meta.json"
    if table.exists() and info.exists() and not force:
        return json.loads(info.read_text(encoding="utf-8"))
    frame, meta = _fetch(name)
    _check(name, frame, meta)
    CACHE.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(table)
    info.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_dataset(name):
    """Return (feature frame, target vector, metadata)."""
    if name not in SPECS:
        raise ValueError(f"Unknown dataset: {name}. Choose from {', '.join(DATASETS)}")
    table, info = CACHE / f"{name}.pkl", CACHE / f"{name}_meta.json"
    if not (table.exists() and info.exists()):
        raise FileNotFoundError(f"{name} is not cached in {CACHE}. Run: python prepare_data.py")
    meta = json.loads(info.read_text(encoding="utf-8"))
    frame = pd.read_pickle(table)
    _check(name, frame, meta)
    for col in frame.columns:
        if col != meta["target"] and (isinstance(frame[col].dtype, pd.CategoricalDtype) or frame[col].dtype == object):
            frame[col] = frame[col].astype("string")
    y = pd.to_numeric(frame.pop(meta["target"]), errors="raise").to_numpy(dtype=float)
    if not np.isfinite(y).all():
        raise ValueError(f"{name}: non-finite target")
    meta = dict(meta, categorical=[c for c in meta.get("categorical", []) if c in frame.columns])
    return frame, y, meta


def partition(n):
    """Fixed 50/10/10/30 split of n rows."""
    remaining, test = train_test_split(np.arange(n), test_size=.3, random_state=20261024)
    fitting_tuning, unused = train_test_split(remaining, test_size=1 / 7, random_state=20261025)
    fitting, tuning = train_test_split(fitting_tuning, test_size=1 / 6, random_state=20261026)
    parts = {"fitting": fitting, "tuning": tuning, "unused": unused, "test": test}
    if len(np.unique(np.concatenate(list(parts.values())))) != n:
        raise AssertionError("Partition overlap")
    return parts


def inner_split(n, fit_cap, split):
    """Resplit the outer fitting half. The other half of the data is never used."""
    pool = np.random.default_rng(split).permutation(partition(n)["fitting"])
    parts = {k: pool[v] for k, v in partition(len(pool)).items()}
    fit = parts["fitting"]
    if fit_cap and len(fit) > fit_cap:
        fit = np.sort(np.random.default_rng(split).choice(fit, fit_cap, replace=False))
    return fit, parts["tuning"], parts["test"]
