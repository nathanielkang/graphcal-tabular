"""Fit standalone tabular models in a dedicated interpreter and write predictions."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from resishrink.baselines import select_by_tuning  # noqa: E402
from resishrink.correction import MethodError, require_finite  # noqa: E402
from resishrink.tabular import (  # noqa: E402
    TabularPrep,
    categorical_columns,
    make_tabpfn,
    tabpfn_predict_median,
    try_import_catboost,
    try_import_pytabkit,
)


def load_frames(path):
    blob = np.load(path, allow_pickle=True)
    meta = json.loads(str(blob["meta_json"]))
    frames = {}
    for split in ("fit", "tune", "test"):
        frames[split] = pd.DataFrame(blob[f"{split}_values"], columns=meta["columns"])
        for col, kind in zip(meta["columns"], meta["kinds"]):
            if kind == "cat":
                frames[split][col] = frames[split][col].astype("string")
            else:
                frames[split][col] = pd.to_numeric(frames[split][col], errors="coerce")
    y = {split: np.asarray(blob[f"y_{split}"], dtype=np.float64) for split in ("fit", "tune", "test")}
    return meta, frames, y


def run(payload_path, out_path, methods, seed):
    meta, frames, y = load_frames(payload_path)
    cat_cols = categorical_columns(frames["fit"], meta.get("categorical", []))
    prep = TabularPrep(cat_cols).fit(frames["fit"])
    native = {k: prep.transform_native(frames[k]) for k in frames}
    cat_names = prep.cat_feature_names()
    rows = {}

    if "catboost" in methods:
        CatBoostRegressor = try_import_catboost()
        cands = []
        for depth in (4, 6):
            model = CatBoostRegressor(
                loss_function="MAE", iterations=2000, depth=depth, random_seed=seed,
                od_type="Iter", od_wait=100, thread_count=1, verbose=False, allow_writing_files=False,
            )
            fit_kw = {"eval_set": (native["tune"], y["tune"]), "use_best_model": True}
            if cat_names:
                fit_kw["cat_features"] = cat_names
            model.fit(native["fit"], y["fit"], **fit_kw)
            p_tune = require_finite("catboost_tune", model.predict(native["tune"]))
            p_test = require_finite("catboost", model.predict(native["test"]))
            cands.append({"depth": depth, "tuning_mae": float(np.mean(np.abs(p_tune - y["tune"]))), "pred_test": p_test})
        chosen = select_by_tuning(cands)
        rows["catboost"] = {"pred": chosen["pred_test"], "chosen": f"depth={chosen['depth']}", "tuning_mae": chosen["tuning_mae"]}

    if "realmlp" in methods or "tabm" in methods:
        RealMLP_TD_Regressor, TabM_D_Regressor = try_import_pytabkit()
        for method, cls in (("realmlp", RealMLP_TD_Regressor), ("tabm", TabM_D_Regressor)):
            if method not in methods:
                continue
            model = cls(val_metric_name="mae", random_state=seed, device="cpu", n_threads=1)
            xs = {k: native[k].copy() for k in native}
            for col in cat_names:
                for split in xs:
                    xs[split][col] = xs[split][col].astype("category")
            model.fit(xs["fit"], y["fit"], X_val=xs["tune"], y_val=y["tune"])
            p_tune = require_finite(f"{method}_tune", model.predict(xs["tune"]))
            p_test = require_finite(method, model.predict(xs["test"]))
            rows[method] = {"pred": p_test, "chosen": "defaults", "tuning_mae": float(np.mean(np.abs(p_tune - y["tune"])))}

    if "tabpfn" in methods:
        model, info = make_tabpfn(seed)
        arrays = {k: native[k].copy() for k in native}
        for col in cat_names:
            for split in arrays:
                arrays[split][col] = arrays[split][col].astype("category")
        last_err = None
        fitted = False
        try:
            model.fit(arrays["fit"], y["fit"])
            fitted = True
        except Exception as exc:
            last_err = exc
            try:
                model.fit(arrays["fit"].to_numpy(), y["fit"])
                fitted = True
            except Exception as exc2:
                last_err = exc2
        if not fitted:
            raise MethodError(f"tabpfn fit failed: {last_err}")
        try:
            p_tune = tabpfn_predict_median(model, arrays["tune"])
            p_test = tabpfn_predict_median(model, arrays["test"])
        except Exception:
            p_tune = tabpfn_predict_median(model, arrays["tune"].to_numpy())
            p_test = tabpfn_predict_median(model, arrays["test"].to_numpy())
        rows["tabpfn"] = {
            "pred": p_test,
            "chosen": f"v2,{info.get('source')}",
            "tuning_mae": float(np.mean(np.abs(p_tune - y["tune"]))),
        }

    missing = [m for m in methods if m not in rows]
    if missing:
        raise MethodError(f"tabular worker missing {missing}")
    np.savez_compressed(
        out_path,
        **{f"pred_{k}": v["pred"] for k, v in rows.items()},
        meta_json=json.dumps({k: {"chosen": v["chosen"], "tuning_mae": v["tuning_mae"]} for k, v in rows.items()}),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--payload", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    run(a.payload, a.out, a.methods, a.seed)


if __name__ == "__main__":
    main()
