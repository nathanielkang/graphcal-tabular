"""Run the benchmark comparison. Finished jobs are reused when a run is resumed."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits


from resishrink.baselines import (
    CS_SYMMETRIZE, cs_correct_predict, fit_gp, gbm_residual_predict, quinlan_predict,
    resmem_residual, resmem_sigma_base, select_by_tuning,
)
from resishrink.correction import MethodError, exact_l1_alpha, mlp_predict_and_hidden, resishrink_correct, require_finite
from resishrink.data import DATASETS, SPLITS, inner_split, load_dataset, partition
from resishrink.evaluation import region_mae, sparse_regions
from resishrink.imbalance import cems_reference, smogn_reference, smoter
from resishrink.model import LEARNING_RATES, fit_mlp
from resishrink.preprocessing import TrainingEncoder
from resishrink.tabular import (
    TabularPrep, categorical_columns, fit_extratrees, make_tabpfn, onehot_numeric_matrix,
    tabpfn_predict_median, try_import_catboost, try_import_pytabkit,
)

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "resishrink"
FIT_CAP = 800
EPOCHS = 200

CORRECTION = ("vanilla", "resishrink", "quinlan", "resmem", "gp_resid", "gbm_resid", "cs_correct")
IMBALANCE = ("smoter", "smogn", "lds", "balanced_mse", "conr", "prime", "cems")
CONTROLS = ("resishrink_euclid", "resishrink_full", "resishrink_mean", "quinlan_shrunk", "resmem_shrunk", "shift")
TABULAR = ("catboost", "extratrees", "gp", "realmlp", "tabm", "tabpfn")
GROUPS = {"correction": CORRECTION, "imbalance": IMBALANCE, "controls": CONTROLS, "tabular": TABULAR}
KNOWN = CORRECTION + IMBALANCE + CONTROLS + TABULAR


def expand_methods(names):
    """Accept method names and group names, keeping order and dropping repeats."""
    out = []
    for name in names:
        for m in GROUPS.get(name, (name,)):
            if m not in out:
                out.append(m)
    return out


def validate_methods(methods):
    unknown = [m for m in methods if m not in KNOWN]
    if unknown:
        raise ValueError(f"Unknown method(s): {unknown}")
    if len(set(methods)) != len(methods):
        raise ValueError("Duplicate methods")


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".writing")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def finite_or_raise(name, value):
    if value is None or not np.isfinite(value):
        raise MethodError(f"{name} is non-finite")
    return float(value)


def job_id(dataset, split, seed):
    return f"{dataset}_split{split}_seed{seed}"



def fit_shared(xf, yf, xt, yt, seed, method="vanilla"):
    """Train the shared network under both configurations and keep the better one."""
    objective = method if method in ("lds", "balanced_mse", "conr", "prime") else "mae"
    shared = None
    if method == "smoter":
        shared = smoter(xf, yf, seed)[:2]
    elif method == "smogn":
        shared = smogn_reference(xf, yf, seed, preserve_real=True)[:2]
    best = None
    for cfg in range(len(LEARNING_RATES)):
        ax, ay = shared if shared is not None else (xf, yf)
        if method == "cems":
            ax, ay = cems_reference(xf, yf, seed, cfg)[:2]
        model = fit_mlp(ax, ay, xt, yt, seed=seed, objective=objective,
                        configuration=cfg, max_epochs=EPOCHS, epoch_size=len(yf))
        score = float(np.mean(np.abs(model.predict(xt) - yt)))
        if best is None or score < best[2]:
            best = (model, cfg, score)
    return best


def run_job(job):
    dataset, split, seed, methods, ckpt_dir, pred_dir = job
    validate_methods(methods)
    torch.set_num_threads(1)
    ident = {
        "dataset": dataset, "split": int(split), "seed": int(seed),
        "methods": list(methods), "fit_cap": FIT_CAP, "epochs": EPOCHS,
    }
    ckpt = Path(ckpt_dir) / f"{job_id(dataset, split, seed)}.json"
    pred_path = Path(pred_dir) / f"{job_id(dataset, split, seed)}.npz"
    if ckpt.exists() and pred_path.exists():
        saved = json.loads(ckpt.read_text(encoding="utf-8"))
        if saved["job"] != ident:
            raise ValueError(f"{ckpt} was produced with a different job")
        return saved

    t0 = perf_counter()
    with threadpool_limits(1):
        frame, y, meta = load_dataset(dataset)
        fit, tune, test = inner_split(len(y), FIT_CAP, split)
        pool = partition(len(y))["fitting"]
        if not np.isin(np.concatenate([fit, tune, test]), pool).all():
            raise RuntimeError("Inner split left the outer fitting pool")
        enc = TrainingEncoder(meta["categorical"])
        xf = np.asarray(enc.fit_transform(frame.iloc[fit], y[fit]), dtype=float)
        xt = np.asarray(enc.transform(frame.iloc[tune]), dtype=float)
        xe = np.asarray(enc.transform(frame.iloc[test]), dtype=float)
        yf, yt, ye = y[fit], y[tune], y[test]
        sparse, n_sparse_fit = sparse_regions(xf, yf, xe, ye)
        counts = {
            "n_fit": int(len(fit)), "n_tune": int(len(tune)), "n_test": int(len(test)),
            "n_sparse_fit": n_sparse_fit,
            "n_sparse_test": int(sparse.sum()), "n_dense_test": int((~sparse).sum()),
        }
        setup = perf_counter() - t0
        base = {"dataset": dataset, "split": int(split), "seed": int(seed)}
        rows = []
        preds = {"ye": np.asarray(ye, dtype=np.float64), "sparse": np.asarray(sparse, dtype=bool)}

        t_van = perf_counter()
        vanilla, van_cfg, van_tune = fit_shared(xf, yf, xt, yt, seed)
        van_seconds = perf_counter() - t_van
        pf, zf, xs_f = mlp_predict_and_hidden(vanilla, xf)
        pt, _, xs_t = mlp_predict_and_hidden(vanilla, xt)
        pe, _, xs_e = mlp_predict_and_hidden(vanilla, xe)
        residual = yf - pf

        cat_cols = categorical_columns(frame, meta.get("categorical", []))
        prep = TabularPrep(cat_cols).fit(frame.iloc[fit])
        raw_f = frame.iloc[fit]
        raw_t = frame.iloc[tune]
        raw_e = frame.iloc[test]

        quinlan_choice = None
        resmem_choice = None

        def record(method, pred, chosen, tuning_mae, seconds, extra=None):
            ev = region_mae(ye, require_finite(method, pred), sparse)
            row = {
                **base, "method": method, "chosen_setting": chosen,
                "tuning_mae": finite_or_raise("tuning_mae", tuning_mae),
                **ev, **counts, "seconds": round(float(seconds), 3),
            }
            if extra:
                row.update(extra)
            rows.append(row)
            preds[method] = np.asarray(pred, dtype=np.float64)

        if "vanilla" in methods:
            record("vanilla", pe, f"cfg{van_cfg}", van_tune, van_seconds, {"cfg": van_cfg})

        if "resishrink" in methods:
            t1 = perf_counter()
            pred, info = resishrink_correct(vanilla, xf, yf, xe, euclid=False)
            pt_r, _ = resishrink_correct(vanilla, xf, yf, xt, euclid=False)
            tune_mae = float(np.mean(np.abs(pt_r - yt)))
            record("resishrink", pred, "fixed", tune_mae, perf_counter() - t1, {"alpha": info["alpha"], "k": info["k"]})

        if "resishrink_euclid" in methods:
            t1 = perf_counter()
            pred, info = resishrink_correct(vanilla, xf, yf, xe, euclid=True)
            pt_r, _ = resishrink_correct(vanilla, xf, yf, xt, euclid=True)
            tune_mae = float(np.mean(np.abs(pt_r - yt)))
            record("resishrink_euclid", pred, "g=1", tune_mae, perf_counter() - t1, {"alpha": info["alpha"], "k": info["k"]})

        if "resishrink_full" in methods:
            t1 = perf_counter()
            pred, info = resishrink_correct(vanilla, xf, yf, xe, alpha_fixed=1.0)
            pt_r, _ = resishrink_correct(vanilla, xf, yf, xt, alpha_fixed=1.0)
            tune_mae = float(np.mean(np.abs(pt_r - yt)))
            record("resishrink_full", pred, "alpha=1", tune_mae, perf_counter() - t1, {"alpha": info["alpha"], "k": info["k"]})

        if "resishrink_mean" in methods:
            t1 = perf_counter()
            pred, info = resishrink_correct(vanilla, xf, yf, xe, estimator="mean")
            pt_r, _ = resishrink_correct(vanilla, xf, yf, xt, estimator="mean")
            tune_mae = float(np.mean(np.abs(pt_r - yt)))
            record("resishrink_mean", pred, "weighted_mean", tune_mae, perf_counter() - t1, {"alpha": info["alpha"], "k": info["k"]})

        if "quinlan" in methods or "quinlan_shrunk" in methods:
            t1 = perf_counter()
            cands = []
            for k in (3, 9):
                p_tune = quinlan_predict(xs_f, yf, pf, xs_t, pt, k, leave_self=False)
                p_test = quinlan_predict(xs_f, yf, pf, xs_e, pe, k, leave_self=False)
                cands.append({
                    "k": k,
                    "tuning_mae": float(np.mean(np.abs(p_tune - yt))),
                    "pred_tune": p_tune,
                    "pred_test": require_finite("quinlan", p_test),
                })
            quinlan_choice = select_by_tuning(cands)
            if "quinlan" in methods:
                record(
                    "quinlan", quinlan_choice["pred_test"], f"k={quinlan_choice['k']}",
                    quinlan_choice["tuning_mae"], perf_counter() - t1,
                )

        if "resmem" in methods or "resmem_shrunk" in methods:
            t1 = perf_counter()
            _, z_t, _ = mlp_predict_and_hidden(vanilla, xt)
            _, z_e, _ = mlp_predict_and_hidden(vanilla, xe)
            sigma0 = resmem_sigma_base(zf)
            cands = []
            for k in (10, 50):
                for mult in (0.25, 1.0):
                    sigma = mult * sigma0
                    r_tune = resmem_residual(zf, residual, z_t, k, sigma, leave_self=False)
                    r_test = resmem_residual(zf, residual, z_e, k, sigma, leave_self=False)
                    p_tune = pt + r_tune
                    p_test = pe + r_test
                    cands.append({
                        "k": k, "sigma_mult": mult, "sigma": sigma,
                        "tuning_mae": float(np.mean(np.abs(p_tune - yt))),
                        "pred_tune": p_tune,
                        "pred_test": require_finite("resmem", p_test),
                    })
            resmem_choice = select_by_tuning(cands)
            if "resmem" in methods:
                record(
                    "resmem", resmem_choice["pred_test"],
                    f"k={resmem_choice['k']},sigma_mult={resmem_choice['sigma_mult']}",
                    resmem_choice["tuning_mae"], perf_counter() - t1,
                )

        if "quinlan_shrunk" in methods:
            if quinlan_choice is None:
                raise MethodError("quinlan_shrunk needs quinlan selection")
            t1 = perf_counter()
            k = quinlan_choice["k"]
            loo = quinlan_predict(xs_f, yf, pf, xs_f, pf, k, leave_self=True)
            alpha = exact_l1_alpha(residual, loo - pf)
            pred = pe + alpha * (quinlan_choice["pred_test"] - pe)
            p_tune = pt + alpha * (quinlan_choice["pred_tune"] - pt)
            record(
                "quinlan_shrunk", require_finite("quinlan_shrunk", pred),
                f"k={k},alpha={alpha:.6g}", float(np.mean(np.abs(p_tune - yt))),
                perf_counter() - t1, {"alpha": alpha},
            )

        if "resmem_shrunk" in methods:
            if resmem_choice is None:
                raise MethodError("resmem_shrunk needs resmem selection")
            t1 = perf_counter()
            _, z_t, _ = mlp_predict_and_hidden(vanilla, xt)
            _, z_e, _ = mlp_predict_and_hidden(vanilla, xe)
            loo = resmem_residual(
                zf, residual, zf, resmem_choice["k"], resmem_choice["sigma"], leave_self=True,
            )
            alpha = exact_l1_alpha(residual, loo)
            pred = pe + alpha * (resmem_choice["pred_test"] - pe)
            p_tune = pt + alpha * (resmem_choice["pred_tune"] - pt)
            record(
                "resmem_shrunk", require_finite("resmem_shrunk", pred),
                f"k={resmem_choice['k']},sigma_mult={resmem_choice['sigma_mult']},alpha={alpha:.6g}",
                float(np.mean(np.abs(p_tune - yt))), perf_counter() - t1, {"alpha": alpha},
            )

        if "gp_resid" in methods:
            t1 = perf_counter()
            cands = []
            for ard in (False, True):
                gp = fit_gp(xs_f, residual, ard=ard, seed=seed)
                r_tune = require_finite("gp_resid_tune", gp.predict(xs_t))
                r_test = require_finite("gp_resid_test", gp.predict(xs_e))
                p_tune = pt + r_tune
                cands.append({
                    "ard": ard,
                    "tuning_mae": float(np.mean(np.abs(p_tune - yt))),
                    "pred_test": require_finite("gp_resid", pe + r_test),
                })
            chosen = select_by_tuning(cands)
            record(
                "gp_resid", chosen["pred_test"],
                "ard" if chosen["ard"] else "isotropic",
                chosen["tuning_mae"], perf_counter() - t1,
            )

        if "gbm_resid" in methods:
            t1 = perf_counter()
            cands = []
            for leaves in (7, 31):
                pred, n_iter, tune_mae = gbm_residual_predict(
                    xf, residual, xt, yt, pt, xe, pe, leaves, seed,
                )
                cands.append({
                    "max_leaf_nodes": leaves, "n_iter": n_iter,
                    "tuning_mae": tune_mae, "pred_test": pred,
                })
            chosen = select_by_tuning(cands)
            record(
                "gbm_resid", chosen["pred_test"],
                f"max_leaf_nodes={chosen['max_leaf_nodes']},iter={chosen['n_iter']}",
                chosen["tuning_mae"], perf_counter() - t1,
            )

        if "cs_correct" in methods:
            t1 = perf_counter()
            cands = []
            for scale in (0.5, 1.0, 2.0):
                p_tune = cs_correct_predict(xs_f, residual, xs_t, pt, scale)
                p_test = cs_correct_predict(xs_f, residual, xs_e, pe, scale)
                cands.append({
                    "s": scale,
                    "tuning_mae": float(np.mean(np.abs(p_tune - yt))),
                    "pred_test": p_test,
                })
            chosen = select_by_tuning(cands)
            record(
                "cs_correct", chosen["pred_test"],
                f"s={chosen['s']},symmetrize={CS_SYMMETRIZE}",
                chosen["tuning_mae"], perf_counter() - t1,
            )

        if "shift" in methods:
            t1 = perf_counter()
            delta = float(np.median(yt - pt))
            pred = pe + delta
            p_tune = pt + delta
            record(
                "shift", require_finite("shift", pred), f"median_tune_resid={delta:.6g}",
                float(np.mean(np.abs(p_tune - yt))), perf_counter() - t1,
            )

        for method in IMBALANCE:
            if method in methods:
                t1 = perf_counter()
                model, cfg, tune_mae = fit_shared(xf, yf, xt, yt, seed, method)
                record(method, model.predict(xe), f"cfg{cfg}", tune_mae, perf_counter() - t1)

        tabular_python = os.environ.get("TABULAR_PYTHON")
        remote_tabular = [m for m in ("catboost", "realmlp", "tabm", "tabpfn") if m in methods]
        if remote_tabular and tabular_python:
            t1 = perf_counter()
            kinds = []
            cols = list(frame.columns)
            cat_set = set(cat_cols)
            for col in cols:
                kinds.append("cat" if col in cat_set else "num")
            with tempfile.TemporaryDirectory() as tmp:
                payload = Path(tmp) / "payload.npz"
                outp = Path(tmp) / "out.npz"
                arrays = {
                    "meta_json": np.array(json.dumps({
                        "columns": cols, "kinds": kinds, "categorical": list(meta.get("categorical", [])),
                    })),
                    "y_fit": np.asarray(yf, dtype=np.float64),
                    "y_tune": np.asarray(yt, dtype=np.float64),
                    "y_test": np.asarray(ye, dtype=np.float64),
                }
                for split_name, idx in (("fit", fit), ("tune", tune), ("test", test)):
                    block = frame.iloc[idx]
                    values = []
                    for col, kind in zip(cols, kinds):
                        if kind == "cat":
                            values.append(block[col].astype("string").fillna("<missing>").astype(str).to_numpy())
                        else:
                            values.append(pd.to_numeric(block[col], errors="coerce").to_numpy(dtype=float))
                    arrays[f"{split_name}_values"] = np.column_stack(values).astype(object)
                np.savez_compressed(payload, **arrays)
                cmd = [
                    tabular_python, str(PACKAGE / "tabular_worker.py"),
                    "--payload", str(payload), "--out", str(outp),
                    "--seed", str(seed), "--methods", *remote_tabular,
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    raise MethodError(f"tabular worker failed:\n{proc.stdout}\n{proc.stderr}")
                blob = np.load(outp, allow_pickle=True)
                meta_tab = json.loads(str(blob["meta_json"]))
                elapsed = perf_counter() - t1
                share = elapsed / max(len(remote_tabular), 1)
                for method in remote_tabular:
                    info = meta_tab[method]
                    record(method, blob[f"pred_{method}"], info["chosen"], info["tuning_mae"], share)
        else:
            native_f = prep.transform_native(raw_f)
            native_t = prep.transform_native(raw_t)
            native_e = prep.transform_native(raw_e)
            cat_names = prep.cat_feature_names()

            if "catboost" in methods:
                t1 = perf_counter()
                CatBoostRegressor = try_import_catboost()
                cands = []
                for depth in (4, 6):
                    model = CatBoostRegressor(
                        loss_function="MAE",
                        iterations=2000,
                        depth=depth,
                        random_seed=seed,
                        od_type="Iter",
                        od_wait=100,
                        thread_count=1,
                        verbose=False,
                        allow_writing_files=False,
                    )
                    fit_kw = {"eval_set": (native_t, yt), "use_best_model": True}
                    if cat_names:
                        fit_kw["cat_features"] = cat_names
                    model.fit(native_f, yf, **fit_kw)
                    p_tune = require_finite("catboost_tune", model.predict(native_t))
                    p_test = require_finite("catboost", model.predict(native_e))
                    cands.append({
                        "depth": depth,
                        "tuning_mae": float(np.mean(np.abs(p_tune - yt))),
                        "pred_test": p_test,
                    })
                chosen = select_by_tuning(cands)
                record("catboost", chosen["pred_test"], f"depth={chosen['depth']}", chosen["tuning_mae"], perf_counter() - t1)

            if "realmlp" in methods or "tabm" in methods:
                RealMLP_TD_Regressor, TabM_D_Regressor = try_import_pytabkit()
                for method, cls in (("realmlp", RealMLP_TD_Regressor), ("tabm", TabM_D_Regressor)):
                    if method not in methods:
                        continue
                    t1 = perf_counter()
                    model = cls(val_metric_name="mae", random_state=seed, device="cpu", n_threads=1)
                    x_fit = native_f.copy()
                    x_tune = native_t.copy()
                    x_test = native_e.copy()
                    for col in cat_names:
                        x_fit[col] = x_fit[col].astype("category")
                        x_tune[col] = x_tune[col].astype("category")
                        x_test[col] = x_test[col].astype("category")
                    model.fit(x_fit, yf, X_val=x_tune, y_val=yt)
                    p_tune = require_finite(f"{method}_tune", model.predict(x_tune))
                    p_test = require_finite(method, model.predict(x_test))
                    record(method, p_test, "defaults", float(np.mean(np.abs(p_tune - yt))), perf_counter() - t1)

            if "tabpfn" in methods:
                t1 = perf_counter()
                model, info = make_tabpfn(seed)
                x_fit = native_f.copy()
                x_tune = native_t.copy()
                x_test = native_e.copy()
                fitted = False
                last_err = None
                try:
                    model.fit(x_fit, yf)
                    fitted = True
                except Exception as exc:
                    last_err = exc
                    try:
                        model.fit(x_fit.to_numpy(), yf)
                        fitted = True
                    except Exception as exc2:
                        last_err = exc2
                if not fitted:
                    raise MethodError(f"tabpfn fit failed: {last_err}")
                try:
                    p_tune = tabpfn_predict_median(model, x_tune)
                    p_test = tabpfn_predict_median(model, x_test)
                except Exception:
                    p_tune = tabpfn_predict_median(model, x_tune.to_numpy())
                    p_test = tabpfn_predict_median(model, x_test.to_numpy())
                record(
                    "tabpfn", p_test, f"v2,{info.get('source')}",
                    float(np.mean(np.abs(p_tune - yt))), perf_counter() - t1,
                )

        if "extratrees" in methods:
            t1 = perf_counter()
            mats = onehot_numeric_matrix(prep, [raw_f, raw_t, raw_e], standardize_numeric=False)
            cands = []
            for mf in (1.0, 0.33):
                model = fit_extratrees(mats[0], yf, mf, seed)
                p_tune = require_finite("extratrees_tune", model.predict(mats[1]))
                p_test = require_finite("extratrees", model.predict(mats[2]))
                cands.append({
                    "max_features": mf,
                    "tuning_mae": float(np.mean(np.abs(p_tune - yt))),
                    "pred_test": p_test,
                })
            chosen = select_by_tuning(cands)
            record(
                "extratrees", chosen["pred_test"], f"max_features={chosen['max_features']}",
                chosen["tuning_mae"], perf_counter() - t1,
            )

        if "gp" in methods:
            t1 = perf_counter()
            mats = onehot_numeric_matrix(prep, [raw_f, raw_t, raw_e], standardize_numeric=True)
            y_mean = float(np.mean(yf))
            y_scale = max(float(np.std(yf)), 1e-8)
            y_std = (yf - y_mean) / y_scale
            cands = []
            for ard in (False, True):
                gp = fit_gp(mats[0], y_std, ard=ard, seed=seed)
                p_tune = require_finite("gp_tune", gp.predict(mats[1]) * y_scale + y_mean)
                p_test = require_finite("gp", gp.predict(mats[2]) * y_scale + y_mean)
                cands.append({
                    "ard": ard,
                    "tuning_mae": float(np.mean(np.abs(p_tune - yt))),
                    "pred_test": p_test,
                })
            chosen = select_by_tuning(cands)
            record("gp", chosen["pred_test"], "ard" if chosen["ard"] else "isotropic", chosen["tuning_mae"], perf_counter() - t1)

        missing = [m for m in methods if m not in {r["method"] for r in rows}]
        if missing:
            raise MethodError(f"methods produced no rows: {missing}")

    payload = {
        "job": ident,
        "setup_seconds": round(setup, 3),
        "seconds": round(perf_counter() - t0, 3),
        "rows": rows,
    }
    Path(pred_dir).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_path, **preds)
    atomic_json(ckpt, payload)
    return payload


def safe_job(job):
    try:
        return run_job(job), None
    except Exception:
        return None, {"job": job_id(*job[:3]), "traceback": traceback.format_exc()}


def package_versions():
    import sklearn
    import scipy
    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "scipy": scipy.__version__,
    }
    from importlib import metadata
    for name in ("catboost", "pytabkit", "tabpfn"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def run(spec, outdir, workers):
    validate_methods(spec["methods"])
    for name in spec["datasets"]:
        load_dataset(name)
    outdir = Path(outdir)
    ckpt_dir = outdir / "jobs"
    pred_dir = outdir / "preds"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    sources = [ROOT / "run_experiments.py", *sorted(PACKAGE.glob("*.py"))]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    manifest = outdir / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text(encoding="utf-8"))
        if old["design"] != spec or old["sha256"] != hashes:
            raise SystemExit(f"{outdir} holds a run with a different design or code")
    else:
        atomic_json(manifest, {
            "design": spec, "sha256": hashes, "workers": workers,
            "versions": package_versions(),
        })

    jobs = [
        (n, s, seed, tuple(spec["methods"]), str(ckpt_dir), str(pred_dir))
        for n in spec["datasets"] for s in spec["splits"] for seed in spec["seeds"]
    ]
    t0, done, failed = perf_counter(), [], []

    def status(state, last=None):
        atomic_json(outdir / "status.json", {
            "state": state, "completed": len(done), "total": len(jobs),
            "pct": round(100.0 * len(done) / max(len(jobs), 1), 1),
            "failed": [f["job"] for f in failed],
            "elapsed_sec": round(perf_counter() - t0, 1), "last": last,
        })

    status("running")
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as ex:
        for fut in as_completed([ex.submit(safe_job, j) for j in jobs]):
            res, err = fut.result()
            if err:
                failed.append(err)
                atomic_json(outdir / "failures.json", failed)
                print(f"FAILED {err['job']}\n{err['traceback']}", flush=True)
                status("running", err["job"])
                continue
            done.append(res)
            j = res["job"]
            last = job_id(j["dataset"], j["split"], j["seed"])
            status("running", last)
            print(f"[{len(done)}/{len(jobs)} {perf_counter() - t0:.0f}s] {last} ({res['seconds']}s)", flush=True)

    rows = [r for res in done for r in res["rows"]]
    if rows:
        pd.DataFrame(rows).sort_values(["dataset", "split", "seed", "method"]).to_csv(
            outdir / "ledger.csv", index=False,
        )
    state = "incomplete" if failed else "complete"
    status(state)
    atomic_json(outdir / "summary.json", {
        "state": state, "jobs": len(jobs), "completed": len(done),
        "failed": [f["job"] for f in failed], "rows": len(rows),
        "wall_seconds": round(perf_counter() - t0, 1),
        "cpu_job_seconds": round(sum(r["seconds"] for r in done), 1),
        "job_seconds": {job_id(r["job"]["dataset"], r["job"]["split"], r["job"]["seed"]): r["seconds"] for r in done},
        "seeds": spec["seeds"],
    })
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", type=Path, default=Path("results/main"))
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--splits", nargs="+", type=int, default=list(SPLITS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[11])
    ap.add_argument("--methods", nargs="+", default=["correction", "imbalance", "controls"],
                    help="method names or groups: " + ", ".join(GROUPS))
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = ap.parse_args()
    spec = {"datasets": a.datasets, "splits": a.splits, "seeds": a.seeds, "methods": expand_methods(a.methods)}
    validate_methods(spec["methods"])
    sys.exit(run(spec, a.outdir, a.workers))


if __name__ == "__main__":
    main()
