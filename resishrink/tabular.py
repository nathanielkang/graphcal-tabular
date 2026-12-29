"""Preprocessing and constructors for standalone tabular regressors."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .correction import MethodError, require_finite


def categorical_columns(frame: pd.DataFrame, meta_categorical) -> list[str]:
    listed = set(meta_categorical or [])
    cols = []
    for col in frame.columns:
        if col in listed or not pd.api.types.is_numeric_dtype(frame[col]):
            cols.append(col)
    return cols



class TabularPrep:
    def __init__(self, cat_cols):
        self.cat_cols = list(cat_cols)
        self.num_cols = None
        self.medians = {}
        self.categories = {}
        self.safe_map = None

    def fit(self, frame: pd.DataFrame):
        self.safe_map = {col: f"c{i}" for i, col in enumerate(frame.columns)}
        self.num_cols = [c for c in frame.columns if c not in self.cat_cols]
        for col in self.num_cols:
            values = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(values)
            self.medians[col] = float(np.median(values[valid])) if valid.any() else 0.0
        for col in self.cat_cols:
            values = frame[col].astype("string").fillna("<missing>")
            self.categories[col] = set(values.tolist())
        return self

    def transform_native(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=frame.index)
        for col in frame.columns:
            name = self.safe_map[col]
            if col in self.cat_cols:
                values = frame[col].astype("string").fillna("<missing>")
                known = self.categories[col]
                mapped = values.where(values.isin(known), "<unseen>")
                out[name] = mapped.astype(str)
            else:
                values = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)
                out[name] = np.where(np.isfinite(values), values, self.medians[col])
        return out

    def cat_feature_names(self):
        return [self.safe_map[c] for c in self.cat_cols]


def onehot_numeric_matrix(prep: TabularPrep, frames, *, standardize_numeric: bool):
    native = [prep.transform_native(fr) for fr in frames]
    cat_names = prep.cat_feature_names()
    num_names = [prep.safe_map[c] for c in prep.num_cols]
    encoder = None
    scaler = None
    blocks_fit = []
    if num_names:
        num_fit = native[0][num_names].to_numpy(dtype=float)
        if standardize_numeric:
            scaler = StandardScaler().fit(num_fit)
            num_fit = scaler.transform(num_fit)
        blocks_fit.append(num_fit)
    if cat_names:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)
        blocks_fit.append(encoder.fit_transform(native[0][cat_names]))
    if not blocks_fit:
        raise MethodError("tabular matrix has no columns")
    mats = [np.hstack(blocks_fit)]
    for tab in native[1:]:
        parts = []
        if num_names:
            num = tab[num_names].to_numpy(dtype=float)
            if scaler is not None:
                num = scaler.transform(num)
            parts.append(num)
        if cat_names:
            parts.append(encoder.transform(tab[cat_names]))
        mats.append(np.hstack(parts))
    return mats


def fit_extratrees(x, y, max_features, seed):
    model = ExtraTreesRegressor(
        n_estimators=500,
        max_features=max_features,
        random_state=seed,
        n_jobs=1,
    )
    model.fit(x, y)
    return model


def try_import_catboost():
    try:
        from catboost import CatBoostRegressor
        return CatBoostRegressor
    except Exception as exc:
        raise MethodError(f"catboost import failed: {exc}") from exc


def try_import_pytabkit():
    try:
        from pytabkit import RealMLP_TD_Regressor, TabM_D_Regressor
        return RealMLP_TD_Regressor, TabM_D_Regressor
    except Exception as exc:
        raise MethodError(f"pytabkit import failed: {exc}") from exc


def tabpfn_status():
    info = {"available": False, "source": None, "detail": None, "version": None}
    try:
        import tabpfn
        info["version"] = getattr(tabpfn, "__version__", "unknown")
        from tabpfn import TabPFNRegressor
        model_version = None
        try:
            from tabpfn.constants import ModelVersion
            model_version = getattr(ModelVersion, "V2", None)
        except Exception as exc:
            info["detail"] = f"ModelVersion import: {exc}"
        ctor_errors = []
        model = None
        if model_version is not None:
            for kwargs in (
                {"model_version": model_version},
            ):
                try:
                    if hasattr(TabPFNRegressor, "create_default_for_version"):
                        model = TabPFNRegressor.create_default_for_version(model_version)
                    else:
                        model = TabPFNRegressor(**kwargs)
                    break
                except Exception as exc:
                    ctor_errors.append(str(exc))
        if model is None:
            try:
                model = TabPFNRegressor()
                ctor_errors.append("constructed default TabPFNRegressor")
            except Exception as exc:
                ctor_errors.append(str(exc))
        if model is None:
            info["detail"] = "; ".join(ctor_errors) or "no constructor"
            return info, None
        info["available"] = True
        info["source"] = "tabpfn"
        info["detail"] = "constructed without interactive login in this process"
        info["model_version_v2"] = model_version is not None
        return info, TabPFNRegressor
    except Exception as exc:
        info["detail"] = f"tabpfn import failed: {exc}"
    try:
        from pytabkit import TabPFN_Regressor  # type: ignore
        info["available"] = True
        info["source"] = "pytabkit.TabPFN_Regressor"
        info["detail"] = "pytabkit wrapper imported"
        return info, TabPFN_Regressor
    except Exception as exc:
        info["detail"] = (info.get("detail") or "") + f"; pytabkit TabPFN wrapper: {exc}"
        return info, None


def make_tabpfn(seed: int):
    info, cls = tabpfn_status()
    if not info["available"] or cls is None:
        raise MethodError(f"tabpfn unavailable: {info}")
    if info["source"] != "tabpfn":
        raise MethodError("tabpfn must use the tabpfn package v2 constructor")
    from tabpfn.constants import ModelVersion
    if not hasattr(cls, "create_default_for_version") or not hasattr(ModelVersion, "V2"):
        raise MethodError("TabPFN v2 constructor is unavailable")
    model = cls.create_default_for_version(ModelVersion.V2)
    if hasattr(model, "random_state"):
        model.random_state = seed
    info["constructor"] = "create_default_for_version(ModelVersion.V2)"
    return model, info


def tabpfn_predict_median(model, x):
    pred = model.predict(x)
    if isinstance(pred, tuple):
        pred = pred[0]
    arr = np.asarray(pred, dtype=np.float64)
    if arr.ndim == 2:
        arr = np.median(arr, axis=1)
    return require_finite("tabpfn", arr)
