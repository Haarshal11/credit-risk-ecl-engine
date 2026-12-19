"""Modular WoE/IV feature binning and PD model wrappers for Phase 2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

NON_FEATURE_COLS = {
    "loan_id",
    "split",
    "default_flag",
    "issue_d",
    "issue_year",
    "earliest_cr_line",
}

FORBIDDEN_LEAKAGE_EXACT = {
    "grade",
    "sub_grade",
    "int_rate",
    "installment",
    "funded_amnt",
    "funded_amnt_inv",
    "loan_status",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "out_prncp",
    "out_prncp_inv",
    "last_fico_range_high",
    "last_fico_range_low",
    "last_credit_pull_d",
    "pymnt_plan",
    "ead_actual",
    "ccf_actual",
    "lgd_actual",
}
FORBIDDEN_LEAKAGE_PREFIXES = ("hardship_", "debt_settlement_", "settlement_")


def get_day1_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return strict Day-1 origination feature columns and assert zero leakage."""
    candidates = [c for c in df.columns if c not in NON_FEATURE_COLS]
    leaked = sorted(
        c
        for c in candidates
        if c in FORBIDDEN_LEAKAGE_EXACT or c.startswith(FORBIDDEN_LEAKAGE_PREFIXES)
    )
    if leaked:
        raise ValueError(f"Forbidden leakage columns detected in features: {leaked}")
    return candidates


@dataclass
class _NumericBinSpec:
    edges: np.ndarray  # inner cutpoints; searchsorted(..., side='right') -> 0..k
    bin_woe: dict[int, float]  # -1 for missing, 0..k for numeric intervals


@dataclass
class _CategoricalBinSpec:
    kept_categories: set[str]
    cat_woe: dict[str, float]
    fallback_woe: float


class WoEBinner(BaseEstimator, TransformerMixin):
    """Vectorized Weight-of-Evidence (WoE) & Information Value (IV) transformer.

    Sign convention:
        WoE_i = ln(P(Bad | Bin_i) / P(Good | Bin_i))
        Positive WoE indicates higher default risk than portfolio average.
    """

    def __init__(
        self,
        n_bins: int = 10,
        min_iv: float = 0.02,
        min_cat_count: int = 500,
        smoothing: float = 0.5,
    ) -> None:
        self.n_bins = n_bins
        self.min_iv = min_iv
        self.min_cat_count = min_cat_count
        self.smoothing = smoothing

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "WoEBinner":
        y_arr = np.asarray(y, dtype=np.int8)
        feature_cols = get_day1_feature_columns(X)

        self.numeric_specs_: dict[str, _NumericBinSpec] = {}
        self.categorical_specs_: dict[str, _CategoricalBinSpec] = {}
        summary_rows: list[dict[str, Any]] = []

        for col in feature_cols:
            series = X[col]
            missing_rate = float(series.isna().mean())

            if pd.api.types.is_numeric_dtype(series):
                spec, iv, n_bins = self._fit_numeric(series.to_numpy(dtype=np.float64), y_arr)
                self.numeric_specs_[col] = spec
                dtype_label = "numeric"
            else:
                spec, iv, n_bins = self._fit_categorical(series, y_arr)
                self.categorical_specs_[col] = spec
                dtype_label = "categorical"

            summary_rows.append(
                {
                    "feature": col,
                    "dtype": dtype_label,
                    "iv": iv,
                    "n_bins": n_bins,
                    "missing_rate": missing_rate,
                    "selected": iv >= self.min_iv,
                }
            )

        self.iv_summary_ = (
            pd.DataFrame(summary_rows)
            .sort_values("iv", ascending=False)
            .reset_index(drop=True)
        )
        self.selected_features_ = self.iv_summary_.loc[
            self.iv_summary_["selected"], "feature"
        ].tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "selected_features_"):
            raise RuntimeError("WoEBinner must be fitted before calling transform.")

        out = pd.DataFrame(index=X.index)
        for col in self.selected_features_:
            if col in self.numeric_specs_:
                out[col] = self._transform_numeric(
                    X[col].to_numpy(dtype=np.float64), self.numeric_specs_[col]
                )
            else:
                out[col] = self._transform_categorical(X[col], self.categorical_specs_[col])
        return out

    def _compute_woe_iv(
        self, bin_codes: np.ndarray, y: np.ndarray
    ) -> tuple[dict[Any, float], float, int]:
        unique_bins, inverse = np.unique(bin_codes, return_inverse=True)
        bad_counts = np.bincount(inverse, weights=y, minlength=len(unique_bins))
        tot_counts = np.bincount(inverse, minlength=len(unique_bins))
        good_counts = tot_counts - bad_counts

        bad_smooth = bad_counts + self.smoothing
        good_smooth = good_counts + self.smoothing

        dist_bad = bad_smooth / bad_smooth.sum()
        dist_good = good_smooth / good_smooth.sum()

        woe_vals = np.log(dist_bad / dist_good)
        iv = float(np.sum((dist_bad - dist_good) * woe_vals))

        mapping = {b: float(w) for b, w in zip(unique_bins, woe_vals)}
        return mapping, iv, len(unique_bins)

    def _fit_numeric(
        self, arr: np.ndarray, y: np.ndarray
    ) -> tuple[_NumericBinSpec, float, int]:
        is_missing = np.isnan(arr)
        valid = arr[~is_missing]

        if valid.size == 0:
            return _NumericBinSpec(edges=np.array([]), bin_woe={-1: 0.0}), 0.0, 1

        unique_vals = np.unique(valid)
        if unique_vals.size <= self.n_bins:
            # Midpoints between discrete sorted values preserve exact discrete buckets
            edges = (unique_vals[:-1] + unique_vals[1:]) / 2.0
        else:
            qs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
            edges = np.unique(np.quantile(valid, qs))

        bin_codes = np.full(arr.shape[0], -1, dtype=np.int32)
        bin_codes[~is_missing] = np.searchsorted(edges, valid, side="right")

        mapping, iv, n_bins = self._compute_woe_iv(bin_codes, y)
        return _NumericBinSpec(edges=edges, bin_woe=mapping), iv, n_bins

    def _transform_numeric(self, arr: np.ndarray, spec: _NumericBinSpec) -> np.ndarray:
        is_missing = np.isnan(arr)
        bin_codes = np.full(arr.shape[0], -1, dtype=np.int32)
        if (~is_missing).any():
            bin_codes[~is_missing] = np.searchsorted(
                spec.edges, arr[~is_missing], side="right"
            )
        default_woe = spec.bin_woe.get(-1, 0.0)
        max_code = max(len(spec.edges), max(spec.bin_woe.keys()))
        lookup = np.full(max_code + 2, default_woe, dtype=np.float64)
        for code, val in spec.bin_woe.items():
            idx = 0 if code == -1 else code + 1
            lookup[idx] = val
        return lookup[np.where(bin_codes == -1, 0, bin_codes + 1)]

    def _fit_categorical(
        self, series: pd.Series, y: np.ndarray
    ) -> tuple[_CategoricalBinSpec, float, int]:
        cleaned = series.fillna("__MISSING__").astype(str)
        counts = cleaned.value_counts()
        kept = set(counts[counts >= self.min_cat_count].index)
        grouped = cleaned.where(cleaned.isin(kept), "__OTHER__")

        codes, uniques = pd.factorize(grouped, sort=True)
        mapping_idx, iv, n_bins = self._compute_woe_iv(codes, y)
        cat_woe = {str(cat): mapping_idx[idx] for idx, cat in enumerate(uniques)}
        fallback_woe = cat_woe.get("__OTHER__", 0.0)
        return (
            _CategoricalBinSpec(
                kept_categories=kept, cat_woe=cat_woe, fallback_woe=fallback_woe
            ),
            iv,
            n_bins,
        )

    def _transform_categorical(
        self, series: pd.Series, spec: _CategoricalBinSpec
    ) -> np.ndarray:
        cleaned = series.fillna("__MISSING__").astype(str)
        grouped = cleaned.where(cleaned.isin(spec.kept_categories), "__OTHER__")
        return grouped.map(spec.cat_woe).fillna(spec.fallback_woe).to_numpy(dtype=np.float64)


class CategoricalSchemaAligner(BaseEstimator, TransformerMixin):
    """Selects features and aligns categorical dtypes for LightGBM scoring."""

    def __init__(self, feature_cols: list[str]) -> None:
        self.feature_cols = feature_cols

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CategoricalSchemaAligner":
        self.cat_categories_: dict[str, list[str]] = {}
        for col in self.feature_cols:
            if not pd.api.types.is_numeric_dtype(X[col]):
                cats = sorted(X[col].dropna().astype(str).unique().tolist())
                self.cat_categories_[col] = cats
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[self.feature_cols].copy()
        for col, cats in self.cat_categories_.items():
            out[col] = pd.Categorical(
                out[col].where(out[col].isna(), out[col].astype(str)),
                categories=cats,
            )
        return out
