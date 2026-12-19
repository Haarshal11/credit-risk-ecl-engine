"""PD validation metrics: ROC-AUC, Gini, KS, PSI, and decile calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def compute_discrimination_metrics(
    y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series
) -> dict[str, float]:
    """Compute ROC-AUC, Gini (2*AUC - 1), and KS-Statistic."""
    y_arr = np.asarray(y_true, dtype=np.int8)
    p_arr = np.asarray(y_pred, dtype=np.float64)
    auc = float(roc_auc_score(y_arr, p_arr))
    fpr, tpr, _ = roc_curve(y_arr, p_arr)
    ks = float(np.max(np.abs(tpr - fpr)))
    return {
        "auc": auc,
        "gini": 2.0 * auc - 1.0,
        "ks": ks,
    }


def compute_psi(
    expected_scores: np.ndarray | pd.Series,
    actual_scores: np.ndarray | pd.Series,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) using Train-defined quantile bins."""
    exp_arr = np.asarray(expected_scores, dtype=np.float64)
    act_arr = np.asarray(actual_scores, dtype=np.float64)

    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    inner_edges = np.unique(np.quantile(exp_arr, qs))

    exp_bins = np.searchsorted(inner_edges, exp_arr, side="right")
    act_bins = np.searchsorted(inner_edges, act_arr, side="right")
    num_buckets = len(inner_edges) + 1

    exp_pct = np.bincount(exp_bins, minlength=num_buckets) / exp_arr.size
    act_pct = np.bincount(act_bins, minlength=num_buckets) / act_arr.size

    exp_pct = np.clip(exp_pct, eps, None)
    act_pct = np.clip(act_pct, eps, None)
    exp_pct /= exp_pct.sum()
    act_pct /= act_pct.sum()

    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_calibration_deciles(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compare mean predicted PD vs actual default rate across 10 PD deciles."""
    df = pd.DataFrame(
        {
            "y": np.asarray(y_true, dtype=np.int8),
            "pd": np.asarray(y_pred, dtype=np.float64),
        }
    )
    df["decile"] = pd.qcut(
        df["pd"].rank(method="first"), q=n_bins, labels=range(1, n_bins + 1)
    ).astype(int)

    cal = (
        df.groupby("decile", as_index=False)
        .agg(
            count=("y", "size"),
            defaults=("y", "sum"),
            min_pd=("pd", "min"),
            max_pd=("pd", "max"),
            mean_pred_pd=("pd", "mean"),
            actual_default_rate=("y", "mean"),
        )
        .sort_values("decile")
        .reset_index(drop=True)
    )
    cal["diff_pp"] = (cal["mean_pred_pd"] - cal["actual_default_rate"]) * 100.0
    return cal
