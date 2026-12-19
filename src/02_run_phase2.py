"""Phase 2 runner: WoE/IV feature selection, PD modeling, OOT validation, and exports."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except (ImportError, OSError):
    lgb = None
    HAS_LIGHTGBM = False

import xgboost as xgb

# Ensure src/ imports work when invoked as `python src/02_run_phase2.py`
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pd_metrics import (
    compute_calibration_deciles,
    compute_discrimination_metrics,
    compute_psi,
)
from woe_binner import (
    CategoricalSchemaAligner,
    WoEBinner,
    get_day1_feature_columns,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = SRC_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

TRAIN_PARQUET = PROCESSED_DIR / "train.parquet"
VAL_PARQUET = PROCESSED_DIR / "val.parquet"
OOT_PARQUET = PROCESSED_DIR / "oot.parquet"
ECL_TARGETS_PARQUET = PROCESSED_DIR / "ecl_targets.parquet"

IV_SUMMARY_CSV = REPORTS_DIR / "phase2_iv_summary.csv"
LOGREG_MODEL_PATH = MODELS_DIR / "pd_logreg.pkl"
CHALLENGER_MODEL_PATH = MODELS_DIR / "pd_challenger.pkl"
OOT_WITH_PD_PATH = DATA_DIR / "oot_with_pd.parquet"

MIN_IV = 0.02
RANDOM_STATE = 42


def train_challenger_model(
    X_train_aligned: pd.DataFrame, y_train: np.ndarray
) -> tuple[str, object]:
    """Tune tree count on a 90/10 internal split of train, then refit on 100% of train."""
    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=0.10, random_state=RANDOM_STATE
    )
    fit_idx, es_idx = next(splitter.split(X_train_aligned, y_train))

    if HAS_LIGHTGBM:
        base_params = dict(
            objective="binary",
            metric="auc",
            learning_rate=0.05,
            num_leaves=31,
            max_depth=6,
            min_child_samples=500,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
        es_model = lgb.LGBMClassifier(n_estimators=800, **base_params)
        es_model.fit(
            X_train_aligned.iloc[fit_idx],
            y_train[fit_idx],
            eval_X=X_train_aligned.iloc[es_idx],
            eval_y=y_train[es_idx],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        best_iter = max(int(es_model.best_iteration_ or 300), 50)
        logger.info("LightGBM internal early-stopping optimal n_estimators = %d", best_iter)
        final_model = lgb.LGBMClassifier(n_estimators=best_iter, **base_params)
        final_model.fit(X_train_aligned, y_train)
        return "Challenger (LightGBM)", final_model

    xgb_params = dict(
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        enable_categorical=True,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    es_model = xgb.XGBClassifier(
        n_estimators=800, early_stopping_rounds=40, **xgb_params
    )
    es_model.fit(
        X_train_aligned.iloc[fit_idx],
        y_train[fit_idx],
        eval_set=[(X_train_aligned.iloc[es_idx], y_train[es_idx])],
        verbose=False,
    )
    best_iter = max(int((es_model.best_iteration or 299) + 1), 50)
    logger.info("XGBoost internal early-stopping optimal n_estimators = %d", best_iter)
    final_model = xgb.XGBClassifier(n_estimators=best_iter, **xgb_params)
    final_model.fit(X_train_aligned, y_train)
    return "Challenger (XGBoost)", final_model


def export_oot_with_pd(
    oot_df: pd.DataFrame,
    pd_logreg: np.ndarray,
    pd_challenger: np.ndarray,
    ecl_targets_path: Path,
    out_path: Path,
) -> None:
    """Join OOT predictions with LGD/CCF/EAD targets and save to Parquet."""
    oot_scores = pd.DataFrame(
        {
            "loan_id": oot_df["loan_id"].to_numpy(),
            "issue_d": oot_df["issue_d"].to_numpy(),
            "issue_year": oot_df["issue_year"].to_numpy(),
            "default_flag": oot_df["default_flag"].to_numpy(dtype=np.int8),
            "loan_amnt": oot_df["loan_amnt"].to_numpy(dtype=np.float64),
            "pd_logreg": pd_logreg.astype(np.float64),
            "pd_challenger": pd_challenger.astype(np.float64),
        }
    )

    with duckdb.connect() as con:
        con.register("oot_scores_view", oot_scores)
        ecl_posix = ecl_targets_path.resolve().as_posix()
        out_posix = out_path.resolve().as_posix()
        con.execute(
            f"""
            COPY (
                SELECT
                    s.loan_id,
                    s.issue_d,
                    s.issue_year,
                    s.default_flag,
                    e.lgd_actual,
                    e.ccf_actual,
                    e.ead_actual,
                    e.int_rate,
                    e.grade,
                    s.loan_amnt,
                    s.pd_logreg,
                    s.pd_challenger
                FROM oot_scores_view AS s
                INNER JOIN read_parquet('{ecl_posix}') AS e
                    ON s.loan_id = e.loan_id
            ) TO '{out_posix}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        n_out = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{out_posix}')"
        ).fetchone()[0]
    if n_out != len(oot_df):
        raise AssertionError(
            f"OOT join row count mismatch: expected {len(oot_df)}, got {n_out}"
        )
    logger.info("Saved OOT predictions with LGD/CCF to %s (%s rows)", out_path, f"{n_out:,}")


def print_summary_tables(
    metrics_rows: list[dict[str, object]],
    iv_summary: pd.DataFrame,
    cal_logreg: pd.DataFrame,
    cal_challenger: pd.DataFrame,
    challenger_short: str,
) -> None:
    """Print concise terminal summary tables for Phase 2 validation."""
    print("\n" + "=" * 92)
    print("PHASE 2 PD MODEL PERFORMANCE & STABILITY SUMMARY (Train: 2012-16 | Val: 2017 | OOT: 2018)")
    print("=" * 92)
    header = (
        f"{'Model':<22} | {'Split':<6} | {'Rows':>10} | {'Def Rate':>8} | "
        f"{'ROC-AUC':>7} | {'Gini':>7} | {'KS':>7} | {'PSI vs Train':>12}"
    )
    print(header)
    print("-" * len(header))
    for r in metrics_rows:
        psi_str = f"{r['psi']:>12.4f}" if r["psi"] is not None else f"{'0.0000':>12}"
        print(
            f"{r['model']:<22} | {r['split']:<6} | {r['rows']:>10,} | "
            f"{r['default_rate']*100:>7.2f}% | {r['auc']:>7.4f} | "
            f"{r['gini']:>7.4f} | {r['ks']:>7.4f} | {psi_str}"
        )
    print("-" * len(header))

    print("\nTOP 10 DAY-1 ORIGINATION FEATURES BY INFORMATION VALUE (Train 2012-2016)")
    print("-" * 74)
    print(f"{'Rank':<4} | {'Feature':<28} | {'Type':<11} | {'IV':>8} | {'Bins':>4} | {'Missing':>8}")
    print("-" * 74)
    for idx, row in iv_summary.head(10).iterrows():
        print(
            f"{idx + 1:<4} | {row['feature']:<28} | {row['dtype']:<11} | "
            f"{row['iv']:>8.4f} | {int(row['n_bins']):>4} | {row['missing_rate']*100:>7.2f}%"
        )
    print("-" * 74)

    print("\nOOT (2018) CALIBRATION BY MODEL DECILE: MEAN PREDICTED PD vs. ACTUAL DEFAULT RATE")
    print("-" * 105)
    cal_header = (
        f"{'Decile':>6} | {'Count':>7} | "
        f"{'LR Act DR':>9} | {'LR Pred PD':>10} | {'LR Diff(pp)':>11} | "
        f"{challenger_short + ' Act DR':>11} | {challenger_short + ' Pred PD':>12} | {challenger_short + ' Diff(pp)':>13}"
    )
    print(cal_header)
    print("-" * len(cal_header))
    for lr_row, ch_row in zip(cal_logreg.itertuples(), cal_challenger.itertuples()):
        print(
            f"{lr_row.decile:>6} | {lr_row.count:>7,} | "
            f"{lr_row.actual_default_rate*100:>8.2f}% | "
            f"{lr_row.mean_pred_pd*100:>9.2f}% | {lr_row.diff_pp:>+10.2f}  | "
            f"{ch_row.actual_default_rate*100:>10.2f}% | "
            f"{ch_row.mean_pred_pd*100:>11.2f}% | {ch_row.diff_pp:>+12.2f}"
        )
    print("-" * len(cal_header) + "\n")


def main() -> None:
    t0 = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading Phase 1 Parquet splits...")
    train_df = pd.read_parquet(TRAIN_PARQUET)
    val_df = pd.read_parquet(VAL_PARQUET)
    oot_df = pd.read_parquet(OOT_PARQUET)

    feature_cols = get_day1_feature_columns(train_df)
    logger.info(
        "Verified %d strict Day-1 origination features (zero leakage).",
        len(feature_cols),
    )

    X_train, y_train = train_df[feature_cols], train_df["default_flag"].to_numpy(dtype=np.int8)
    X_val, y_val = val_df[feature_cols], val_df["default_flag"].to_numpy(dtype=np.int8)
    X_oot, y_oot = oot_df[feature_cols], oot_df["default_flag"].to_numpy(dtype=np.int8)

    # 1. WoE & IV Feature Selection on train.parquet only
    logger.info("Fitting WoEBinner (n_bins=10, min_iv=%.2f) on train.parquet...", MIN_IV)
    binner = WoEBinner(n_bins=10, min_iv=MIN_IV, min_cat_count=500, smoothing=0.5)
    binner.fit(X_train, y_train)
    binner.iv_summary_.to_csv(IV_SUMMARY_CSV, index=False)
    selected_features = binner.selected_features_
    logger.info(
        "Selected %d / %d features with IV >= %.2f (saved to %s).",
        len(selected_features),
        len(feature_cols),
        MIN_IV,
        IV_SUMMARY_CSV,
    )

    # 2. Champion Model: Logistic Regression on WoE-transformed features
    logger.info("Training Champion Model (WoE + Logistic Regression)...")
    X_train_woe = binner.transform(X_train)
    logreg = LogisticRegression(max_iter=1000, solver="lbfgs", random_state=RANDOM_STATE)
    logreg.fit(X_train_woe, y_train)
    champion_pipe = Pipeline([("woe", binner), ("logreg", logreg)])
    joblib.dump(champion_pipe, LOGREG_MODEL_PATH, compress=3)
    logger.info("Saved Champion model to %s", LOGREG_MODEL_PATH)

    # 3. Challenger Model: LightGBM (or XGBoost fallback) on cleaned selected Day-1 features
    logger.info("Training Challenger Model on %d selected features...", len(selected_features))
    aligner = CategoricalSchemaAligner(selected_features).fit(X_train)
    X_train_ch = aligner.transform(X_train)
    challenger_name, challenger_est = train_challenger_model(X_train_ch, y_train)
    challenger_pipe = Pipeline([("aligner", aligner), ("model", challenger_est)])
    joblib.dump(challenger_pipe, CHALLENGER_MODEL_PATH, compress=3)
    logger.info("Saved %s to %s", challenger_name, CHALLENGER_MODEL_PATH)

    # 4. Score Train, Val (2017), and OOT (2018)
    logger.info("Scoring Train, Val (2017), and OOT (2018)...")
    X_val_woe = binner.transform(X_val)
    X_oot_woe = binner.transform(X_oot)
    X_val_ch = aligner.transform(X_val)
    X_oot_ch = aligner.transform(X_oot)

    preds = {
        "Champion (WoE LogReg)": {
            "Train": logreg.predict_proba(X_train_woe)[:, 1],
            "Val": logreg.predict_proba(X_val_woe)[:, 1],
            "OOT": logreg.predict_proba(X_oot_woe)[:, 1],
        },
        challenger_name: {
            "Train": challenger_est.predict_proba(X_train_ch)[:, 1],
            "Val": challenger_est.predict_proba(X_val_ch)[:, 1],
            "OOT": challenger_est.predict_proba(X_oot_ch)[:, 1],
        },
    }

    splits_y = {"Train": y_train, "Val": y_val, "OOT": y_oot}
    metrics_rows: list[dict[str, object]] = []
    for model_name, split_preds in preds.items():
        train_p = split_preds["Train"]
        for split_name in ("Train", "Val", "OOT"):
            y_s = splits_y[split_name]
            p_s = split_preds[split_name]
            m = compute_discrimination_metrics(y_s, p_s)
            psi = None if split_name == "Train" else compute_psi(train_p, p_s)
            metrics_rows.append(
                {
                    "model": model_name,
                    "split": split_name,
                    "rows": len(y_s),
                    "default_rate": float(y_s.mean()),
                    "auc": m["auc"],
                    "gini": m["gini"],
                    "ks": m["ks"],
                    "psi": psi,
                }
            )

    cal_logreg = compute_calibration_deciles(
        y_oot, preds["Champion (WoE LogReg)"]["OOT"], n_bins=10
    )
    cal_challenger = compute_calibration_deciles(
        y_oot, preds[challenger_name]["OOT"], n_bins=10
    )

    # 5. Export OOT predictions with LGD/CCF/loan_amnt
    export_oot_with_pd(
        oot_df=oot_df,
        pd_logreg=preds["Champion (WoE LogReg)"]["OOT"],
        pd_challenger=preds[challenger_name]["OOT"],
        ecl_targets_path=ECL_TARGETS_PARQUET,
        out_path=OOT_WITH_PD_PATH,
    )

    challenger_short = "LGBM" if HAS_LIGHTGBM else "XGB"
    print_summary_tables(
        metrics_rows, binner.iv_summary_, cal_logreg, cal_challenger, challenger_short
    )
    logger.info("Phase 2 completed in %.2fs.", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
