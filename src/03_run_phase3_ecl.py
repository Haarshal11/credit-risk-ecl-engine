"""Phase 3: IFRS 9 Expected Credit Loss (ECL) Engine, PiT Calibration, Staging & Stress Testing."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.metrics import roc_auc_score

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

OOT_WITH_PD_PATH = DATA_DIR / "oot_with_pd.parquet"
OOT_FEATURES_PATH = PROCESSED_DIR / "oot.parquet"
TRAIN_PATH = PROCESSED_DIR / "train.parquet"
VAL_PATH = PROCESSED_DIR / "val.parquet"
ECL_TARGETS_PATH = PROCESSED_DIR / "ecl_targets.parquet"

OOT_ECL_RESULTS_PATH = DATA_DIR / "oot_ecl_results.parquet"
STAGE_SUMMARY_CSV = REPORTS_DIR / "phase3_ecl_by_stage.csv"
STRESS_SUMMARY_CSV = REPORTS_DIR / "phase3_stress_test_summary.csv"

PD_MIN = 0.0001
PD_MAX = 0.9999
STAGE2_THRESHOLD = 0.15
STAGE3_THRESHOLD = 0.50


@dataclass(frozen=True)
class StressScenario:
    name: str
    weight: float
    pd_multiplier: float
    lgd_addon: float


SCENARIOS = [
    StressScenario(name="Baseline", weight=0.50, pd_multiplier=1.00, lgd_addon=0.00),
    StressScenario(name="Mild Recession", weight=0.35, pd_multiplier=1.25, lgd_addon=0.05),
    StressScenario(name="Severe Recession", weight=0.15, pd_multiplier=1.60, lgd_addon=0.10),
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def calibrate_pit_pd(
    raw_pd: np.ndarray, target_default_rate: float
) -> tuple[np.ndarray, float]:
    """Shift log-odds by a constant intercept so mean calibrated PD matches target DR.

    Preserves exact monotonic rank ordering (AUC/Gini) while capping within [0.0001, 0.9999].
    """
    clipped = np.clip(raw_pd.astype(np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))

    def mean_gap(offset: float) -> float:
        cal = np.clip(_sigmoid(logits + offset), PD_MIN, PD_MAX)
        return float(cal.mean() - target_default_rate)

    offset_star = float(brentq(mean_gap, -10.0, 10.0, xtol=1e-10))
    calibrated = np.clip(_sigmoid(logits + offset_star), PD_MIN, PD_MAX)
    return calibrated, offset_star


def estimate_lgd_ccf_tables() -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    """Estimate conservative baseline LGD & CCF from train (2012-2016) and val (2017) only.

    Uses the conservative maximum of (train+val) and (val) segment averages per (grade, term),
    with hierarchical fallback to grade-level and overall portfolio averages. Zero OOT leakage.
    """
    train_posix = TRAIN_PATH.resolve().as_posix()
    val_posix = VAL_PATH.resolve().as_posix()
    ecl_posix = ECL_TARGETS_PATH.resolve().as_posix()

    with duckdb.connect() as con:
        seg_df = con.execute(
            f"""
            WITH tv AS (
                SELECT loan_id, term FROM read_parquet('{train_posix}')
                UNION ALL
                SELECT loan_id, term FROM read_parquet('{val_posix}')
            )
            SELECT
                e.grade,
                tv.term,
                COUNT(*) AS tv_defaults,
                AVG(e.lgd_actual) AS tv_lgd,
                AVG(e.ccf_actual) AS tv_ccf,
                SUM(CASE WHEN e.split = 'val' THEN 1 ELSE 0 END) AS val_defaults,
                AVG(CASE WHEN e.split = 'val' THEN e.lgd_actual END) AS val_lgd,
                AVG(CASE WHEN e.split = 'val' THEN e.ccf_actual END) AS val_ccf
            FROM read_parquet('{ecl_posix}') AS e
            INNER JOIN tv ON e.loan_id = tv.loan_id
            WHERE e.default_flag = 1 AND e.split IN ('train', 'val')
            GROUP BY e.grade, tv.term
            ORDER BY e.grade, tv.term
            """
        ).df()

        grade_df = con.execute(
            f"""
            SELECT
                grade,
                COUNT(*) AS tv_defaults,
                AVG(lgd_actual) AS tv_lgd,
                AVG(ccf_actual) AS tv_ccf,
                AVG(CASE WHEN split = 'val' THEN lgd_actual END) AS val_lgd,
                AVG(CASE WHEN split = 'val' THEN ccf_actual END) AS val_ccf
            FROM read_parquet('{ecl_posix}')
            WHERE default_flag = 1 AND split IN ('train', 'val')
            GROUP BY grade
            ORDER BY grade
            """
        ).df()

        port_row = con.execute(
            f"""
            SELECT
                GREATEST(AVG(lgd_actual), COALESCE(AVG(CASE WHEN split = 'val' THEN lgd_actual END), 0.0)) AS port_lgd,
                GREATEST(AVG(ccf_actual), COALESCE(AVG(CASE WHEN split = 'val' THEN ccf_actual END), 0.0)) AS port_ccf
            FROM read_parquet('{ecl_posix}')
            WHERE default_flag = 1 AND split IN ('train', 'val')
            """
        ).fetchone()

    # Conservative estimate per segment: max(train+val, val) when val has >= 30 defaults
    seg_df["lgd_est"] = np.where(
        seg_df["val_defaults"] >= 30,
        np.maximum(seg_df["tv_lgd"], seg_df["val_lgd"]),
        seg_df["tv_lgd"],
    ).clip(0.0, 1.0)
    seg_df["ccf_est"] = np.where(
        seg_df["val_defaults"] >= 30,
        np.maximum(seg_df["tv_ccf"], seg_df["val_ccf"]),
        seg_df["tv_ccf"],
    ).clip(0.0, 1.0)

    grade_df["lgd_grade_est"] = np.maximum(
        grade_df["tv_lgd"], grade_df["val_lgd"].fillna(0.0)
    ).clip(0.0, 1.0)
    grade_df["ccf_grade_est"] = np.maximum(
        grade_df["tv_ccf"], grade_df["val_ccf"].fillna(0.0)
    ).clip(0.0, 1.0)

    port_lgd = float(np.clip(port_row[0], 0.0, 1.0))
    port_ccf = float(np.clip(port_row[1], 0.0, 1.0))
    return seg_df, grade_df, port_lgd, port_ccf


def load_oot_portfolio() -> pd.DataFrame:
    """Load OOT PD predictions enriched with origination term and actual net loss."""
    oot_pd_posix = OOT_WITH_PD_PATH.resolve().as_posix()
    oot_feat_posix = OOT_FEATURES_PATH.resolve().as_posix()
    ecl_posix = ECL_TARGETS_PATH.resolve().as_posix()

    with duckdb.connect() as con:
        df = con.execute(
            f"""
            SELECT
                o.loan_id,
                o.issue_d,
                o.issue_year,
                o.grade,
                p.term,
                o.int_rate,
                o.loan_amnt,
                o.default_flag,
                o.pd_logreg,
                o.pd_challenger,
                o.lgd_actual,
                o.ccf_actual,
                o.ead_actual,
                CASE
                    WHEN o.default_flag = 1
                    THEN GREATEST(
                        COALESCE(o.ead_actual, 0.0)
                        - (COALESCE(e.recoveries, 0.0) - COALESCE(e.collection_recovery_fee, 0.0)),
                        0.0
                    )
                    ELSE 0.0
                END AS actual_realized_loss
            FROM read_parquet('{oot_pd_posix}') AS o
            INNER JOIN read_parquet('{oot_feat_posix}') AS p
                ON o.loan_id = p.loan_id
            INNER JOIN read_parquet('{ecl_posix}') AS e
                ON o.loan_id = e.loan_id
            """
        ).df()
    return df


def assign_ifrs9_stage(pd_pit: np.ndarray) -> np.ndarray:
    """Assign IFRS 9 Stages: 1 (<15%), 2 (15%-50%), 3 (>=50%)."""
    return np.where(
        pd_pit < STAGE2_THRESHOLD,
        1,
        np.where(pd_pit < STAGE3_THRESHOLD, 2, 3),
    ).astype(np.int8)


def compute_scenario_ecl(
    pd_pit: np.ndarray,
    stage: np.ndarray,
    term_months: np.ndarray,
    lgd_est: np.ndarray,
    ead_est: np.ndarray,
    scenario: StressScenario,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute shocked PD (effective 12m for Stage 1, lifetime for Stage 2/3), LGD, and ECL."""
    pd_lifetime_shocked = np.clip(pd_pit * scenario.pd_multiplier, PD_MIN, PD_MAX)
    pd_12m_shocked = 1.0 - np.power(1.0 - pd_lifetime_shocked, 12.0 / term_months)
    pd_effective = np.where(stage == 1, pd_12m_shocked, pd_lifetime_shocked)
    lgd_shocked = np.clip(lgd_est + scenario.lgd_addon, 0.0, 1.0)
    ecl = pd_effective * lgd_shocked * ead_est
    return pd_effective, lgd_shocked, ecl


def build_stage_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize loan count, share, EAD, ECL, and Coverage Ratio by IFRS 9 Stage."""
    stage_labels = {
        1: "Stage 1 (Performing: PD < 15%)",
        2: "Stage 2 (SICR: 15% <= PD < 50%)",
        3: "Stage 3 (Impaired: PD >= 50%)",
    }
    total_loans = len(df)
    summary = (
        df.groupby("ifrs9_stage", as_index=False)
        .agg(
            loan_count=("loan_id", "count"),
            total_loan_amnt=("loan_amnt", "sum"),
            total_ead=("ead_est", "sum"),
            total_ecl_baseline=("ecl_baseline", "sum"),
            mean_pd_pit=("pd_pit", "mean"),
            actual_default_rate=("default_flag", "mean"),
            actual_realized_loss=("actual_realized_loss", "sum"),
        )
        .sort_values("ifrs9_stage")
        .reset_index(drop=True)
    )
    summary["stage_label"] = summary["ifrs9_stage"].map(stage_labels)
    summary["loan_share_pct"] = 100.0 * summary["loan_count"] / total_loans
    summary["ecl_coverage_pct"] = 100.0 * summary["total_ecl_baseline"] / summary["total_ead"]
    cols = [
        "ifrs9_stage",
        "stage_label",
        "loan_count",
        "loan_share_pct",
        "total_loan_amnt",
        "total_ead",
        "total_ecl_baseline",
        "ecl_coverage_pct",
        "mean_pd_pit",
        "actual_default_rate",
        "actual_realized_loss",
    ]
    return summary[cols]


def build_decile_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize Baseline EAD, ECL, and Coverage Ratio across 10 PiT PD risk deciles."""
    work = df.copy()
    work["risk_decile"] = pd.qcut(
        work["pd_pit"].rank(method="first"), q=10, labels=range(1, 11)
    ).astype(int)
    dec = (
        work.groupby("risk_decile", as_index=False)
        .agg(
            loan_count=("loan_id", "count"),
            mean_pd_pit=("pd_pit", "mean"),
            actual_dr=("default_flag", "mean"),
            total_ead=("ead_est", "sum"),
            total_ecl=("ecl_baseline", "sum"),
        )
        .sort_values("risk_decile")
        .reset_index(drop=True)
    )
    dec["coverage_pct"] = 100.0 * dec["total_ecl"] / dec["total_ead"]
    return dec


def build_stress_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize Baseline, Mild, Severe, and Probability-Weighted ECL + incremental buffers."""
    total_ead = float(df["ead_est"].sum())
    baseline_ecl = float(df["ecl_baseline"].sum())

    rows = []
    for scen, col in [
        (SCENARIOS[0], "ecl_baseline"),
        (SCENARIOS[1], "ecl_mild"),
        (SCENARIOS[2], "ecl_severe"),
    ]:
        tot_ecl = float(df[col].sum())
        buffer = tot_ecl - baseline_ecl
        rows.append(
            {
                "scenario": scen.name,
                "probability_weight": scen.weight,
                "pd_multiplier": scen.pd_multiplier,
                "lgd_addon_pp": scen.lgd_addon * 100.0,
                "total_ead": total_ead,
                "total_ecl": tot_ecl,
                "ecl_coverage_pct": 100.0 * tot_ecl / total_ead,
                "incremental_buffer": buffer,
                "incremental_buffer_pct": 100.0 * buffer / baseline_ecl,
            }
        )

    weighted_ecl = float(df["ecl_weighted"].sum())
    weighted_buffer = weighted_ecl - baseline_ecl
    rows.append(
        {
            "scenario": "Probability-Weighted",
            "probability_weight": 1.00,
            "pd_multiplier": np.nan,
            "lgd_addon_pp": np.nan,
            "total_ead": total_ead,
            "total_ecl": weighted_ecl,
            "ecl_coverage_pct": 100.0 * weighted_ecl / total_ead,
            "incremental_buffer": weighted_buffer,
            "incremental_buffer_pct": 100.0 * weighted_buffer / baseline_ecl,
        }
    )
    return pd.DataFrame(rows)


def print_phase3_report(
    df: pd.DataFrame,
    stage_df: pd.DataFrame,
    decile_df: pd.DataFrame,
    stress_df: pd.DataFrame,
    logit_offset: float,
    raw_auc: float,
    pit_auc: float,
) -> None:
    """Print concise executive summary tables to terminal."""
    total_loan_amnt = float(df["loan_amnt"].sum())
    total_ead = float(df["ead_est"].sum())
    total_realized_loss = float(df["actual_realized_loss"].sum())
    baseline_ecl = float(df["ecl_baseline"].sum())
    weighted_ecl = float(df["ecl_weighted"].sum())

    print("\n" + "=" * 98)
    print("PHASE 3: IFRS 9 ECL PORTFOLIO SUMMARY (OOT 2018 | PiT Calibrated Challenger LightGBM)")
    print("=" * 98)
    print(f"  Loans in OOT Portfolio        : {len(df):>15,}")
    print(f"  PiT Logit Intercept Offset    : {logit_offset:>+15.6f}")
    print(f"  Raw vs PiT PD Mean            : {df['pd_challenger'].mean()*100:>6.2f}% -> {df['pd_pit'].mean()*100:.2f}% (Actual DR: {df['default_flag'].mean()*100:.2f}%)")
    print(f"  Rank Ordering (ROC-AUC)       : {raw_auc:>15.6f} -> {pit_auc:.6f} (preserved)")
    print("-" * 98)
    print(f"  Total Originated Loan Amount  : ${total_loan_amnt:>18,.2f}")
    print(f"  Total Estimated EAD           : ${total_ead:>18,.2f} (Avg CCF: {total_ead / total_loan_amnt:.4f})")
    print(f"  Predicted Baseline ECL        : ${baseline_ecl:>18,.2f} (Coverage: {100*baseline_ecl/total_ead:.2f}% of EAD)")
    print(f"  Probability-Weighted ECL      : ${weighted_ecl:>18,.2f} (Coverage: {100*weighted_ecl/total_ead:.2f}% of EAD)")
    print(f"  Actual Realized Net Loss      : ${total_realized_loss:>18,.2f} ({100*total_realized_loss/total_ead:.2f}% of Est. EAD)")

    print("\nIFRS 9 STAGE BREAKDOWN (OOT 2018 BASELINE)")
    print("-" * 98)
    sh = (
        f"{'Stage':<34} | {'Loans':>8} | {'Share':>6} | {'Total EAD':>15} | "
        f"{'Total ECL':>15} | {'Coverage':>8}"
    )
    print(sh)
    print("-" * len(sh))
    for r in stage_df.itertuples():
        print(
            f"{r.stage_label:<34} | {r.loan_count:>8,} | {r.loan_share_pct:>5.1f}% | "
            f"${r.total_ead:>14,.0f} | ${r.total_ecl_baseline:>14,.0f} | {r.ecl_coverage_pct:>7.2f}%"
        )
    print("-" * len(sh))

    print("\nOOT BASELINE ECL BY RISK DECILE (PiT Calibrated PD)")
    print("-" * 98)
    dh = (
        f"{'Decile':>6} | {'Loans':>7} | {'Mean PiT PD':>11} | {'Actual DR':>9} | "
        f"{'Total EAD':>15} | {'Baseline ECL':>15} | {'Coverage':>8}"
    )
    print(dh)
    print("-" * len(dh))
    for r in decile_df.itertuples():
        print(
            f"{r.risk_decile:>6} | {r.loan_count:>7,} | {r.mean_pd_pit*100:>10.2f}% | "
            f"{r.actual_dr*100:>8.2f}% | ${r.total_ead:>14,.0f} | "
            f"${r.total_ecl:>14,.0f} | {r.coverage_pct:>7.2f}%"
        )
    print("-" * len(dh))

    print("\nMACROECONOMIC STRESS TESTING SUMMARY (50% Baseline / 35% Mild / 15% Severe)")
    print("-" * 98)
    sth = (
        f"{'Scenario':<22} | {'Weight':>6} | {'Shock (PD / LGD)':<18} | "
        f"{'Total ECL':>15} | {'Cov %':>6} | {'Buffer vs Base ($ / %)':>23}"
    )
    print(sth)
    print("-" * len(sth))
    for r in stress_df.itertuples():
        shock = (
            "Weighted Blend"
            if pd.isna(r.pd_multiplier)
            else f"{r.pd_multiplier:.2f}x / +{r.lgd_addon_pp:.0f}pp"
        )
        buf_str = (
            f"+${r.incremental_buffer:,.0f} (+{r.incremental_buffer_pct:.1f}%)"
            if r.incremental_buffer > 0
            else "$0 (0.0%)"
        )
        print(
            f"{r.scenario:<22} | {r.probability_weight*100:>5.0f}% | {shock:<18} | "
            f"${r.total_ecl:>14,.0f} | {r.ecl_coverage_pct:>5.2f}% | {buf_str:>23}"
        )
    print("-" * len(sth) + "\n")


def main() -> None:
    t0 = time.perf_counter()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading OOT portfolio with Phase 2 PD scores...")
    df = load_oot_portfolio()

    # 1. Point-in-Time (PiT) PD Calibration via logit intercept shift
    target_dr = float(df["default_flag"].mean())
    raw_pd = df["pd_challenger"].to_numpy(dtype=np.float64)
    pd_pit, logit_offset = calibrate_pit_pd(raw_pd, target_dr)
    df["pd_pit"] = pd_pit

    raw_auc = float(roc_auc_score(df["default_flag"], raw_pd))
    pit_auc = float(roc_auc_score(df["default_flag"], pd_pit))
    logger.info(
        "PiT calibration offset=%.6f | Mean PD=%.4f%% (target=%.4f%%) | AUC %.6f -> %.6f",
        logit_offset,
        pd_pit.mean() * 100.0,
        target_dr * 100.0,
        raw_auc,
        pit_auc,
    )

    # 2. Leak-free conservative LGD & CCF estimation from Train/Val (2012-2017)
    logger.info("Estimating conservative LGD & CCF from train/val (2012-2017)...")
    seg_df, grade_df, port_lgd, port_ccf = estimate_lgd_ccf_tables()

    df = df.merge(
        seg_df[["grade", "term", "lgd_est", "ccf_est"]],
        on=["grade", "term"],
        how="left",
    ).merge(
        grade_df[["grade", "lgd_grade_est", "ccf_grade_est"]],
        on="grade",
        how="left",
    )
    df["lgd_est"] = (
        df["lgd_est"].fillna(df["lgd_grade_est"]).fillna(port_lgd).astype(np.float64)
    )
    df["ccf_est"] = (
        df["ccf_est"].fillna(df["ccf_grade_est"]).fillna(port_ccf).astype(np.float64)
    )
    df = df.drop(columns=["lgd_grade_est", "ccf_grade_est"])
    df["ead_est"] = df["loan_amnt"] * df["ccf_est"]

    # 3. IFRS 9 Staging & Baseline ECL
    df["ifrs9_stage"] = assign_ifrs9_stage(df["pd_pit"].to_numpy())

    stage_arr = df["ifrs9_stage"].to_numpy()
    term_arr = df["term"].to_numpy(dtype=np.float64)
    lgd_arr = df["lgd_est"].to_numpy(dtype=np.float64)
    ead_arr = df["ead_est"].to_numpy(dtype=np.float64)

    pd_base_eff, lgd_base, ecl_base = compute_scenario_ecl(
        pd_pit, stage_arr, term_arr, lgd_arr, ead_arr, SCENARIOS[0]
    )
    _, _, ecl_mild = compute_scenario_ecl(
        pd_pit, stage_arr, term_arr, lgd_arr, ead_arr, SCENARIOS[1]
    )
    _, _, ecl_severe = compute_scenario_ecl(
        pd_pit, stage_arr, term_arr, lgd_arr, ead_arr, SCENARIOS[2]
    )

    df["pd_effective_baseline"] = pd_base_eff
    df["ecl_baseline"] = ecl_base
    df["ecl_mild"] = ecl_mild
    df["ecl_severe"] = ecl_severe
    df["ecl_weighted"] = (
        SCENARIOS[0].weight * ecl_base
        + SCENARIOS[1].weight * ecl_mild
        + SCENARIOS[2].weight * ecl_severe
    )

    # 4. Summaries & Exports
    stage_summary = build_stage_summary(df)
    decile_summary = build_decile_summary(df)
    stress_summary = build_stress_summary(df)

    df.to_parquet(OOT_ECL_RESULTS_PATH, index=False, compression="zstd")
    stage_summary.to_csv(STAGE_SUMMARY_CSV, index=False)
    stress_summary.to_csv(STRESS_SUMMARY_CSV, index=False)

    logger.info("Saved loan-level ECL results to %s", OOT_ECL_RESULTS_PATH)
    logger.info("Saved stage summary to %s", STAGE_SUMMARY_CSV)
    logger.info("Saved stress test summary to %s", STRESS_SUMMARY_CSV)

    print_phase3_report(
        df=df,
        stage_df=stage_summary,
        decile_df=decile_summary,
        stress_df=stress_summary,
        logit_offset=logit_offset,
        raw_auc=raw_auc,
        pit_auc=pit_auc,
    )
    logger.info("Phase 3 completed in %.2fs.", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
