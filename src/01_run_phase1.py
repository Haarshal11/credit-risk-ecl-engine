"""Phase 1 runner: DuckDB ingestion, cleaning, anti-leakage separation, and OOT export."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import duckdb

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SQL_PATH = PROJECT_ROOT / "sql" / "01_clean_and_split.sql"
DB_PATH = PROCESSED_DIR / "credit_risk.duckdb"

FORBIDDEN_PD_EXACT = {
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
    "settlement_status",
    "settlement_date",
    "settlement_amount",
    "settlement_percentage",
    "settlement_term",
}
FORBIDDEN_PD_PREFIXES = ("hardship_", "debt_settlement_")


def resolve_raw_csv_path(raw_dir: Path) -> Path:
    """Locate the LendingClub CSV (.csv.gz or .csv) in data/raw/."""
    candidates = [
        raw_dir / "accepted_2007_to_2018Q4.csv.gz",
        raw_dir / "accepted_2007_to_2018Q4.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Expected LendingClub raw dataset in {raw_dir} "
        "(accepted_2007_to_2018Q4.csv.gz or accepted_2007_to_2018Q4.csv)."
    )


def build_sql_script(sql_path: Path, raw_csv_path: Path, processed_dir: Path) -> str:
    """Load SQL template and bind input/output paths."""
    sql_text = sql_path.read_text(encoding="utf-8")
    return (
        sql_text.replace("{{RAW_CSV_PATH}}", raw_csv_path.resolve().as_posix())
        .replace("{{PROCESSED_DIR}}", processed_dir.resolve().as_posix())
    )


def verify_anti_leakage_and_splits(con: duckdb.DuckDBPyConnection) -> None:
    """Run strict schema, OOT boundary, and LGD/CCF bounds checks."""
    pd_cols = {
        row[0]
        for row in con.execute("DESCRIBE pd_dataset").fetchall()
    }
    leaked = sorted(
        col
        for col in pd_cols
        if col in FORBIDDEN_PD_EXACT or col.startswith(FORBIDDEN_PD_PREFIXES)
    )
    if leaked:
        raise AssertionError(f"Anti-leakage violation in pd_dataset: {leaked}")

    for split_name in ("train", "val", "oot"):
        parquet_path = (PROCESSED_DIR / f"{split_name}.parquet").as_posix()
        pq_cols = {
            row[0]
            for row in con.execute(
                f"DESCRIBE SELECT * FROM read_parquet('{parquet_path}')"
            ).fetchall()
        }
        pq_leaked = sorted(
            col
            for col in pq_cols
            if col in FORBIDDEN_PD_EXACT or col.startswith(FORBIDDEN_PD_PREFIXES)
        )
        if pq_leaked:
            raise AssertionError(
                f"Anti-leakage violation in {split_name}.parquet: {pq_leaked}"
            )

    split_ranges = con.execute(
        """
        SELECT split, MIN(issue_year) AS min_yr, MAX(issue_year) AS max_yr
        FROM pd_dataset
        GROUP BY split
        """
    ).fetchall()
    expected = {"train": (2012, 2016), "val": (2017, 2017), "oot": (2018, 2018)}
    observed = {split: (min_yr, max_yr) for split, min_yr, max_yr in split_ranges}
    if observed != expected:
        raise AssertionError(f"OOT split year mismatch: expected {expected}, got {observed}")

    bad_bounds = con.execute(
        """
        SELECT COUNT(*)
        FROM ecl_targets
        WHERE default_flag = 1
          AND (
              ccf_actual < 0 OR ccf_actual > 1
              OR lgd_actual < 0 OR lgd_actual > 1
              OR ead_actual < 0
          )
        """
    ).fetchone()[0]
    if bad_bounds != 0:
        raise AssertionError(f"Found {bad_bounds} defaulted rows with out-of-bounds LGD/CCF/EAD.")

    logger.info("Anti-leakage, OOT boundary, and LGD/CCF bounds checks passed.")


def print_verification_report(con: duckdb.DuckDBPyConnection) -> None:
    """Compute and print the Phase 1 verification table across train/val/oot."""
    rows = con.execute(
        """
        SELECT
            p.split,
            CASE p.split
                WHEN 'train' THEN '2012-2016'
                WHEN 'val'   THEN '2017'
                WHEN 'oot'   THEN '2018'
            END AS issue_years,
            COUNT(*) AS row_count,
            100.0 * AVG(p.default_flag) AS default_rate_pct,
            AVG(p.loan_amnt) AS avg_loan_amnt,
            AVG(p.fico_avg) AS avg_fico,
            AVG(CASE WHEN e.default_flag = 1 THEN e.lgd_actual END) AS avg_lgd_defaults,
            AVG(CASE WHEN e.default_flag = 1 THEN e.ccf_actual END) AS avg_ccf_defaults
        FROM pd_dataset AS p
        INNER JOIN ecl_targets AS e
            ON p.loan_id = e.loan_id
        GROUP BY p.split
        ORDER BY CASE p.split WHEN 'train' THEN 1 WHEN 'val' THEN 2 WHEN 'oot' THEN 3 END
        """
    ).fetchall()

    header = (
        f"{'Split':<8} | {'Years':<9} | {'Row Count':>11} | {'Default Rate':>12} | "
        f"{'Avg Loan Amnt':>14} | {'Avg FICO':>9} | {'Avg LGD (Def)':>13} | {'Avg CCF (Def)':>13}"
    )
    sep = "-" * len(header)
    print("\n" + "=" * len(header))
    print("PHASE 1 VERIFICATION SUMMARY REPORT (Basel III / IFRS 9 Credit Risk Engine)")
    print("=" * len(header))
    print(header)
    print(sep)
    for split, years, cnt, dr_pct, avg_amnt, avg_fico, avg_lgd, avg_ccf in rows:
        print(
            f"{split:<8} | {years:<9} | {cnt:>11,} | {dr_pct:>11.2f}% | "
            f"${avg_amnt:>13,.2f} | {avg_fico:>9.2f} | {avg_lgd:>13.4f} | {avg_ccf:>13.4f}"
        )
    print(sep)

    artifacts = [
        DB_PATH,
        PROCESSED_DIR / "train.parquet",
        PROCESSED_DIR / "val.parquet",
        PROCESSED_DIR / "oot.parquet",
        PROCESSED_DIR / "ecl_targets.parquet",
    ]
    print("\nGenerated Artifacts:")
    for path in artifacts:
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  - {path.relative_to(PROJECT_ROOT).as_posix():<38} ({size_mb:7.2f} MB)")
    print()


def main() -> None:
    """Execute Phase 1 DuckDB ingestion, feature engineering, OOT split, and verification."""
    t0 = time.perf_counter()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw_csv_path = resolve_raw_csv_path(RAW_DIR)
    logger.info("Ingesting raw CSV via DuckDB: %s", raw_csv_path)

    sql_script = build_sql_script(SQL_PATH, raw_csv_path, PROCESSED_DIR)

    with duckdb.connect(str(DB_PATH)) as con:
        con.execute(sql_script)
        verify_anti_leakage_and_splits(con)
        print_verification_report(con)

    elapsed = time.perf_counter() - t0
    logger.info("Phase 1 pipeline completed successfully in %.2fs.", elapsed)


if __name__ == "__main__":
    main()
