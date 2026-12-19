-- =============================================================================
-- Phase 1: Basel III / IFRS 9 Credit Risk & ECL Engine - Ingestion, Cleaning,
--          Anti-Leakage Separation, Feature Engineering & OOT Split
--
-- Input parameters (substituted by src/01_run_phase1.py):
--   {{RAW_CSV_PATH}}   : Path to accepted_2007_to_2018Q4.csv(.gz)
--   {{PROCESSED_DIR}}  : Path to data/processed directory
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. Single-pass ingestion & maturation filtering directly from raw CSV
--    - Drops censored/indeterminate loans ('Current', 'In Grace Period',
--      'Late (16-30 days)') and summary footer rows.
--    - Filters to modern underwriting era: issue_year BETWEEN 2012 AND 2018.
--    - Assigns strict Out-of-Time (OOT) split:
--        * train : 2012 - 2016
--        * val   : 2017
--        * oot   : 2018
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TEMP TABLE stg_matured_loans AS
WITH parsed AS (
    SELECT
        TRIM(id) AS loan_id,
        loan_status,
        CASE
            WHEN loan_status IN (
                'Charged Off',
                'Default',
                'Late (31-120 days)',
                'Does not meet the credit policy. Status:Charged Off'
            ) THEN 1
            WHEN loan_status IN (
                'Fully Paid',
                'Does not meet the credit policy. Status:Fully Paid'
            ) THEN 0
        END AS default_flag,
        TRY_STRPTIME(TRIM(issue_d), '%b-%Y')::DATE AS issue_d,
        EXTRACT(YEAR FROM TRY_STRPTIME(TRIM(issue_d), '%b-%Y'))::INTEGER AS issue_year,
        TRY_STRPTIME(TRIM(earliest_cr_line), '%b-%Y')::DATE AS earliest_cr_line,

        -- Core origination-time borrower & loan features
        CAST(loan_amnt AS DOUBLE) AS loan_amnt,
        TRY_CAST(REGEXP_EXTRACT(TRIM(term), '^(\d+)', 1) AS INTEGER) AS term,
        CAST(annual_inc AS DOUBLE) AS annual_inc,
        CAST(dti AS DOUBLE) AS dti,
        CASE
            WHEN emp_length IS NULL OR TRIM(emp_length) = '' THEN NULL
            WHEN TRIM(emp_length) = '< 1 year' THEN 0
            WHEN TRIM(emp_length) = '10+ years' THEN 10
            ELSE TRY_CAST(REGEXP_EXTRACT(TRIM(emp_length), '(\d+)', 1) AS INTEGER)
        END AS emp_length,
        TRIM(home_ownership) AS home_ownership,
        TRIM(verification_status) AS verification_status,
        TRIM(purpose) AS purpose,
        TRIM(addr_state) AS addr_state,
        CAST(fico_range_low AS DOUBLE) AS fico_range_low,
        CAST(fico_range_high AS DOUBLE) AS fico_range_high,
        CAST(open_acc AS DOUBLE) AS open_acc,
        CAST(pub_rec AS DOUBLE) AS pub_rec,
        CAST(revol_bal AS DOUBLE) AS revol_bal,
        CAST(revol_util AS DOUBLE) AS revol_util,
        CAST(total_acc AS DOUBLE) AS total_acc,
        CAST(inq_last_6mths AS DOUBLE) AS inq_last_6mths,
        CAST(delinq_2yrs AS DOUBLE) AS delinq_2yrs,
        CAST(mort_acc AS DOUBLE) AS mort_acc,
        CAST(pub_rec_bankruptcies AS DOUBLE) AS pub_rec_bankruptcies,
        TRIM(application_type) AS application_type,

        -- Additional strictly origination-time credit bureau attributes
        TRIM(initial_list_status) AS initial_list_status,
        CAST(collections_12_mths_ex_med AS DOUBLE) AS collections_12_mths_ex_med,
        CAST(acc_now_delinq AS DOUBLE) AS acc_now_delinq,
        CAST(tot_coll_amt AS DOUBLE) AS tot_coll_amt,
        CAST(tot_cur_bal AS DOUBLE) AS tot_cur_bal,
        CAST(total_rev_hi_lim AS DOUBLE) AS total_rev_hi_lim,
        CAST(acc_open_past_24mths AS DOUBLE) AS acc_open_past_24mths,
        CAST(avg_cur_bal AS DOUBLE) AS avg_cur_bal,
        CAST(bc_open_to_buy AS DOUBLE) AS bc_open_to_buy,
        CAST(bc_util AS DOUBLE) AS bc_util,
        CAST(chargeoff_within_12_mths AS DOUBLE) AS chargeoff_within_12_mths,
        CAST(delinq_amnt AS DOUBLE) AS delinq_amnt,
        CAST(mo_sin_old_il_acct AS DOUBLE) AS mo_sin_old_il_acct,
        CAST(mo_sin_old_rev_tl_op AS DOUBLE) AS mo_sin_old_rev_tl_op,
        CAST(mo_sin_rcnt_rev_tl_op AS DOUBLE) AS mo_sin_rcnt_rev_tl_op,
        CAST(mo_sin_rcnt_tl AS DOUBLE) AS mo_sin_rcnt_tl,
        CAST(mths_since_recent_bc AS DOUBLE) AS mths_since_recent_bc,
        CAST(mths_since_recent_inq AS DOUBLE) AS mths_since_recent_inq,
        CAST(num_accts_ever_120_pd AS DOUBLE) AS num_accts_ever_120_pd,
        CAST(num_actv_bc_tl AS DOUBLE) AS num_actv_bc_tl,
        CAST(num_actv_rev_tl AS DOUBLE) AS num_actv_rev_tl,
        CAST(num_bc_sats AS DOUBLE) AS num_bc_sats,
        CAST(num_bc_tl AS DOUBLE) AS num_bc_tl,
        CAST(num_il_tl AS DOUBLE) AS num_il_tl,
        CAST(num_op_rev_tl AS DOUBLE) AS num_op_rev_tl,
        CAST(num_rev_accts AS DOUBLE) AS num_rev_accts,
        CAST(num_rev_tl_bal_gt_0 AS DOUBLE) AS num_rev_tl_bal_gt_0,
        CAST(num_sats AS DOUBLE) AS num_sats,
        CAST(num_tl_120dpd_2m AS DOUBLE) AS num_tl_120dpd_2m,
        CAST(num_tl_30dpd AS DOUBLE) AS num_tl_30dpd,
        CAST(num_tl_90g_dpd_24m AS DOUBLE) AS num_tl_90g_dpd_24m,
        CAST(num_tl_op_past_12m AS DOUBLE) AS num_tl_op_past_12m,
        CAST(pct_tl_nvr_dlq AS DOUBLE) AS pct_tl_nvr_dlq,
        CAST(percent_bc_gt_75 AS DOUBLE) AS percent_bc_gt_75,
        CAST(tax_liens AS DOUBLE) AS tax_liens,
        CAST(tot_hi_cred_lim AS DOUBLE) AS tot_hi_cred_lim,
        CAST(total_bal_ex_mort AS DOUBLE) AS total_bal_ex_mort,
        CAST(total_bc_limit AS DOUBLE) AS total_bc_limit,
        CAST(total_il_high_credit_limit AS DOUBLE) AS total_il_high_credit_limit,

        -- Excluded from PD modeling; routed exclusively to ecl_targets
        CAST(int_rate AS DOUBLE) AS int_rate,
        TRIM(grade) AS grade,
        TRIM(sub_grade) AS sub_grade,
        CAST(funded_amnt AS DOUBLE) AS funded_amnt,
        CAST(total_rec_prncp AS DOUBLE) AS total_rec_prncp,
        CAST(recoveries AS DOUBLE) AS recoveries,
        CAST(collection_recovery_fee AS DOUBLE) AS collection_recovery_fee
    FROM read_csv(
        '{{RAW_CSV_PATH}}',
        auto_detect = true,
        types = {'id': 'VARCHAR'},
        null_padding = true,
        ignore_errors = false
    )
    WHERE loan_status IN (
        'Fully Paid',
        'Charged Off',
        'Default',
        'Late (31-120 days)',
        'Does not meet the credit policy. Status:Fully Paid',
        'Does not meet the credit policy. Status:Charged Off'
    )
)
SELECT
    *,
    CASE
        WHEN issue_year BETWEEN 2012 AND 2016 THEN 'train'
        WHEN issue_year = 2017 THEN 'val'
        WHEN issue_year = 2018 THEN 'oot'
    END AS split
FROM parsed
WHERE issue_year BETWEEN 2012 AND 2018;


-- -----------------------------------------------------------------------------
-- 2. PD Modeling Table (Strict Anti-Leakage)
--    Contains ONLY origination-time features, target, split, and SQL-engineered
--    ratios. Excludes grade, sub_grade, int_rate, installment, funded_amnt,
--    and all post-origination / post-default fields.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE pd_dataset AS
SELECT
    loan_id,
    split,
    default_flag,
    issue_d,
    issue_year,
    loan_amnt,
    term,
    annual_inc,
    dti,
    emp_length,
    home_ownership,
    verification_status,
    purpose,
    addr_state,
    fico_range_low,
    fico_range_high,
    (fico_range_low + fico_range_high) / 2.0 AS fico_avg,
    open_acc,
    pub_rec,
    revol_bal,
    revol_util,
    total_acc,
    inq_last_6mths,
    delinq_2yrs,
    earliest_cr_line,
    DATE_DIFF('month', earliest_cr_line, issue_d)::INTEGER AS credit_history_months,
    loan_amnt / NULLIF(annual_inc, 0.0) AS loan_to_income,
    mort_acc,
    pub_rec_bankruptcies,
    application_type,
    initial_list_status,
    collections_12_mths_ex_med,
    acc_now_delinq,
    tot_coll_amt,
    tot_cur_bal,
    total_rev_hi_lim,
    acc_open_past_24mths,
    avg_cur_bal,
    bc_open_to_buy,
    bc_util,
    chargeoff_within_12_mths,
    delinq_amnt,
    mo_sin_old_il_acct,
    mo_sin_old_rev_tl_op,
    mo_sin_rcnt_rev_tl_op,
    mo_sin_rcnt_tl,
    mths_since_recent_bc,
    mths_since_recent_inq,
    num_accts_ever_120_pd,
    num_actv_bc_tl,
    num_actv_rev_tl,
    num_bc_sats,
    num_bc_tl,
    num_il_tl,
    num_op_rev_tl,
    num_rev_accts,
    num_rev_tl_bal_gt_0,
    num_sats,
    num_tl_120dpd_2m,
    num_tl_30dpd,
    num_tl_90g_dpd_24m,
    num_tl_op_past_12m,
    pct_tl_nvr_dlq,
    percent_bc_gt_75,
    tax_liens,
    tot_hi_cred_lim,
    total_bal_ex_mort,
    total_bc_limit,
    total_il_high_credit_limit
FROM stg_matured_loans;


-- -----------------------------------------------------------------------------
-- 3. Separate ECL Targets Table (LGD, EAD/CCF, Pricing & P&L Cutoff Modeling)
--    Retains LendingClub grade/int_rate and post-default cashflow variables
--    strictly isolated from the PD modeling dataset.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE ecl_targets AS
WITH ead_calc AS (
    SELECT
        loan_id,
        split,
        issue_year,
        default_flag,
        loan_status,
        int_rate,
        grade,
        sub_grade,
        funded_amnt,
        total_rec_prncp,
        recoveries,
        collection_recovery_fee,
        CASE
            WHEN default_flag = 1
            THEN GREATEST(funded_amnt - COALESCE(total_rec_prncp, 0.0), 0.0)
            ELSE NULL
        END AS ead_actual
    FROM stg_matured_loans
)
SELECT
    loan_id,
    split,
    issue_year,
    default_flag,
    loan_status,
    int_rate,
    grade,
    sub_grade,
    funded_amnt,
    total_rec_prncp,
    recoveries,
    collection_recovery_fee,
    ead_actual,
    CASE
        WHEN default_flag = 1
        THEN LEAST(GREATEST(ead_actual / NULLIF(funded_amnt, 0.0), 0.0), 1.0)
        ELSE NULL
    END AS ccf_actual,
    CASE
        WHEN default_flag = 1
        THEN LEAST(
            GREATEST(
                1.0 - (COALESCE(recoveries, 0.0) - COALESCE(collection_recovery_fee, 0.0))
                      / NULLIF(ead_actual, 0.0),
                0.0
            ),
            1.0
        )
        ELSE NULL
    END AS lgd_actual
FROM ead_calc;


-- -----------------------------------------------------------------------------
-- 4. Export Compressed OOT Split Parquet Files (PD dataset + ECL targets)
-- -----------------------------------------------------------------------------
COPY (SELECT * FROM pd_dataset WHERE split = 'train')
TO '{{PROCESSED_DIR}}/train.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (SELECT * FROM pd_dataset WHERE split = 'val')
TO '{{PROCESSED_DIR}}/val.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (SELECT * FROM pd_dataset WHERE split = 'oot')
TO '{{PROCESSED_DIR}}/oot.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (SELECT * FROM ecl_targets)
TO '{{PROCESSED_DIR}}/ecl_targets.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
