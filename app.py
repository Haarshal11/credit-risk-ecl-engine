"""Basel III / IFRS 9 Credit Risk & ECL Engine — Interactive Executive Dashboard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="Basel III / IFRS 9 Credit Risk & ECL Engine",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "oot_ecl_results.parquet"
IV_SUMMARY_PATH = PROJECT_ROOT / "reports" / "phase2_iv_summary.csv"
STAGE_SUMMARY_PATH = PROJECT_ROOT / "reports" / "phase3_ecl_by_stage.csv"
STRESS_SUMMARY_PATH = PROJECT_ROOT / "reports" / "phase3_stress_test_summary.csv"

PD_MIN = 0.0001
PD_MAX = 0.9999
STAGE3_THRESHOLD = 0.50

# Verified Phase 2 validation & stability metrics across Train / Val / OOT
PHASE2_VALIDATION_METRICS = pd.DataFrame(
    [
        {
            "Model": "Champion (WoE LogReg)",
            "Split": "Train (2012-2016)",
            "Rows": 1_086_167,
            "Default Rate (%)": 20.36,
            "ROC-AUC": 0.7045,
            "Gini": 0.4090,
            "KS": 0.2954,
            "PSI vs Train": 0.0000,
        },
        {
            "Model": "Champion (WoE LogReg)",
            "Split": "Val (2017)",
            "Rows": 177_325,
            "Default Rate (%)": 26.60,
            "ROC-AUC": 0.6831,
            "Gini": 0.3662,
            "KS": 0.2634,
            "PSI vs Train": 0.0043,
        },
        {
            "Model": "Champion (WoE LogReg)",
            "Split": "OOT (2018)",
            "Rows": 63_539,
            "Default Rate (%)": 25.33,
            "ROC-AUC": 0.6720,
            "Gini": 0.3440,
            "KS": 0.2503,
            "PSI vs Train": 0.0176,
        },
        {
            "Model": "Challenger (LightGBM)",
            "Split": "Train (2012-2016)",
            "Rows": 1_086_167,
            "Default Rate (%)": 20.36,
            "ROC-AUC": 0.7346,
            "Gini": 0.4692,
            "KS": 0.3408,
            "PSI vs Train": 0.0000,
        },
        {
            "Model": "Challenger (LightGBM)",
            "Split": "Val (2017)",
            "Rows": 177_325,
            "Default Rate (%)": 26.60,
            "ROC-AUC": 0.7014,
            "Gini": 0.4028,
            "KS": 0.2906,
            "PSI vs Train": 0.0012,
        },
        {
            "Model": "Challenger (LightGBM)",
            "Split": "OOT (2018)",
            "Rows": 63_539,
            "Default Rate (%)": 25.33,
            "ROC-AUC": 0.6980,
            "Gini": 0.3960,
            "KS": 0.2854,
            "PSI vs Train": 0.0113,
        },
    ]
)


@st.cache_data(show_spinner=False)
def load_dashboard_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load pre-computed Phase 2 & Phase 3 artifacts once per session."""
    oot_df = pd.read_parquet(DATA_PATH)
    iv_df = pd.read_csv(IV_SUMMARY_PATH)
    stage_df = pd.read_csv(STAGE_SUMMARY_PATH)
    stress_df = pd.read_csv(STRESS_SUMMARY_PATH)
    return oot_df, iv_df, stage_df, stress_df


@st.cache_data(show_spinner=False)
def compute_risk_deciles(oot_df: pd.DataFrame) -> pd.DataFrame:
    """Compute 10 PiT PD deciles with predicted PD, actual DR, and ECL coverage."""
    work = oot_df[["pd_pit", "default_flag", "ead_est", "ecl_baseline"]].copy()
    work["risk_decile"] = pd.qcut(
        work["pd_pit"].rank(method="first"), q=10, labels=range(1, 11)
    ).astype(int)
    dec = (
        work.groupby("risk_decile", as_index=False)
        .agg(
            loans=("pd_pit", "size"),
            mean_pit_pd=("pd_pit", "mean"),
            actual_dr=("default_flag", "mean"),
            total_ead=("ead_est", "sum"),
            total_ecl=("ecl_baseline", "sum"),
        )
        .sort_values("risk_decile")
        .reset_index(drop=True)
    )
    dec["mean_pit_pd_pct"] = dec["mean_pit_pd"] * 100.0
    dec["actual_dr_pct"] = dec["actual_dr"] * 100.0
    dec["coverage_pct"] = 100.0 * dec["total_ecl"] / dec["total_ead"]
    return dec


def run_live_stress_simulation(
    oot_df: pd.DataFrame,
    pd_mult: float,
    lgd_shock_pp: float,
    sicr_threshold_pct: float,
) -> tuple[float, float, float, pd.DataFrame]:
    """Vectorized loan-level IFRS 9 staging and stress ECL recalculation."""
    pd_pit = oot_df["pd_pit"].to_numpy(dtype=np.float64)
    term = oot_df["term"].to_numpy(dtype=np.float64)
    lgd_base = oot_df["lgd_est"].to_numpy(dtype=np.float64)
    ead_est = oot_df["ead_est"].to_numpy(dtype=np.float64)

    sicr_thresh = sicr_threshold_pct / 100.0
    stages = np.where(
        pd_pit < sicr_thresh,
        1,
        np.where(pd_pit < STAGE3_THRESHOLD, 2, 3),
    )

    pd_shocked = np.clip(pd_pit * pd_mult, PD_MIN, PD_MAX)
    pd_12m = 1.0 - np.power(1.0 - pd_shocked, 12.0 / term)
    pd_eff = np.where(stages == 1, pd_12m, pd_shocked)

    lgd_shocked = np.clip(lgd_base + lgd_shock_pp / 100.0, 0.0, 1.0)
    ecl_custom = pd_eff * lgd_shocked * ead_est

    total_ead = float(ead_est.sum())
    total_ecl = float(ecl_custom.sum())
    coverage_pct = 100.0 * total_ecl / total_ead

    stage_labels = {
        1: f"Stage 1 (< {sicr_threshold_pct:.0f}%)",
        2: f"Stage 2 ({sicr_threshold_pct:.0f}% - 50%)",
        3: "Stage 3 (>= 50%)",
    }
    sim_df = pd.DataFrame(
        {
            "stage": stages,
            "ead": ead_est,
            "ecl_custom": ecl_custom,
            "ecl_baseline": oot_df["ecl_baseline"].to_numpy(dtype=np.float64),
        }
    )
    stage_breakdown = (
        sim_df.groupby("stage", as_index=False)
        .agg(
            loans=("ead", "size"),
            total_ead=("ead", "sum"),
            ecl_baseline=("ecl_baseline", "sum"),
            ecl_custom=("ecl_custom", "sum"),
        )
        .sort_values("stage")
    )
    stage_breakdown["stage_label"] = stage_breakdown["stage"].map(stage_labels)
    stage_breakdown["loan_share_pct"] = 100.0 * stage_breakdown["loans"] / len(oot_df)
    stage_breakdown["coverage_pct"] = (
        100.0 * stage_breakdown["ecl_custom"] / stage_breakdown["total_ead"]
    )
    return total_ecl, total_ead, coverage_pct, stage_breakdown


def fmt_millions(val: float) -> str:
    return f"${val / 1e6:,.1f}M"


def main() -> None:
    oot_df, iv_df, stage_df, stress_df = load_dashboard_data()
    decile_df = compute_risk_deciles(oot_df)

    st.title("Basel III / IFRS 9 Credit Risk & ECL Engine")
    st.caption(
        "Out-of-Time (2018) Portfolio Reserve Analytics | Strict Day-1 Anti-Leakage PD (LightGBM PiT) | "
        "Conservative LGD/CCF & Macro Stress Testing"
    )

    # -------------------------------------------------------------------------
    # 1. Top KPI Row
    # -------------------------------------------------------------------------
    total_loans = len(oot_df)
    total_ead = float(oot_df["ead_est"].sum())
    baseline_ecl = float(oot_df["ecl_baseline"].sum())
    weighted_ecl = float(oot_df["ecl_weighted"].sum())
    realized_loss = float(oot_df["actual_realized_loss"].sum())

    base_cov = 100.0 * baseline_ecl / total_ead
    weighted_cov = 100.0 * weighted_ecl / total_ead
    buffer_pct = 100.0 * (weighted_ecl - baseline_ecl) / baseline_ecl
    loss_cov = 100.0 * realized_loss / total_ead

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total OOT Loans (2018)", f"{total_loans:,}", f"DR: {oot_df['default_flag'].mean()*100:.2f}%")
    k2.metric("Total Estimated EAD", fmt_millions(total_ead), f"Avg CCF: {total_ead / oot_df['loan_amnt'].sum():.3f}")
    k3.metric("Baseline ECL", fmt_millions(baseline_ecl), f"{base_cov:.2f}% of EAD")
    k4.metric("Prob-Weighted ECL", fmt_millions(weighted_ecl), f"+{buffer_pct:.1f}% vs Base ({weighted_cov:.2f}% Cov)")
    k5.metric("Actual Realized Net Loss", fmt_millions(realized_loss), f"{loss_cov:.2f}% of Est. EAD", delta_color="off")

    st.divider()

    tab1, tab2, tab3 = st.tabs(
        [
            "Portfolio & IFRS 9 Staging",
            "Interactive Macro Stress Tester",
            "Model Validation & Feature Drivers",
        ]
    )

    # -------------------------------------------------------------------------
    # 2. Tab 1 — Portfolio & IFRS 9 Staging
    # -------------------------------------------------------------------------
    with tab1:
        st.subheader("IFRS 9 Stage Allocation & Reserve Coverage (OOT 2018)")
        c_left, c_right = st.columns([1.35, 1.0])

        with c_left:
            stage_plot = stage_df.copy()
            stage_plot["short_stage"] = stage_plot["ifrs9_stage"].map(
                {1: "Stage 1 (12m ECL)", 2: "Stage 2 (SICR)", 3: "Stage 3 (Impaired)"}
            )
            stage_plot["ead_m"] = stage_plot["total_ead"] / 1e6
            stage_plot["ecl_m"] = stage_plot["total_ecl_baseline"] / 1e6

            fig_stage = go.Figure()
            fig_stage.add_trace(
                go.Bar(
                    name="Total EAD ($M)",
                    x=stage_plot["short_stage"],
                    y=stage_plot["ead_m"],
                    text=[f"${v:,.1f}M" for v in stage_plot["ead_m"]],
                    textposition="outside",
                    marker_color="#3B82F6",
                )
            )
            fig_stage.add_trace(
                go.Bar(
                    name="Baseline ECL ($M)",
                    x=stage_plot["short_stage"],
                    y=stage_plot["ecl_m"],
                    text=[
                        f"${ecl:,.1f}M<br>({cov:.1f}% Cov)"
                        for ecl, cov in zip(stage_plot["ecl_m"], stage_plot["ecl_coverage_pct"])
                    ],
                    textposition="outside",
                    marker_color="#EF4444",
                )
            )
            fig_stage.update_layout(
                title="Estimated EAD vs. Baseline ECL by IFRS 9 Stage",
                barmode="group",
                yaxis_title="USD ($ Millions)",
                yaxis=dict(range=[0, stage_plot["ead_m"].max() * 1.18]),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
                height=420,
                margin=dict(t=65, b=30, l=40, r=20),
            )
            st.plotly_chart(fig_stage, width="stretch")

        with c_right:
            fig_pie = px.pie(
                stage_plot,
                names="short_stage",
                values="total_ecl_baseline",
                hole=0.50,
                color="short_stage",
                color_discrete_map={
                    "Stage 1 (12m ECL)": "#10B981",
                    "Stage 2 (SICR)": "#F59E0B",
                    "Stage 3 (Impaired)": "#EF4444",
                },
                title="Share of Total Baseline ECL ($207.2M) by Stage",
            )
            fig_pie.update_traces(
                textinfo="percent+label",
                hovertemplate="%{label}<br>ECL: $%{value:,.0f}<br>Share: %{percent}<extra></extra>",
            )
            fig_pie.update_layout(
                showlegend=False,
                height=420,
                margin=dict(t=65, b=20, l=20, r=20),
            )
            st.plotly_chart(fig_pie, width="stretch")

        st.subheader("Risk Decile Analysis & The IFRS 9 'Cliff Effect'")
        fig_dec = make_subplots(specs=[[{"secondary_y": True}]])
        fig_dec.add_trace(
            go.Bar(
                name="Mean PiT PD (%)",
                x=decile_df["risk_decile"],
                y=decile_df["mean_pit_pd_pct"],
                marker_color="#60A5FA",
                opacity=0.85,
            ),
            secondary_y=False,
        )
        fig_dec.add_trace(
            go.Bar(
                name="Actual Default Rate (%)",
                x=decile_df["risk_decile"],
                y=decile_df["actual_dr_pct"],
                marker_color="#1E3A8A",
                opacity=0.85,
            ),
            secondary_y=False,
        )
        fig_dec.add_trace(
            go.Scatter(
                name="ECL Coverage (% of EAD)",
                x=decile_df["risk_decile"],
                y=decile_df["coverage_pct"],
                mode="lines+markers+text",
                text=[f"{v:.1f}%" for v in decile_df["coverage_pct"]],
                textposition="top center",
                line=dict(color="#DC2626", width=3),
                marker=dict(size=8),
            ),
            secondary_y=True,
        )
        fig_dec.add_vrect(
            x0=3.15,
            x1=3.85,
            fillcolor="#FEF3C7",
            opacity=0.45,
            line_width=1.5,
            line_dash="dot",
            line_color="#D97706",
            annotation_text="IFRS 9 Cliff Effect<br>(Stage 1 → Stage 2 @ 15% PD)",
            annotation_position="top left",
        )
        fig_dec.update_layout(
            title="OOT Risk Deciles: Predicted PiT PD vs. Actual Default Rate & ECL Coverage %",
            barmode="group",
            xaxis=dict(title="PiT PD Risk Decile (1 = Lowest Risk, 10 = Highest Risk)", dtick=1),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
            height=460,
            margin=dict(t=70, b=40, l=40, r=40),
        )
        fig_dec.update_yaxes(title_text="PD / Default Rate (%)", secondary_y=False, range=[0, 68])
        fig_dec.update_yaxes(title_text="ECL Coverage Ratio (%)", secondary_y=True, range=[0, 68])
        st.plotly_chart(fig_dec, width="stretch")

    # -------------------------------------------------------------------------
    # 3. Tab 2 — Interactive Macro Stress Tester
    # -------------------------------------------------------------------------
    with tab2:
        st.subheader("Live Macroeconomic Stress & SICR Policy Simulator")
        st.caption(
            "Adjust forward-looking PD/LGD shocks and the Stage 2 SICR threshold to dynamically "
            "recompute loan-level IFRS 9 Stages, Stressed ECL, and Capital Reserve Buffers across all 63,539 OOT loans."
        )

        s1, s2, s3 = st.columns(3)
        with s1:
            pd_mult = st.slider(
                "PD Stress Multiplier",
                min_value=0.80,
                max_value=2.00,
                value=1.25,
                step=0.05,
                format="%.2fx",
            )
        with s2:
            lgd_shock_pp = st.slider(
                "LGD Shock (percentage points)",
                min_value=-5.0,
                max_value=15.0,
                value=5.0,
                step=0.5,
                format="%+.1f pp",
            )
        with s3:
            sicr_threshold_pct = st.slider(
                "Stage 2 SICR PD Threshold (%)",
                min_value=10.0,
                max_value=25.0,
                value=15.0,
                step=1.0,
                format="%.0f%%",
            )

        custom_ecl, sim_ead, custom_cov, sim_stage_df = run_live_stress_simulation(
            oot_df, pd_mult, lgd_shock_pp, sicr_threshold_pct
        )
        severe_ecl = float(
            stress_df.loc[stress_df["scenario"] == "Severe Recession", "total_ecl"].iloc[0]
        )
        buffer_vs_base = custom_ecl - baseline_ecl
        buffer_vs_base_pct = 100.0 * buffer_vs_base / baseline_ecl

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Custom Stressed ECL", fmt_millions(custom_ecl), f"{custom_cov:.2f}% Coverage")
        m2.metric(
            "Incremental Capital Buffer",
            fmt_millions(buffer_vs_base),
            f"{buffer_vs_base_pct:+.1f}% vs Baseline",
            delta_color="inverse" if buffer_vs_base > 0 else "normal",
        )
        m3.metric(
            "Stage 2 (SICR) Share",
            f"{sim_stage_df.loc[sim_stage_df['stage'] == 2, 'loan_share_pct'].sum():.1f}%",
            f"{int(sim_stage_df.loc[sim_stage_df['stage'] == 2, 'loans'].sum()):,} loans",
        )
        m4.metric(
            "vs. Severe Recession",
            fmt_millions(custom_ecl - severe_ecl),
            f"Severe: {fmt_millions(severe_ecl)}",
            delta_color="off",
        )

        comp_col, tbl_col = st.columns([1.2, 1.0])
        with comp_col:
            comp_df = pd.DataFrame(
                {
                    "Scenario": [
                        "Baseline (1.00x / +0pp)",
                        f"Custom Stress ({pd_mult:.2f}x / {lgd_shock_pp:+.1f}pp)",
                        "Severe Recession (1.60x / +10pp)",
                    ],
                    "Total ECL ($M)": [
                        baseline_ecl / 1e6,
                        custom_ecl / 1e6,
                        severe_ecl / 1e6,
                    ],
                    "Coverage (%)": [
                        100.0 * baseline_ecl / sim_ead,
                        custom_cov,
                        100.0 * severe_ecl / sim_ead,
                    ],
                    "Color": ["#3B82F6", "#F59E0B", "#DC2626"],
                }
            )
            fig_stress = go.Figure(
                go.Bar(
                    x=comp_df["Scenario"],
                    y=comp_df["Total ECL ($M)"],
                    marker_color=comp_df["Color"],
                    text=[
                        f"${ecl:,.1f}M<br>({cov:.2f}% Cov)"
                        for ecl, cov in zip(comp_df["Total ECL ($M)"], comp_df["Coverage (%)"])
                    ],
                    textposition="outside",
                )
            )
            fig_stress.update_layout(
                title="Scenario ECL Comparison: Baseline vs. Custom Stress vs. Severe Recession",
                yaxis_title="Total ECL ($ Millions)",
                yaxis=dict(range=[0, max(comp_df["Total ECL ($M)"]) * 1.22]),
                height=400,
                margin=dict(t=60, b=30, l=40, r=20),
            )
            st.plotly_chart(fig_stress, width="stretch")

        with tbl_col:
            st.markdown("**Simulated Stage Breakdown**")
            display_sim = sim_stage_df[
                ["stage_label", "loans", "loan_share_pct", "total_ead", "ecl_custom", "coverage_pct"]
            ].copy()
            display_sim.columns = ["Stage", "Loans", "Share (%)", "Total EAD", "Stressed ECL", "Coverage (%)"]
            st.dataframe(
                display_sim.style.format(
                    {
                        "Loans": "{:,}",
                        "Share (%)": "{:.1f}%",
                        "Total EAD": "${:,.0f}",
                        "Stressed ECL": "${:,.0f}",
                        "Coverage (%)": "{:.2f}%",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

            st.markdown("**Pre-Computed Regulatory Stress Matrix**")
            display_stress = stress_df[
                ["scenario", "probability_weight", "total_ecl", "ecl_coverage_pct", "incremental_buffer"]
            ].copy()
            display_stress.columns = ["Scenario", "Weight", "Total ECL", "Coverage (%)", "Buffer vs Base"]
            st.dataframe(
                display_stress.style.format(
                    {
                        "Weight": "{:.0%}",
                        "Total ECL": "${:,.0f}",
                        "Coverage (%)": "{:.2f}%",
                        "Buffer vs Base": "${:,.0f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    # -------------------------------------------------------------------------
    # 4. Tab 3 — Model Validation & Feature Drivers
    # -------------------------------------------------------------------------
    with tab3:
        st.subheader("Day-1 Origination Feature Drivers & Out-of-Time Model Validation")
        v_left, v_right = st.columns([1.05, 1.15])

        with v_left:
            top10_iv = iv_df.sort_values("iv", ascending=False).head(10).iloc[::-1]
            fig_iv = px.bar(
                top10_iv,
                x="iv",
                y="feature",
                orientation="h",
                color="dtype",
                color_discrete_map={"numeric": "#2563EB", "categorical": "#10B981"},
                text=[f"{v:.4f}" for v in top10_iv["iv"]],
                title="Top 10 Day-1 Features by Information Value (Train 2012–2016)",
            )
            fig_iv.update_traces(textposition="outside")
            fig_iv.update_yaxes(categoryorder="total ascending")
            fig_iv.update_layout(
                xaxis_title="Information Value (IV)",
                yaxis_title="",
                xaxis=dict(range=[0, top10_iv["iv"].max() * 1.18]),
                legend_title="Feature Type",
                height=440,
                margin=dict(t=60, b=40, l=20, r=30),
            )
            st.plotly_chart(fig_iv, width="stretch")

        with v_right:
            oot_cmp = PHASE2_VALIDATION_METRICS[
                PHASE2_VALIDATION_METRICS["Split"] == "OOT (2018)"
            ].melt(
                id_vars=["Model"],
                value_vars=["ROC-AUC", "Gini", "KS"],
                var_name="Metric",
                value_name="Score",
            )
            fig_cmp = px.bar(
                oot_cmp,
                x="Metric",
                y="Score",
                color="Model",
                barmode="group",
                text=[f"{v:.4f}" for v in oot_cmp["Score"]],
                color_discrete_map={
                    "Champion (WoE LogReg)": "#64748B",
                    "Challenger (LightGBM)": "#2563EB",
                },
                title="OOT (2018) Discrimination: Champion vs. Challenger",
            )
            fig_cmp.update_traces(textposition="outside")
            fig_cmp.update_layout(
                yaxis=dict(range=[0, 0.82]),
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.2,
                    xanchor="center",
                    x=0.5,
                    title_text="",
                ),
                height=440,
                margin=dict(t=55, b=75, l=30, r=20),
            )
            st.plotly_chart(fig_cmp, width="stretch")

        st.markdown("**Champion (WoE Logistic Regression) vs. Challenger (LightGBM) — Full Validation & PSI Summary**")
        st.dataframe(
            PHASE2_VALIDATION_METRICS.style.format(
                {
                    "Rows": "{:,}",
                    "Default Rate (%)": "{:.2f}%",
                    "ROC-AUC": "{:.4f}",
                    "Gini": "{:.4f}",
                    "KS": "{:.4f}",
                    "PSI vs Train": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        with st.expander("View All 63 Evaluated Day-1 Features (IV Summary)"):
            st.dataframe(
                iv_df.style.format({"iv": "{:.4f}", "missing_rate": "{:.2%}"}),
                width="stretch",
                hide_index=True,
            )


if __name__ == "__main__":
    main()
