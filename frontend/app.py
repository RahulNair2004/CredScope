import os
import requests
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# FastAPI base URL 
API_URL = os.getenv("CREDSCOPE_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="CredScope AI | Credit Risk & Explainability",
    layout="wide",
)

#  Sidebar: Live Backend Status & Model Info
st.sidebar.title("CredScope AI")
st.sidebar.caption("2-Year Borrower Delinquency Decision Support")

try:
    health_resp = requests.get(f"{API_URL}/health", timeout=3)
    if health_resp.status_code == 200:
        health_data = health_resp.json()
        st.sidebar.success("FastAPI Backend: Connected")
        st.sidebar.markdown(f"**Model:** `{health_data.get('model')}`")
        st.sidebar.markdown(f"**Decision Threshold:** `{health_data.get('threshold')}`")
    else:
        st.sidebar.error("FastAPI Backend: Error")
except requests.exceptions.RequestException:
    st.sidebar.error("FastAPI Backend: Offline")
    st.sidebar.info("Start API with:\n`uvicorn api.main:app --reload`")

st.sidebar.markdown("---")
st.sidebar.info(
    "**Disclaimer:** Research & decision-support prototype trained on historical US consumer credit data (*Give Me Some Credit*). Not a standalone automated lending decision."
)

# Main Header & Navigation Tabs 
st.title("CredScope AI — Borrower Credit Risk Dashboard")
tab_assess, tab_overview = st.tabs(["Borrower Risk Assessment", "Model Overview & Metrics"])

# TAB 1: Interactive Borrower Scoring + SHAP
with tab_assess:
    st.subheader("Enter Borrower Application Details")

    with st.form("borrower_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Borrower Age (Years)", min_value=18, max_value=120, value=34)
            income_missing = st.checkbox("Monthly Income Not Reported (Missing)", value=False)
            monthly_income = st.number_input(
                "Monthly Income ($)",
                min_value=0.0,
                value=4200.0,
                step=100.0,
                disabled=income_missing,
            )
            deps_missing = st.checkbox("Dependents Not Reported (Missing)", value=False)
            dependents = st.number_input(
                "Number of Dependents",
                min_value=0,
                max_value=20,
                value=2,
                disabled=deps_missing,
            )

        with col2:
            util = st.number_input(
                "Revolving Credit Utilization Ratio",
                min_value=0.0,
                max_value=50.0,
                value=0.85,
                step=0.05,
                help="Balance divided by credit limit (e.g., 0.85 = 85% utilized)",
            )
            debt_ratio = st.number_input(
                "Debt-to-Income Ratio",
                min_value=0.0,
                value=0.45,
                step=0.05,
                help="Monthly debt payments divided by gross monthly income",
            )
            open_lines = st.number_input(
                "Open Credit Lines & Loans", min_value=0, max_value=60, value=6
            )
            real_estate = st.number_input(
                "Real Estate Loans / Mortgages", min_value=0, max_value=30, value=1
            )

        with col3:
            past_30_59 = st.number_input(
                "Times 30–59 Days Past Due", min_value=0, max_value=98, value=2
            )
            past_60_89 = st.number_input(
                "Times 60–89 Days Past Due", min_value=0, max_value=98, value=0
            )
            past_90 = st.number_input(
                "Times 90+ Days Late", min_value=0, max_value=98, value=1
            )
            top_n = st.slider("Top SHAP Factors to Display", min_value=3, max_value=10, value=5)

        submitted = st.form_submit_button("Evaluate Delinquency Risk", type="primary")

    if submitted:
        payload = {
            "RevolvingUtilizationOfUnsecuredLines": float(util),
            "age": int(age),
            "NumberOfTime30-59DaysPastDueNotWorse": int(past_30_59),
            "DebtRatio": float(debt_ratio),
            "MonthlyIncome": None if income_missing else float(monthly_income),
            "NumberOfOpenCreditLinesAndLoans": int(open_lines),
            "NumberOfTimes90DaysLate": int(past_90),
            "NumberRealEstateLoansOrLines": int(real_estate),
            "NumberOfTime60-89DaysPastDueNotWorse": int(past_60_89),
            "NumberOfDependents": None if deps_missing else int(dependents),
        }

        try:
            response = requests.post(
                f"{API_URL}/explain", params={"top_n": top_n}, json=payload, timeout=10
            )
            if response.status_code != 200:
                st.error(f"API Error ({response.status_code}): {response.text}")
            else:
                result = response.json()
                prob = result["delinquency_probability"]
                risk_cat = result["risk_category"]
                review_req = result["review_required"]
                thresh = result["threshold_used"]

                st.markdown("---")
                st.subheader("Risk Assessment Result")

                # KPI Summary Cards
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("2-Year Delinquency Probability", f"{prob * 100:.2f}%")
                k2.metric("Risk Classification", risk_cat)
                k3.metric("Manual Underwriting Review", "Required" if review_req else "Not Required")
                k4.metric("Calibrated Cutoff Threshold", f"{thresh * 100:.1f}%")

                if review_req:
                    st.error(
                        f"**High-Risk Alert:** Predicted delinquency probability ({prob * 100:.2f}%) "
                        f"exceeds the calibrated threshold ({thresh * 100:.1f}%). Recommend secondary analyst review."
                    )
                else:
                    st.success(
                        f"**Lower-Risk Profile:** Predicted delinquency probability ({prob * 100:.2f}%) "
                        f"is below the calibrated threshold ({thresh * 100:.1f}%)."
                    )

                # SHAP Explanation Visualization + Table
                st.subheader("Why Did the Model Make This Decision? (SHAP Explanations)")
                factors = result["top_influential_features"]
                df_shap = pd.DataFrame(factors)

                chart_col, table_col = st.columns([1.2, 1])

                with chart_col:
                    df_plot = df_shap.iloc[::-1]  # Top factor at top of horizontal bar chart
                    colors = ["#d9534f" if val > 0 else "#2e7d32" for val in df_plot["shap_impact"]]

                    fig, ax = plt.subplots(figsize=(7, 4))
                    ax.barh(df_plot["feature"], df_plot["shap_impact"], color=colors)
                    ax.axvline(0, color="black", linewidth=0.8)
                    ax.set_xlabel("SHAP Impact on Log-Odds (+ Increases Risk | - Reduces Risk)")
                    ax.set_title("Top Contributing Borrower Features")
                    ax.grid(axis="x", alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig)

                with table_col:
                    display_df = df_shap[["feature", "value", "shap_impact", "effect"]].rename(
                        columns={
                            "feature": "Feature",
                            "value": "Borrower Value",
                            "shap_impact": "SHAP Impact",
                            "effect": "Direction",
                        }
                    )
                    st.dataframe(display_df, use_container_width=True, hide_index=True)

        except requests.exceptions.RequestException as err:
            st.error(f"Could not connect to FastAPI backend at `{API_URL}`: {err}")

# TAB 2: Model Architecture & Test Metrics
with tab_overview:
    st.subheader("CredScope ML Engine Summary")
    st.markdown(
        """
        * **Objective:** Predict the probability that a borrower experiences **serious delinquency (90+ days past due)** within the next 24 months.
        * **Model Architecture:** `XGBClassifier` with class-imbalance weighting (`scale_pos_weight`) wrapped in a leak-free `ColumnTransformer` preprocessing pipeline and calibrated via **Sigmoid Calibration (`CalibratedClassifierCV`)**.
        * **Key Engineered Signals:** `TotalPastDueCount`, `HasPastDelinquency`, `SevereDelinquency`, `IncomeMissing`, `ZeroIncome`, `age_group` brackets, and `EstimatedMonthlyDebt`.
        """
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test ROC-AUC", "0.8692")
    m2.metric("Test PR-AUC", "0.4032", help="~6x lift over 6.7% baseline delinquency prevalence")
    m3.metric("Calibrated Brier Score", "0.0493", help="Improved from 0.1408 raw XGBoost")
    m4.metric("F1-Score (at Threshold)", "0.4458")
