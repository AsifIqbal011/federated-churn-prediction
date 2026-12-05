"""
Streamlit Web UI for Profit-Aware Federated Customer Churn Prediction.
Supports:
  1. Single-customer prediction with e-Profits, KM TRR survival, StateCoreFed/AFP
     client breakdown, retention priority, recommended action, and SHAP drivers.
  2. Bulk CSV / Excel upload with batch scoring, priority segmentation, conditional
     evaluation + fairness gaps (when Churn Value is present), and CSV/Excel export.
  3. Research benchmark summary & live Kaplan-Meier survival curve.
"""

from __future__ import annotations

import io
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from inference import (
    DEFAULT_BUSINESS_PARAMS,
    FEATURE_OPTIONS,
    OBJECTIVE_PRESETS,
    RAW_FEATURE_COLS,
    compute_batch_evaluation,
    configure_tabpfn_token,
    explain_single_customer_shap,
    get_available_methods,
    load_bundle,
    score_customers,
)

BUNDLE_PATH = os.path.join("artifacts", "notebook_inference_bundle.joblib")

BANGLADESH_CITIES: List[str] = [
    "Dhaka", "Chattogram", "Chittagong", "Sylhet", "Rajshahi", "Khulna",
    "Barishal", "Rangpur", "Mymensingh", "Cumilla", "Narayanganj", "Gazipur",
    "Cox's Bazar", "Bogura", "Jessore", "Dinajpur", "Tangail", "Narsingdi",
    "Savar", "Tongi", "Feni", "Brahmanbaria", "Noakhali", "Kushtia",
    "Pabna", "Sirajganj", "Faridpur", "Jamalpur", "Satkhira", "Chapainawabganj",
]

st.set_page_config(
    page_title="FedRetain: Profit-Aware Federated Churn Framework",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading federated models and Kaplan–Meier curve...")
def get_bundle() -> Dict[str, Any]:
    if not os.path.exists(BUNDLE_PATH):
        raise FileNotFoundError(
            f"Model bundle not found at '{BUNDLE_PATH}'. Run `python build_bundle.py` first."
        )
    return load_bundle(BUNDLE_PATH)


def _read_tabpfn_secret() -> bool:
    token = None
    try:
        if "TABPFN_TOKEN" in st.secrets:
            token = st.secrets["TABPFN_TOKEN"]
    except Exception:
        token = None
    return configure_tabpfn_token(token)


def _build_sample_bulk_df(bundle: Dict[str, Any]) -> pd.DataFrame:
    """Create a balanced representative sample (50 non-churn + 50 churn real rows from Excel if present)."""
    if os.path.exists("Telco_customer_churn.xlsx"):
        df = pd.read_excel("Telco_customer_churn.xlsx")
        cols = [c for c in RAW_FEATURE_COLS + ["CLTV", "Churn Value", "Churn Reason"] if c in df.columns]
        if "Churn Value" in df.columns:
            neg = df[df["Churn Value"] == 0][cols]
            pos = df[df["Churn Value"] == 1][cols]
            s_neg = neg.sample(n=min(50, len(neg)), random_state=42)
            s_pos = pos.sample(n=min(50, len(pos)), random_state=42)
            return pd.concat([s_neg, s_pos], ignore_index=True)
        return df[cols].sample(n=min(100, len(df)), random_state=42).reset_index(drop=True)

    rows = [
        {
            "City": "Los Angeles", "Gender": "Female", "Senior Citizen": "No",
            "Partner": "No", "Dependents": "No", "Tenure Months": 4,
            "Phone Service": "Yes", "Multiple Lines": "No",
            "Internet Service": "Fiber optic", "Online Security": "No",
            "Online Backup": "No", "Device Protection": "No", "Tech Support": "No",
            "Streaming TV": "Yes", "Streaming Movies": "Yes",
            "Contract": "Month-to-month", "Paperless Billing": "Yes",
            "Payment Method": "Electronic check",
            "Monthly Charges": 95.5, "Total Charges": 382.0, "CLTV": 5200.0,
        },
        {
            "City": "San Diego", "Gender": "Male", "Senior Citizen": "No",
            "Partner": "Yes", "Dependents": "Yes", "Tenure Months": 58,
            "Phone Service": "Yes", "Multiple Lines": "Yes",
            "Internet Service": "DSL", "Online Security": "Yes",
            "Online Backup": "Yes", "Device Protection": "Yes", "Tech Support": "Yes",
            "Streaming TV": "No", "Streaming Movies": "No",
            "Contract": "Two year", "Paperless Billing": "No",
            "Payment Method": "Bank transfer (automatic)",
            "Monthly Charges": 64.0, "Total Charges": 3712.0, "CLTV": 5800.0,
        },
        {
            "City": "San Francisco", "Gender": "Female", "Senior Citizen": "Yes",
            "Partner": "No", "Dependents": "No", "Tenure Months": 11,
            "Phone Service": "Yes", "Multiple Lines": "Yes",
            "Internet Service": "Fiber optic", "Online Security": "No",
            "Online Backup": "Yes", "Device Protection": "No", "Tech Support": "No",
            "Streaming TV": "Yes", "Streaming Movies": "No",
            "Contract": "Month-to-month", "Paperless Billing": "Yes",
            "Payment Method": "Electronic check",
            "Monthly Charges": 89.0, "Total Charges": 979.0, "CLTV": 4100.0,
        },
        {
            "City": "Sacramento", "Gender": "Male", "Senior Citizen": "No",
            "Partner": "Yes", "Dependents": "No", "Tenure Months": 26,
            "Phone Service": "Yes", "Multiple Lines": "No",
            "Internet Service": "DSL", "Online Security": "Yes",
            "Online Backup": "No", "Device Protection": "Yes", "Tech Support": "No",
            "Streaming TV": "No", "Streaming Movies": "No",
            "Contract": "One year", "Paperless Billing": "No",
            "Payment Method": "Credit card (automatic)",
            "Monthly Charges": 55.2, "Total Charges": 1435.2, "CLTV": 4650.0,
        },
        {
            "City": "Fresno", "Gender": "Female", "Senior Citizen": "No",
            "Partner": "Yes", "Dependents": "Yes", "Tenure Months": 68,
            "Phone Service": "Yes", "Multiple Lines": "No",
            "Internet Service": "No", "Online Security": "No internet service",
            "Online Backup": "No internet service", "Device Protection": "No internet service",
            "Tech Support": "No internet service", "Streaming TV": "No internet service",
            "Streaming Movies": "No internet service",
            "Contract": "Two year", "Paperless Billing": "No",
            "Payment Method": "Mailed check",
            "Monthly Charges": 20.5, "Total Charges": 1394.0, "CLTV": 3900.0,
        },
    ]
    return pd.DataFrame(rows)


def _df_to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Churn_Predictions")
    return buf.getvalue()


def main() -> None:
    try:
        bundle = get_bundle()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    has_tabpfn_token = _read_tabpfn_secret()
    has_tabpfn_models = bool(bundle["local_models"].get("TabPFN"))
    include_tabpfn = has_tabpfn_models and has_tabpfn_token
    available_methods = get_available_methods(bundle, include_tabpfn=include_tabpfn)

    # ── Header ────────────────────────────────────────────────────────────────
    st.title("📊 FedRetain: A Profit-Aware Federated Decision Framework Balancing Fairness, and Explainability in Customer Retention")
    st.markdown(
        "Cross-silo federated decision-support system trained across **3 non-IID California geographic regional silos** "
        "(`Central_Region`, `NorCal_BayArea`, `SoCal_Metro`) with **StateCoreFed** & **AdaptiveFedProfit** aggregation, "
        "**Kaplan–Meier TRR e-Profits**, **fairness evaluation**, and **SHAP explainability**."
    )

    # ── Sidebar Controls ──────────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Decision Configuration")

        preset_names = list(OBJECTIVE_PRESETS.keys()) + ["Custom Configuration"]
        selected_preset = st.selectbox("Operating Objective (Table 5.2)", preset_names, index=0)

        if selected_preset != "Custom Configuration":
            preset = OBJECTIVE_PRESETS[selected_preset]
            target_method = preset["method"]
            if target_method not in available_methods:
                target_method = preset.get("fallback_method", available_methods[0])
                st.info(
                    f"`{preset['method']}` requires TabPFN API models; "
                    f"using local `{target_method}` instead."
                )
            method_name = target_method
            threshold = float(preset["threshold"])
            st.caption(preset["description"])
            st.markdown(f"**Model:** `{method_name}`  \n**Threshold:** `{threshold:.2f}`")
        else:
            default_idx = available_methods.index("XGBoost_StateCoreFed") if "XGBoost_StateCoreFed" in available_methods else 0
            method_name = st.selectbox("Federated Model & Strategy", available_methods, index=default_idx)
            threshold = st.slider("Decision Threshold", min_value=0.25, max_value=0.91, value=0.30, step=0.01)

        with st.expander("💰 Business & e-Profits Parameters", expanded=False):
            retention_rate = st.slider("Assumed Retention Rate", 0.10, 0.90, float(DEFAULT_BUSINESS_PARAMS["retention_rate"]), 0.05)
            campaign_cost = st.number_input("Campaign Contact Cost ($)", min_value=0.0, max_value=1000.0, value=float(DEFAULT_BUSINESS_PARAMS["campaign_cost"]), step=10.0)
            eprofit_margin = st.slider("e-Profits Margin (M)", 0.05, 0.80, float(DEFAULT_BUSINESS_PARAMS["eprofit_margin"]), 0.05)
            eprofit_cpo = st.slider("Offer Cost Ratio (CPO)", 0.01, 0.50, float(DEFAULT_BUSINESS_PARAMS["eprofit_cpo"]), 0.01)
            ret_mode = st.radio("Retention Probability Mode", ["TRR", "ARR"], index=0, help="TRR = Kaplan–Meier tenure-conditioned retention rate; ARR = training average retention rate.")

        params = dict(DEFAULT_BUSINESS_PARAMS)
        params.update(
            {
                "retention_rate": retention_rate,
                "campaign_cost": campaign_cost,
                "eprofit_margin": eprofit_margin,
                "eprofit_cpo": eprofit_cpo,
                "eprofit_retention_mode": ret_mode,
            }
        )

        st.divider()
        st.caption(
            "Loaded local client models: "
            + ", ".join(m for m in ("CatBoost", "XGBoost", "LightGBM", "TabPFN") if bundle["local_models"].get(m) and (m != "TabPFN" or include_tabpfn))
        )

    tab_single, tab_bulk, tab_bench = st.tabs(
        ["👤 Single Customer Prediction", "📂 Bulk CSV / Excel Upload", "📈 Research Benchmarks"]
    )

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1 — SINGLE CUSTOMER PREDICTION
    # ══════════════════════════════════════════════════════════════════════════
    with tab_single:
        st.subheader("Enter Customer Profile")
        st.caption(
            "Only the **8 highest-impact predictors** are shown below. "
            "`Total Charges` is auto-calculated (`Tenure × Monthly Charges`) and secondary fields use realistic defaults unless customized in **Optional Details**."
        )
        dataset_cities: List[str] = bundle.get("city_options", ["Los Angeles"])
        bd_set = set(BANGLADESH_CITIES)
        cities: List[str] = sorted(BANGLADESH_CITIES) + [c for c in dataset_cities if c not in bd_set]
        default_city_idx = cities.index("Los Angeles") if "Los Angeles" in cities else 0
        default_cltv = float(bundle.get("cltv_median_train", 4527.0))

        with st.form("single_customer_form"):
            r1c1, r1c2, r1c3, r1c4 = st.columns(4)
            with r1c1:
                contract = st.selectbox("Contract", FEATURE_OPTIONS["Contract"])
            with r1c2:
                tenure = st.number_input("Tenure Months", min_value=0, max_value=72, value=8, step=1)
            with r1c3:
                monthly = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=500.0, value=95.0, step=1.0)
            with r1c4:
                dependents = st.selectbox("Dependents", FEATURE_OPTIONS["Dependents"])

            r2c1, r2c2, r2c3, r2c4 = st.columns(4)
            with r2c1:
                internet = st.selectbox("Internet Service", FEATURE_OPTIONS["Internet Service"])
            with r2c2:
                online_sec = st.selectbox("Online Security", FEATURE_OPTIONS["Online Security"])
            with r2c3:
                tech_sup = st.selectbox("Tech Support", FEATURE_OPTIONS["Tech Support"])
            with r2c4:
                payment = st.selectbox("Payment Method", FEATURE_OPTIONS["Payment Method"])

            with st.expander("➕ Optional Details (Demographics, Add-ons, CLTV & Total Charges)", expanded=False):
                o1, o2, o3 = st.columns(3)
                with o1:
                    cltv = st.number_input(
                        "CLTV ($)",
                        min_value=0.0,
                        max_value=20000.0,
                        value=round(default_cltv, 0),
                        step=50.0,
                        help="Customer Lifetime Value used for profit weighting & evaluation (never leaked to models).",
                    )
                    total = st.number_input(
                        "Total Charges ($ — 0 = auto)",
                        min_value=0.0,
                        max_value=25000.0,
                        value=0.0,
                        step=10.0,
                        help="Leave at 0 to auto-compute Tenure Months × Monthly Charges.",
                    )
                    city = st.selectbox("City", cities, index=default_city_idx)
                    paperless = st.selectbox("Paperless Billing", FEATURE_OPTIONS["Paperless Billing"])
                with o2:
                    gender = st.selectbox("Gender", FEATURE_OPTIONS["Gender"])
                    senior = st.selectbox("Senior Citizen", FEATURE_OPTIONS["Senior Citizen"])
                    partner = st.selectbox("Partner", FEATURE_OPTIONS["Partner"])
                    phone = st.selectbox("Phone Service", FEATURE_OPTIONS["Phone Service"])
                with o3:
                    mult_lines = st.selectbox("Multiple Lines", FEATURE_OPTIONS["Multiple Lines"])
                    online_bak = st.selectbox("Online Backup", FEATURE_OPTIONS["Online Backup"])
                    dev_prot = st.selectbox("Device Protection", FEATURE_OPTIONS["Device Protection"])
                    stream_tv = st.selectbox("Streaming TV", FEATURE_OPTIONS["Streaming TV"])
                    stream_mov = st.selectbox("Streaming Movies", FEATURE_OPTIONS["Streaming Movies"])

            submitted = st.form_submit_button("🔮 Predict Churn & Profit Impact", type="primary", use_container_width=True)

        if submitted:
            effective_total = float(total) if total > 0 else round(float(tenure) * float(monthly), 2)
            if internet == "No":
                online_sec = "No internet service"
                online_bak = "No internet service"
                dev_prot = "No internet service"
                tech_sup = "No internet service"
                stream_tv = "No internet service"
                stream_mov = "No internet service"

            customer_row = pd.DataFrame(
                [
                    {
                        "City": city,
                        "Gender": gender,
                        "Senior Citizen": senior,
                        "Partner": partner,
                        "Dependents": dependents,
                        "Tenure Months": tenure,
                        "Phone Service": phone,
                        "Multiple Lines": mult_lines,
                        "Internet Service": internet,
                        "Online Security": online_sec,
                        "Online Backup": online_bak,
                        "Device Protection": dev_prot,
                        "Tech Support": tech_sup,
                        "Streaming TV": stream_tv,
                        "Streaming Movies": stream_mov,
                        "Contract": contract,
                        "Paperless Billing": paperless,
                        "Payment Method": payment,
                        "Monthly Charges": monthly,
                        "Total Charges": effective_total,
                        "CLTV": cltv,
                    }
                ]
            )

            scored, breakdown, _ = score_customers(
                customer_row, bundle, method_name, threshold, params=params, include_tabpfn=include_tabpfn
            )
            res = scored.iloc[0]

            st.divider()
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Churn Probability", f"{res['Churn_Probability']*100:.2f}%", f"Threshold {threshold*100:.0f}%")
            k2.metric("Decision", "⚠️ CHURN RISK" if res["Predicted_Churn"] == 1 else "✅ RETAIN", f"Priority: {res['Retention_Priority']}")
            k3.metric("Standard Expected Profit", f"${res['Expected_Profit']:,.2f}")
            k4.metric("Expected e-Profit (TRR)", f"${res['Expected_EProfit']:,.2f}")

            st.info(f"**Recommended Action:** {res['Recommended_Action']}")

            col_fin, col_fed = st.columns(2)
            with col_fin:
                st.markdown("#### 💵 e-Profits & Kaplan–Meier Survival Details")
                fin_df = pd.DataFrame(
                    [
                        ("KM Survival Prob S(t)", f"{res['KM_Survival_Prob']:.4f}"),
                        ("Retention Prob (TRR / ARR)", f"{res['TRR_Retention_Prob']:.4f}"),
                        ("Estimated e-Profit CLV", f"${res['EProfit_CLV']:,.2f}"),
                        ("Offer Cost (C_offer)", f"${res['EProfit_Offer_Cost']:,.2f}"),
                        ("Contact Cost (c0 + c1·MR)", f"${res['EProfit_Contact_Cost']:,.2f}"),
                        ("Total Intervention Cost", f"${res['Total_Intervention_Cost']:,.2f}"),
                        ("Standard Expected Profit", f"${res['Expected_Profit']:,.2f}"),
                        ("Net Expected e-Profit", f"${res['Expected_EProfit']:,.2f}"),
                    ],
                    columns=["Metric", "Value"],
                )
                st.dataframe(fin_df, hide_index=True, use_container_width=True)

            with col_fed:
                st.markdown("#### 🌐 Federated Geographic Silo Breakdown")
                bd_rows = [
                    {
                        "Base Model": b["Base_Model"],
                        "Strategy": b["Strategy"],
                        "Client": f"Client {b['Client_ID']}",
                        "Regional Silo": b.get("Region_Name", f"Client {b['Client_ID']}"),
                        "Aggregation Weight": round(float(b["Aggregation_Weight"]), 4),
                        "Client Churn Prob": round(float(b["Probabilities"][0]), 4),
                    }
                    for b in breakdown
                ]
                bd_df = pd.DataFrame(bd_rows)
                st.dataframe(bd_df, hide_index=True, use_container_width=True)

            st.markdown("#### 🔍 Local Explainability (Federated SHAP Feature Drivers)")
            shap_df = explain_single_customer_shap(customer_row, method_name, bundle, top_k=10)
            if shap_df is not None and not shap_df.empty:
                plot_df = shap_df.sort_values("SHAP_Contribution", ascending=True)
                fig_shap = px.bar(
                    plot_df,
                    x="SHAP_Contribution",
                    y="Feature",
                    color="Direction",
                    orientation="h",
                    hover_data=["Customer_Value"],
                    color_discrete_map={
                        "Increases Churn Risk": "#d62728",
                        "Reduces Churn Risk": "#1f77b4",
                    },
                    title="Top 10 Features Driving This Customer's Prediction",
                )
                fig_shap.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_shap, use_container_width=True)
            else:
                st.caption("SHAP explanation unavailable.")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2 — BULK CSV / EXCEL UPLOAD
    # ══════════════════════════════════════════════════════════════════════════
    with tab_bulk:
        st.subheader("Bulk Customer Scoring (CSV / Excel)")
        st.markdown(
            "Upload a `.csv` or `.xlsx` file containing customer records. "
            "If `Churn Value` is included, the app will also compute **accuracy, recall, F1, ROC-AUC, realized profits, and fairness gaps**."
        )

        sample_df = _build_sample_bulk_df(bundle)
        dl_col, demo_col = st.columns([1, 1])
        with dl_col:
            st.download_button(
                "⬇️ Download Sample CSV Template",
                data=sample_df.to_csv(index=False).encode("utf-8"),
                file_name="sample_telco_customers.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with demo_col:
            run_demo = st.button("⚡ Run Built-In Demo Batch", use_container_width=True)

        uploaded = st.file_uploader("Upload Customer Data (.csv or .xlsx)", type=["csv", "xlsx"])

        bulk_df = None
        if uploaded is not None:
            if uploaded.name.lower().endswith(".csv"):
                bulk_df = pd.read_csv(uploaded)
            else:
                bulk_df = pd.read_excel(uploaded)
        elif run_demo:
            bulk_df = sample_df

        if bulk_df is not None:
            if len(bulk_df) == 0:
                st.warning("Uploaded file has 0 rows.")
            else:
                with st.spinner(f"Scoring {len(bulk_df):,} customers with `{method_name}`..."):
                    scored_df, _, warns = score_customers(
                        bulk_df, bundle, method_name, threshold, params=params, include_tabpfn=include_tabpfn
                    )

                for w in warns:
                    st.warning(w)

                # KPI Summary
                n_total = len(scored_df)
                n_churn = int(scored_df["Predicted_Churn"].sum())
                n_high = int((scored_df["Retention_Priority"] == "High").sum())
                n_med = int((scored_df["Retention_Priority"] == "Medium").sum())
                n_low = int((scored_df["Retention_Priority"] == "Low").sum())

                b1, b2, b3, b4, b5 = st.columns(5)
                b1.metric("Customers Scored", f"{n_total:,}")
                b2.metric("Predicted Churners", f"{n_churn:,}", f"{(n_churn / n_total)*100:.1f}%")
                b3.metric("High / Med / Low", f"{n_high} / {n_med} / {n_low}")
                b4.metric("Total Expected Profit", f"${scored_df['Expected_Profit'].sum():,.0f}")
                b5.metric("Total Expected e-Profit", f"${scored_df['Expected_EProfit'].sum():,.0f}")

                # Visuals
                ch1, ch2 = st.columns(2)
                with ch1:
                    prio_summary = (
                        scored_df.groupby("Retention_Priority", as_index=False)
                        .agg(
                            Customers=("Churn_Probability", "count"),
                            Mean_Churn_Prob=("Churn_Probability", "mean"),
                            Total_Expected_EProfit=("Expected_EProfit", "sum"),
                        )
                    )
                    fig_prio = px.bar(
                        prio_summary,
                        x="Retention_Priority",
                        y="Customers",
                        color="Retention_Priority",
                        text="Customers",
                        color_discrete_map={"High": "#d62728", "Medium": "#ff7f0e", "Low": "#2ca02c"},
                        title="Customer Retention Priority Segmentation",
                    )
                    fig_prio.update_layout(height=340, showlegend=False)
                    st.plotly_chart(fig_prio, use_container_width=True)

                with ch2:
                    fig_hist = px.histogram(
                        scored_df,
                        x="Churn_Probability",
                        nbins=25,
                        color="Prediction_Label",
                        color_discrete_map={"Churn": "#d62728", "Retain": "#1f77b4"},
                        title="Churn Probability Distribution",
                    )
                    fig_hist.add_vline(x=threshold, line_dash="dash", line_color="black", annotation_text=f"thr={threshold:.2f}")
                    fig_hist.update_layout(height=340)
                    st.plotly_chart(fig_hist, use_container_width=True)

                # Conditional Evaluation & Fairness (when Churn Value is present)
                eval_res = compute_batch_evaluation(scored_df, params)
                if eval_res is not None:
                    with st.expander("📏 Ground-Truth Evaluation & Fairness Analysis (from uploaded `Churn Value`)", expanded=True):
                        e1, e2, e3, e4, e5, e6 = st.columns(6)
                        e1.metric("Accuracy", f"{eval_res['Accuracy']*100:.2f}%")
                        e2.metric("Recall", f"{eval_res['Recall']*100:.2f}%")
                        e3.metric("F1 Score", f"{eval_res['F1']:.4f}")
                        e4.metric("ROC-AUC", f"{eval_res['ROC_AUC']:.4f}" if eval_res["ROC_AUC"] is not None else "N/A")
                        e5.metric("Realized Profit", f"${eval_res['Realized_Total_Profit']:,.0f}")
                        e6.metric("Realized e-Profits", f"${eval_res['Realized_EProfit_Total']:,.0f}")

                        f1_col, f2_col = st.columns(2)
                        with f1_col:
                            fair_df = pd.DataFrame(
                                [
                                    {"Attribute": "Gender", **eval_res["Gender_Fairness"]},
                                    {"Attribute": "Senior Citizen", **eval_res["Senior_Fairness"]},
                                ]
                            )
                            st.markdown(f"**Fairness Gaps (Average Fairness Gap: `{eval_res['Avg_Fairness_Gap']:.4f}`)**")
                            st.dataframe(fair_df, hide_index=True, use_container_width=True)
                        with f2_col:
                            cm = eval_res["Confusion_Matrix"]
                            cm_df = pd.DataFrame(
                                cm,
                                index=["Actual Retain (0)", "Actual Churn (1)"],
                                columns=["Pred Retain (0)", "Pred Churn (1)"],
                            )
                            st.markdown("**Confusion Matrix**")
                            st.dataframe(cm_df, use_container_width=True)

                # Priority table & Downloads
                st.markdown("#### 📋 Retention Priority List")
                prio_filter = st.multiselect(
                    "Filter by Retention Priority",
                    ["High", "Medium", "Low"],
                    default=["High", "Medium", "Low"],
                )
                view_df = (
                    scored_df[scored_df["Retention_Priority"].isin(prio_filter)]
                    .sort_values(["Expected_EProfit", "Churn_Probability"], ascending=[False, False])
                )
                st.dataframe(view_df, use_container_width=True, height=360)

                ex1, ex2 = st.columns(2)
                with ex1:
                    st.download_button(
                        "⬇️ Download Full Results (CSV)",
                        data=scored_df.to_csv(index=False).encode("utf-8"),
                        file_name="federated_churn_predictions.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                with ex2:
                    st.download_button(
                        "⬇️ Download Full Results (Excel .xlsx)",
                        data=_df_to_excel_bytes(scored_df),
                        file_name="federated_churn_predictions.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 3 — RESEARCH BENCHMARKS
    # ══════════════════════════════════════════════════════════════════════════
    with tab_bench:
        st.subheader("FedRetain Research Summary & Benchmarks (IBM Telco Geographic Cross-Silo)")
        st.markdown(
            "Results from **FedRetain: A Profit-Aware Federated Decision Framework Balancing Fairness, and Explainability in Customer Retention** "
            "(7,043 raw customers, 27 zero-leakage features, **3 real geographic non-IID silos** partitioned by Latitude with strictly per-silo SMOTENC)."
        )

        if "client_summary_df" in bundle:
            st.markdown("#### Geographic Cross-Silo Partitioning (Non-IID Regional Clients)")
            st.dataframe(bundle["client_summary_df"], hide_index=True, use_container_width=True)

        r1, r2 = st.columns(2)
        with r1:
            st.markdown("#### Objective-Based Optimal Configurations (v4 Notebook)")
            t_v4 = pd.DataFrame(
                [
                    ["Profit-Optimized", "XGBoost_StateCoreFed", 0.30, 0.8127, 0.9344, 0.8330, "$1,209,261", "$592,130"],
                    ["e-Profits-Optimized (TRR)", "XGBoost_StateCoreFed", 0.30, 0.8127, 0.9344, 0.8330, "$1,209,261", "$592,130"],
                    ["Accuracy-Optimized (Peak)", "SoftVoting_AdaptiveFedProfit", 0.46, 0.8764, 0.8610, 0.8745, "$1,112,810", "~$541,308"],
                    ["Fairness-Constrained", "TabPFN_StateCoreFed", 0.30, 0.8649, 0.8726, 0.8659, "$1,124,704", "$558,464"],
                    ["Dynamic-Balanced", "XGBoost_StateCoreFed", 0.30, 0.8127, 0.9344, 0.8330, "$1,209,261", "$592,130"],
                ],
                columns=["Objective", "Method", "Threshold", "Accuracy", "Recall", "F1", "Total Profit", "e-Profits"],
            )
            st.dataframe(t_v4, hide_index=True, use_container_width=True)
            st.caption(
                "Note: Accuracy-Optimized e-Profits (~$541,308) is approximated from the 1,036-row balanced test e-Profits/Total-Profit ratio (0.4864)."
            )

            st.markdown("#### Active Bundle Silo Validation Metrics")
            cols_show = [c for c in ["Model", "Client_ID", "Region_Name", "Accuracy", "Recall", "F1", "ROC_AUC", "Avg_Fairness_Gap"] if c in bundle["client_model_metrics_df"].columns]
            st.dataframe(
                bundle["client_model_metrics_df"][cols_show].round(4),
                hide_index=True,
                use_container_width=True,
            )

        with r2:
            st.markdown("#### Kaplan–Meier Survival Curve (Used for TRR e-Profits)")
            km_df = bundle["km_survival_table"]
            fig_km = go.Figure()
            fig_km.add_trace(
                go.Scatter(
                    x=km_df["Tenure_Month"],
                    y=km_df["Survival_Prob"],
                    mode="lines",
                    line=dict(color="#1f77b4", width=3),
                    name="S(t) Survival Probability",
                )
            )
            fig_km.update_layout(
                xaxis_title="Tenure (Months)",
                yaxis_title="Estimated Survival Probability S(t)",
                yaxis=dict(range=[0, 1.05]),
                height=340,
                margin=dict(l=10, r=10, t=20, b=10),
            )
            st.plotly_chart(fig_km, use_container_width=True)

            st.markdown("#### Top Features by Federated Permutation Importance (AUC Drop)")
            perm_df = pd.DataFrame(
                [
                    ["Dependents", 0.0472],
                    ["Contract", 0.0448],
                    ["Tech Support", 0.0165],
                    ["Tenure Months", 0.0132],
                    ["Internet Service", 0.0129],
                    ["Online Security", 0.0118],
                    ["SupportRisk", 0.0111],
                ],
                columns=["Feature", "AUC Drop"],
            )
            st.dataframe(perm_df, hide_index=True, use_container_width=True)

        st.divider()
        st.markdown("#### 🧠 TabPFN Experimental Benchmark Results (from v4 Geographic Notebook)")
        st.caption(
            "Recorded from `churn_v4_geographic` with `TabPFNClassifier (v3.5_default)` across the 3 geographic silos "
            "(live interactive scoring uses the 3 offline local models for fast API-free execution)."
        )
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            st.markdown("**TabPFN Per-Silo Validation Performance (Threshold = 0.50)**")
            tabpfn_val_df = pd.DataFrame(
                [
                    [1, "Central_Region", 0.8436, 0.8886, 0.7857, 0.8340, 0.9383, 0.0462],
                    [2, "NorCal_BayArea", 0.8533, 0.9316, 0.7625, 0.8386, 0.9384, 0.0740],
                    [3, "SoCal_Metro", 0.8697, 0.9423, 0.7876, 0.8580, 0.9430, 0.0620],
                ],
                columns=["Client_ID", "Region_Name", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "Avg_Fairness_Gap"],
            )
            st.dataframe(tabpfn_val_df, hide_index=True, use_container_width=True)

        with t_col2:
            st.markdown("**TabPFN Federated Test Performance**")
            tabpfn_test_df = pd.DataFrame(
                [
                    ["TabPFN_FedFairnessWeighted", 0.34, 0.8736, 0.8571, 0.8714, 0.9451, "$1,106,084", "—"],
                    ["TabPFN_FedPerformanceWeighted", 0.34, 0.8736, 0.8571, 0.8714, 0.9450, "$1,106,084", "—"],
                    ["TabPFN_FedBagging", 0.34, 0.8736, 0.8571, 0.8714, 0.9450, "$1,106,084", "—"],
                    ["TabPFN_AdaptiveFedProfit", 0.34, 0.8726, 0.8552, 0.8703, 0.9451, "$1,104,009", "—"],
                    ["TabPFN_StateCoreFed (Fairness Best)", 0.30, 0.8649, 0.8726, 0.8659, 0.9450, "$1,124,704", "0.0490"],
                    ["TabPFN_FedFairnessWeighted", 0.30, 0.8668, 0.8745, 0.8678, 0.9451, "$1,127,831", "0.0509"],
                    ["TabPFN_StateCoreFed (Default)", 0.50, 0.8514, 0.7510, 0.8348, 0.9450, "$972,131", "0.0655"],
                ],
                columns=["Method", "Threshold", "Accuracy", "Recall", "F1", "ROC_AUC", "Total_Profit", "Avg_Fairness_Gap"],
            )
            st.dataframe(tabpfn_test_df, hide_index=True, use_container_width=True)

    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"] .block-container {
            padding-bottom: 4.5rem;
        }
        .fedretain-footer {
            position: fixed;
            left: 0;
            bottom: 0;
            width: 100%;
            background-color: #000000;
            color: #ffffff;
            text-align: center;
            padding: 0.45rem 1rem;
            font-size: 0.85rem;
            line-height: 1.35;
            z-index: 999;
        }
        </style>
        <div class="fedretain-footer">
            <strong>Asif Iqbal</strong> &bull; <strong>Juairia Moumie</strong> &bull; <strong>Fowjia Binta Karim</strong><br>
            Dept. of CSE, University of Asia Pacific (UAP)
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
