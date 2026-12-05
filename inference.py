"""
Shared inference, preprocessing, federated aggregation, e-Profits, fairness,
Kaplan-Meier survival, and SHAP explainability module for the Streamlit UI.
Matches the 27-feature pipeline (20 raw + 7 engineered features) from
final_federated_churn_v3.ipynb.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# ── Schema Constants (Report 27-feature schema) ───────────────────────────────
RAW_FEATURE_COLS: List[str] = [
    "City",
    "Gender",
    "Senior Citizen",
    "Partner",
    "Dependents",
    "Tenure Months",
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Contract",
    "Paperless Billing",
    "Payment Method",
    "Monthly Charges",
    "Total Charges",
]

CATEGORICAL_COLS: List[str] = [
    "City",
    "Gender",
    "Senior Citizen",
    "Partner",
    "Dependents",
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Contract",
    "Paperless Billing",
    "Payment Method",
    "TenureGroup",
]

NUMERICAL_COLS: List[str] = [
    "Tenure Months",
    "Monthly Charges",
    "Total Charges",
    "AvgSpendRatio",
    "ServiceCount",
    "ContractRisk",
    "SupportRisk",
    "AutoPayment",
    "MonthlyTenureInteraction",
]

DEFAULT_CATEGORICAL_VALUES: Dict[str, str] = {
    "City": "Los Angeles",
    "Gender": "Female",
    "Senior Citizen": "No",
    "Partner": "No",
    "Dependents": "No",
    "Phone Service": "Yes",
    "Multiple Lines": "No",
    "Internet Service": "Fiber optic",
    "Online Security": "No",
    "Online Backup": "No",
    "Device Protection": "No",
    "Tech Support": "No",
    "Streaming TV": "No",
    "Streaming Movies": "No",
    "Contract": "Month-to-month",
    "Paperless Billing": "Yes",
    "Payment Method": "Electronic check",
}

FEATURE_OPTIONS: Dict[str, List[str]] = {
    "Gender": ["Female", "Male"],
    "Senior Citizen": ["No", "Yes"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "Phone Service": ["Yes", "No"],
    "Multiple Lines": ["No", "Yes", "No phone service"],
    "Internet Service": ["Fiber optic", "DSL", "No"],
    "Online Security": ["No", "Yes", "No internet service"],
    "Online Backup": ["No", "Yes", "No internet service"],
    "Device Protection": ["No", "Yes", "No internet service"],
    "Tech Support": ["No", "Yes", "No internet service"],
    "Streaming TV": ["No", "Yes", "No internet service"],
    "Streaming Movies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "Paperless Billing": ["Yes", "No"],
    "Payment Method": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}

BASE_MODELS: List[str] = ["CatBoost", "XGBoost", "LightGBM", "TabPFN"]
AGGREGATION_STRATEGIES: List[str] = [
    "StateCoreFed",
    "AdaptiveFedProfit",
    "FedPerformanceWeighted",
    "FedFairnessWeighted",
    "FedBagging",
]

DEFAULT_BUSINESS_PARAMS: Dict[str, Any] = {
    "retention_rate": 0.60,
    "campaign_cost": 50.0,
    "eprofit_margin": 0.30,
    "eprofit_cpo": 0.10,
    "eprofit_contact_min": 5.0,
    "eprofit_contact_scale": 0.05,
    "eprofit_delta_months": 1.0,
    "eprofit_retention_mode": "TRR",
    "eprofit_max_retention_prob": 0.995,
    "eprofit_eps": 1e-9,
}

OBJECTIVE_PRESETS: Dict[str, Dict[str, Any]] = {
    "Profit-Maximising (Report Optimal)": {
        "method": "XGBoost_StateCoreFed",
        "threshold": 0.30,
        "description": "Maximises Total Business Profit ($1,209,261 in v4 3-silo geographic evaluation).",
    },
    "e-Profits-Maximising (TRR Optimal)": {
        "method": "XGBoost_StateCoreFed",
        "threshold": 0.30,
        "description": "Maximises expected e-Profits using Kaplan-Meier TRR ($592,130 in v4 evaluation).",
    },
    "Accuracy-Maximising (87.64% Peak)": {
        "method": "SoftVoting_AdaptiveFedProfit",
        "threshold": 0.46,
        "description": "Maximises classification accuracy (87.64% accuracy, 0.8745 F1 in v4 evaluation).",
    },
    "Fairness-Constrained": {
        "method": "TabPFN_StateCoreFed",
        "fallback_method": "XGBoost_StateCoreFed",
        "threshold": 0.30,
        "description": "Minimises Gender & Senior Citizen fairness gap (0.049 avg gap) with $1,124,704 profit.",
    },
    "Dynamic-Balanced": {
        "method": "XGBoost_StateCoreFed",
        "threshold": 0.30,
        "description": "Best balanced trade-off score (0.9176) across accuracy, recall, and profit.",
    },
}


# ── Bundle Loading & TabPFN Token Handling ────────────────────────────────────
def load_bundle(bundle_path: str) -> Dict[str, Any]:
    """Load the compressed federated inference bundle."""
    return joblib.load(bundle_path)


def configure_tabpfn_token(token: Optional[str] = None) -> bool:
    """Set TABPFN_TOKEN in environment if provided or available locally."""
    if token and str(token).strip():
        os.environ["TABPFN_TOKEN"] = str(token).strip()
        return True
    if os.environ.get("TABPFN_TOKEN", "").strip():
        return True
    if os.path.exists("tabpfn_API.txt"):
        with open("tabpfn_API.txt", "r", encoding="utf-8") as f:
            file_tok = f.read().strip()
        if file_tok:
            os.environ["TABPFN_TOKEN"] = file_tok
            return True
    return False


def get_available_methods(bundle: Dict[str, Any], include_tabpfn: bool = True) -> List[str]:
    """Return available federated methods based on models stored in the bundle."""
    local_models = bundle["local_models"]
    active_bases = [
        m for m in BASE_MODELS
        if local_models.get(m) and (include_tabpfn or m != "TabPFN")
    ]
    methods: List[str] = []
    for base in active_bases:
        for strat in AGGREGATION_STRATEGIES:
            if strat in bundle["aggregation_weights"].get(base, {}):
                methods.append(f"{base}_{strat}")
    for strat in AGGREGATION_STRATEGIES:
        if strat == "AdaptiveFedProfit":
            methods.append("SoftVoting_AdaptiveFedProfit")
        else:
            methods.append(f"SoftVoting_AllModels_{strat}")
    methods.append("SoftVoting_Global")
    return methods


# ── Data Cleaning & Feature Engineering ───────────────────────────────────────
def validate_and_prepare_raw_df(
    df: pd.DataFrame,
    cltv_default: float = 4527.0,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Validate and normalize an uploaded CSV/Excel DataFrame or single-row DataFrame.
    Returns (prepared_df, warnings).
    """
    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]
    warnings: List[str] = []

    missing_required = [c for c in RAW_FEATURE_COLS if c not in work.columns]
    if missing_required:
        warnings.append(
            f"Missing columns filled with defaults: {', '.join(missing_required)}"
        )
        for col in missing_required:
            if col in ("Tenure Months", "Monthly Charges", "Total Charges"):
                work[col] = 0.0
            else:
                work[col] = DEFAULT_CATEGORICAL_VALUES.get(col, "No")

    # Numeric coercion matching Cell 7
    work["Tenure Months"] = pd.to_numeric(work["Tenure Months"], errors="coerce").fillna(0.0)
    work["Monthly Charges"] = pd.to_numeric(work["Monthly Charges"], errors="coerce").fillna(0.0)
    work["Total Charges"] = pd.to_numeric(work["Total Charges"], errors="coerce")
    work["Total Charges"] = work["Total Charges"].fillna(work["Monthly Charges"])

    # Clean categorical strings
    for col in [c for c in RAW_FEATURE_COLS if c not in ("Tenure Months", "Monthly Charges", "Total Charges")]:
        default_val = DEFAULT_CATEGORICAL_VALUES.get(col, "No")
        work[col] = work[col].fillna(default_val).astype(str).str.strip()

    # Optional CLTV
    if "CLTV" in work.columns:
        work["CLTV"] = pd.to_numeric(work["CLTV"], errors="coerce").fillna(cltv_default)
    else:
        work["CLTV"] = float(cltv_default)

    return work, warnings


def add_feature_engineering(data: pd.DataFrame) -> pd.DataFrame:
    """
    Create the 7 domain features matching the 27-feature report schema:
    TenureGroup, AvgSpendRatio, ServiceCount, ContractRisk,
    SupportRisk, AutoPayment, MonthlyTenureInteraction.
    """
    df = data.copy()

    df["TenureGroup"] = pd.cut(
        df["Tenure Months"],
        bins=[-1, 12, 36, np.inf],
        labels=["New", "Mid", "Long"],
    ).astype(str)

    df["AvgSpendRatio"] = df["Total Charges"] / (df["Tenure Months"] + 1.0)

    service_cols = [
        "Phone Service",
        "Multiple Lines",
        "Internet Service",
        "Online Security",
        "Online Backup",
        "Device Protection",
        "Tech Support",
        "Streaming TV",
        "Streaming Movies",
    ]
    active_values = {"Yes", "Fiber optic", "DSL"}
    service_active_matrix = np.column_stack(
        [df[c].astype(str).str.strip().isin(active_values).astype(int) for c in service_cols]
    )
    df["ServiceCount"] = service_active_matrix.sum(axis=1)

    df["ContractRisk"] = (df["Contract"].astype(str) == "Month-to-month").astype(int)
    df["SupportRisk"] = (
        (df["Online Security"].astype(str) == "No")
        & (df["Tech Support"].astype(str) == "No")
    ).astype(int)

    auto_methods = {"Bank transfer (automatic)", "Credit card (automatic)"}
    df["AutoPayment"] = df["Payment Method"].isin(auto_methods).astype(int)
    df["MonthlyTenureInteraction"] = df["Monthly Charges"] * df["Tenure Months"]

    return df


# ── Model-Specific Transformations ────────────────────────────────────────────
def transform_ohe(data: pd.DataFrame, bundle: Dict[str, Any]) -> pd.DataFrame:
    ohe = bundle["ohe"]
    cat_cols = bundle["categorical_cols"]
    num_cols = bundle["numerical_cols"]
    cat_encoded = ohe.transform(data[cat_cols])
    cat_df = pd.DataFrame(
        cat_encoded,
        columns=ohe.get_feature_names_out(cat_cols),
        index=data.index,
    )
    num_df = data[num_cols].reset_index(drop=True)
    return pd.concat([num_df, cat_df.reset_index(drop=True)], axis=1)


def transform_tabpfn(data: pd.DataFrame, bundle: Dict[str, Any]) -> pd.DataFrame:
    ord_enc = bundle["ordinal_encoder"]
    scaler = bundle["scaler"]
    cat_cols = bundle["categorical_cols"]
    num_cols = bundle["numerical_cols"]
    cat_encoded = ord_enc.transform(data[cat_cols])
    num_scaled = scaler.transform(data[num_cols])
    final_array = np.hstack([num_scaled, cat_encoded])
    return pd.DataFrame(final_array, columns=num_cols + cat_cols)


def prepare_catboost_data(data: pd.DataFrame, bundle: Dict[str, Any]) -> pd.DataFrame:
    out = data[bundle["categorical_cols"] + bundle["numerical_cols"]].copy()
    # Keep exact column order from training
    ordered_cols = bundle.get("feature_order", list(out.columns))
    out = data[ordered_cols].copy()
    for col in bundle["categorical_cols"]:
        out[col] = out[col].astype(str)
    return out


# ── Kaplan-Meier Survival & e-Profits ─────────────────────────────────────────
def km_survival_lookup(tenure_values: np.ndarray, km_table: pd.DataFrame) -> np.ndarray:
    """Evaluate S(t) from saved km_survival_table using right-step interpolation."""
    t_grid = km_table["Tenure_Month"].values.astype(float)
    s_grid = km_table["Survival_Prob"].values.astype(float)
    qt = np.clip(np.asarray(tenure_values, dtype=float), t_grid.min(), t_grid.max())
    idx = np.searchsorted(t_grid, qt, side="right") - 1
    idx = np.clip(idx, 0, len(s_grid) - 1)
    return s_grid[idx]


def compute_trr_from_km(
    tenure_values: np.ndarray,
    km_table: pd.DataFrame,
    delta: float = 1.0,
    max_ret_prob: float = 0.995,
    eps: float = 1e-9,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (S(t), TRR = S(t + delta) / S(t))."""
    t = np.asarray(tenure_values, dtype=float)
    st = km_survival_lookup(t, km_table)
    st_delta = km_survival_lookup(t + delta, km_table)
    st_safe = np.where(st < eps, eps, st)
    trr = np.clip(st_delta / st_safe, 0.0, max_ret_prob)
    return st, trr


def build_eprofit_customer_values(
    X_raw: pd.DataFrame,
    bundle: Dict[str, Any],
    params: Dict[str, Any],
) -> pd.DataFrame:
    monthly_rev = np.asarray(X_raw["Monthly Charges"], dtype=float)
    km_table = bundle["km_survival_table"]

    if params["eprofit_retention_mode"] == "TRR":
        surv_t, ret_prob = compute_trr_from_km(
            X_raw["Tenure Months"].values,
            km_table,
            delta=params["eprofit_delta_months"],
            max_ret_prob=params["eprofit_max_retention_prob"],
            eps=params["eprofit_eps"],
        )
    else:
        surv_t = km_survival_lookup(X_raw["Tenure Months"].values, km_table)
        ret_prob = np.full(len(X_raw), float(bundle.get("eprofit_arr", 0.50)))

    ret_prob = np.clip(ret_prob, 0.0, params["eprofit_max_retention_prob"])
    denom = np.maximum(1.0 - ret_prob, params["eprofit_eps"])

    eprofit_clv = monthly_rev * params["eprofit_margin"] / denom
    offer_cost = params["eprofit_cpo"] * eprofit_clv
    contact_cost = params["eprofit_contact_min"] + params["eprofit_contact_scale"] * monthly_rev
    total_interv = offer_cost + contact_cost

    return pd.DataFrame(
        {
            "Monthly_Revenue": monthly_rev,
            "KM_Survival_Prob": surv_t,
            "Retention_Prob": ret_prob,
            "EProfit_CLV": eprofit_clv,
            "Offer_Cost": offer_cost,
            "Contact_Cost": contact_cost,
            "Total_Intervention_Cost": total_interv,
        }
    )


# ── Federated Prediction ──────────────────────────────────────────────────────
def _predict_single_client_model(
    model_name: str,
    model: Any,
    X_fe: pd.DataFrame,
    bundle: Dict[str, Any],
) -> Optional[np.ndarray]:
    if model is None:
        return None
    if model_name in ("XGBoost", "LightGBM"):
        return model.predict_proba(transform_ohe(X_fe, bundle))[:, 1]
    if model_name == "CatBoost":
        return model.predict_proba(prepare_catboost_data(X_fe, bundle))[:, 1]
    if model_name == "TabPFN":
        return model.predict_proba(transform_tabpfn(X_fe, bundle).values)[:, 1]
    raise ValueError(f"Unknown base model: {model_name}")


def _aggregate_base_strategy(
    base_model: str,
    strategy: str,
    X_fe: pd.DataFrame,
    bundle: Dict[str, Any],
) -> Tuple[Optional[np.ndarray], List[Dict[str, Any]]]:
    infos = bundle["local_models"].get(base_model, [])
    weights_map = bundle["aggregation_weights"].get(base_model, {}).get(strategy)
    if not infos or not weights_map:
        return None, []

    weighted_preds: List[np.ndarray] = []
    breakdown: List[Dict[str, Any]] = []
    for info in infos:
        cid = info["client_id"]
        w = float(weights_map.get(cid, 1.0 / len(infos)))
        prob = _predict_single_client_model(base_model, info["model"], X_fe, bundle)
        if prob is not None:
            weighted_preds.append(w * prob)
            breakdown.append(
                {
                    "Base_Model": base_model,
                    "Strategy": strategy,
                    "Client_ID": cid,
                    "Region_Name": info.get("region_name", f"Client {cid}"),
                    "Aggregation_Weight": w,
                    "Probabilities": prob,
                }
            )
    if not weighted_preds:
        return None, []
    return np.sum(weighted_preds, axis=0), breakdown


def predict_federated(
    method_name: str,
    X_fe: pd.DataFrame,
    bundle: Dict[str, Any],
    include_tabpfn: bool = True,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """
    Compute federated probabilities dynamically on new data X_fe.
    Returns (probabilities, client_breakdown).
    """
    active_bases = [
        m for m in BASE_MODELS
        if bundle["local_models"].get(m) and (include_tabpfn or m != "TabPFN")
    ]

    if method_name == "SoftVoting_Global":
        all_probs: List[np.ndarray] = []
        all_breakdown: List[Dict[str, Any]] = []
        for base in active_bases:
            for strat in AGGREGATION_STRATEGIES:
                p, bd = _aggregate_base_strategy(base, strat, X_fe, bundle)
                if p is not None:
                    all_probs.append(p)
                    all_breakdown.extend(bd)
        if not all_probs:
            raise ValueError("No trained models available in bundle.")
        return np.mean(all_probs, axis=0), all_breakdown

    if method_name == "SoftVoting_AdaptiveFedProfit" or method_name.startswith("SoftVoting_AllModels_"):
        strategy = (
            "AdaptiveFedProfit"
            if method_name == "SoftVoting_AdaptiveFedProfit"
            else method_name.replace("SoftVoting_AllModels_", "")
        )
        probs: List[np.ndarray] = []
        all_breakdown = []
        for base in active_bases:
            p, bd = _aggregate_base_strategy(base, strategy, X_fe, bundle)
            if p is not None:
                probs.append(p)
                all_breakdown.extend(bd)
        if not probs:
            raise ValueError(f"No models available for {method_name}.")
        return np.mean(probs, axis=0), all_breakdown

    parts = method_name.split("_")
    base_model = parts[0]
    strategy = "_".join(parts[1:])
    if base_model == "TabPFN" and not include_tabpfn:
        raise ValueError("TabPFN is disabled or missing API token.")
    p, bd = _aggregate_base_strategy(base_model, strategy, X_fe, bundle)
    if p is None:
        raise ValueError(f"Method '{method_name}' is not available in bundle.")
    return p, bd


# ── Priority & Action Rules (Cell 49) ─────────────────────────────────────────
def assign_priority(prob: float, pred: int, expected_eprofit: float) -> str:
    if pred == 0 or expected_eprofit <= 0:
        return "Low"
    if prob >= 0.70:
        return "High"
    if prob >= 0.40:
        return "Medium"
    return "Low"


def recommend_action_from_reason_or_profile(row: pd.Series) -> str:
    reason = str(row.get("Churn Reason", "") or "").strip().lower()
    if reason and reason not in ("nan", "none", "unknown"):
        if "support" in reason or "attitude" in reason:
            return "Escalate support quality issue"
        if "price" in reason or "cost" in reason:
            return "Offer lower-cost plan or temporary discount"
        if "download" in reason or "speed" in reason:
            return "Offer speed upgrade or premium plan"
        if "data" in reason:
            return "Offer higher data plan or bonus data"
        if "device" in reason:
            return "Offer device upgrade or loyalty benefit"
        if "competitor" in reason or "offer" in reason:
            return "Provide competitive retention offer"

    # Profile-based action when Churn Reason is unknown (real-world deployment)
    if int(row.get("Predicted_Churn", 0)) == 0:
        return "No intervention required (standard engagement)"
    if str(row.get("Contract", "")) == "Month-to-month":
        return "Offer annual/two-year contract conversion discount"
    if str(row.get("Online Security", "")) == "No" or str(row.get("Tech Support", "")) == "No":
        return "Bundle complimentary Online Security / Tech Support trial"
    if str(row.get("Payment Method", "")) == "Electronic check":
        return "Incentivize switch to automatic payment method"
    return "Personalized retention follow-up"


def score_customers(
    raw_df: pd.DataFrame,
    bundle: Dict[str, Any],
    method_name: str,
    threshold: float,
    params: Optional[Dict[str, Any]] = None,
    include_tabpfn: bool = True,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], List[str]]:
    """
    End-to-end scoring for single or bulk customers.
    Returns (scored_df, client_breakdown, warnings).
    """
    params = params or DEFAULT_BUSINESS_PARAMS
    cltv_default = float(bundle.get("cltv_median_train", 4527.0))
    prepared_df, warnings = validate_and_prepare_raw_df(raw_df, cltv_default=cltv_default)
    X_fe = add_feature_engineering(prepared_df)

    probs, breakdown = predict_federated(
        method_name, X_fe, bundle, include_tabpfn=include_tabpfn
    )
    preds = (probs >= threshold).astype(int)

    ep_vals = build_eprofit_customer_values(prepared_df, bundle, params)

    out = prepared_df.copy().reset_index(drop=True)
    out["Method"] = method_name
    out["Threshold"] = float(threshold)
    out["Churn_Probability"] = np.round(probs, 4)
    out["Predicted_Churn"] = preds
    out["Prediction_Label"] = np.where(preds == 1, "Churn", "Retain")

    out["Expected_Profit"] = np.round(
        np.where(
            preds == 1,
            params["retention_rate"] * out["CLTV"].values - params["campaign_cost"],
            0.0,
        ),
        2,
    )

    expected_ep = probs * ep_vals["Retention_Prob"].values * ep_vals["EProfit_CLV"].values
    out["KM_Survival_Prob"] = np.round(ep_vals["KM_Survival_Prob"].values, 4)
    out["TRR_Retention_Prob"] = np.round(ep_vals["Retention_Prob"].values, 4)
    out["EProfit_CLV"] = np.round(ep_vals["EProfit_CLV"].values, 2)
    out["EProfit_Offer_Cost"] = np.round(ep_vals["Offer_Cost"].values, 2)
    out["EProfit_Contact_Cost"] = np.round(ep_vals["Contact_Cost"].values, 2)
    out["Total_Intervention_Cost"] = np.round(ep_vals["Total_Intervention_Cost"].values, 2)
    out["Expected_EProfit"] = np.round(
        np.where(preds == 1, expected_ep - ep_vals["Total_Intervention_Cost"].values, 0.0),
        2,
    )
    # Gross expected value without subtracting cost when untargeted (matching Cell 49/54)
    out["Gross_Expected_EProfit"] = np.round(np.where(preds == 1, expected_ep, 0.0), 2)

    out["Retention_Priority"] = [
        assign_priority(float(p), int(y_h), float(ep))
        for p, y_h, ep in zip(probs, preds, out["Expected_EProfit"].values)
    ]
    out["Recommended_Action"] = out.apply(recommend_action_from_reason_or_profile, axis=1)

    return out, breakdown, warnings


# ── Batch Evaluation & Fairness (when ground-truth Churn Value is uploaded) ───
def fairness_gap(y_true: np.ndarray, y_pred: np.ndarray, group_values: np.ndarray) -> Dict[str, float]:
    groups = pd.Series(group_values).dropna().unique()
    if len(groups) < 2:
        return {"DP_Gap": 0.0, "EO_Gap": 0.0, "FPR_Gap": 0.0}
    dp_rates, eo_rates, fpr_rates = [], [], []
    for g in groups:
        mask = group_values == g
        if not mask.any():
            continue
        dp_rates.append(float(y_pred[mask].mean()))
        pos_mask = mask & (y_true == 1)
        neg_mask = mask & (y_true == 0)
        if pos_mask.any():
            eo_rates.append(float(y_pred[pos_mask].mean()))
        if neg_mask.any():
            fpr_rates.append(float(y_pred[neg_mask].mean()))
    return {
        "DP_Gap": float(max(dp_rates) - min(dp_rates)) if len(dp_rates) > 1 else 0.0,
        "EO_Gap": float(max(eo_rates) - min(eo_rates)) if len(eo_rates) > 1 else 0.0,
        "FPR_Gap": float(max(fpr_rates) - min(fpr_rates)) if len(fpr_rates) > 1 else 0.0,
    }


def compute_batch_evaluation(
    scored_df: pd.DataFrame,
    params: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Compute classification, realized profit, realized e-Profits, and fairness if Churn Value exists."""
    if "Churn Value" not in scored_df.columns:
        return None
    y_ser = pd.to_numeric(scored_df["Churn Value"], errors="coerce")
    if y_ser.isna().all():
        return None

    valid_mask = ~y_ser.isna()
    sub = scored_df.loc[valid_mask].reset_index(drop=True)
    y_true = y_ser.loc[valid_mask].astype(int).values
    y_prob = sub["Churn_Probability"].values.astype(float)
    y_pred = sub["Predicted_Churn"].values.astype(int)
    cltv_vals = sub["CLTV"].values.astype(float)

    tp_mask = (y_true == 1) & (y_pred == 1)
    fp_mask = (y_true == 0) & (y_pred == 1)

    realized_profit = np.zeros(len(sub))
    realized_profit[tp_mask] = params["retention_rate"] * cltv_vals[tp_mask] - params["campaign_cost"]
    realized_profit[fp_mask] = -params["campaign_cost"]

    realized_ep = np.zeros(len(sub))
    realized_ep[tp_mask] = (
        sub["TRR_Retention_Prob"].values[tp_mask] * sub["EProfit_CLV"].values[tp_mask]
        - sub["Total_Intervention_Cost"].values[tp_mask]
    )
    realized_ep[fp_mask] = -sub["Total_Intervention_Cost"].values[fp_mask]

    g_fair = fairness_gap(y_true, y_pred, sub["Gender"].values)
    s_fair = fairness_gap(y_true, y_pred, sub["Senior Citizen"].values)
    avg_fair = float(
        np.mean(
            [
                g_fair["DP_Gap"],
                g_fair["EO_Gap"],
                g_fair["FPR_Gap"],
                s_fair["DP_Gap"],
                s_fair["EO_Gap"],
                s_fair["FPR_Gap"],
            ]
        )
    )

    has_both_classes = len(np.unique(y_true)) == 2
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_true, y_prob)) if has_both_classes else None,
        "PR_AUC": float(average_precision_score(y_true, y_prob)) if has_both_classes else None,
        "Brier_Score": float(brier_score_loss(y_true, y_prob)),
        "Realized_Total_Profit": float(realized_profit.sum()),
        "Realized_EProfit_Total": float(realized_ep.sum()),
        "Confusion_Matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]),
        "Gender_Fairness": g_fair,
        "Senior_Fairness": s_fair,
        "Avg_Fairness_Gap": avg_fair,
    }


# ── Single-Customer Federated SHAP Explanation ────────────────────────────────
def _map_ohe_feature_to_original(ohe_col: str, cat_cols: List[str]) -> str:
    for col in sorted(cat_cols, key=len, reverse=True):
        prefix = f"{col}_"
        if ohe_col.startswith(prefix):
            return col
    return ohe_col


def explain_single_customer_shap(
    raw_row_df: pd.DataFrame,
    method_name: str,
    bundle: Dict[str, Any],
    top_k: int = 10,
) -> Optional[pd.DataFrame]:
    """
    Compute weighted federated SHAP contributions for a single customer across
    available tree models (CatBoost, XGBoost, LightGBM), aggregated back to
    the 27 human-readable features.
    """
    try:
        import shap
    except ImportError:
        return None

    cltv_default = float(bundle.get("cltv_median_train", 4527.0))
    prepared_df, _ = validate_and_prepare_raw_df(raw_row_df.iloc[[0]], cltv_default=cltv_default)
    X_fe = add_feature_engineering(prepared_df)

    # Determine which tree models & strategy weights apply
    if method_name == "SoftVoting_Global":
        pairs = [(b, "StateCoreFed") for b in ("CatBoost", "XGBoost", "LightGBM")]
    elif method_name == "SoftVoting_AdaptiveFedProfit":
        pairs = [(b, "AdaptiveFedProfit") for b in ("CatBoost", "XGBoost", "LightGBM")]
    elif method_name.startswith("SoftVoting_AllModels_"):
        strat = method_name.replace("SoftVoting_AllModels_", "")
        pairs = [(b, strat) for b in ("CatBoost", "XGBoost", "LightGBM")]
    else:
        parts = method_name.split("_")
        base_model = parts[0]
        strat = "_".join(parts[1:])
        if base_model == "TabPFN":
            # TabPFN is not tree-based; explain with CatBoost under the same strategy
            pairs = [("CatBoost", strat)]
        else:
            pairs = [(base_model, strat)]

    feature_names = bundle.get("feature_order", bundle["categorical_cols"] + bundle["numerical_cols"])
    total_shap = {f: 0.0 for f in feature_names}
    total_model_weight = 0.0

    for base_model, strat in pairs:
        infos = bundle["local_models"].get(base_model, [])
        weights_map = bundle["aggregation_weights"].get(base_model, {}).get(strat, {})
        if not infos:
            continue

        model_shap = {f: 0.0 for f in feature_names}
        w_sum = 0.0

        for info in infos:
            cid = info["client_id"]
            w = float(weights_map.get(cid, 1.0 / len(infos)))
            model = info["model"]
            try:
                if base_model == "CatBoost":
                    X_in = prepare_catboost_data(X_fe, bundle)
                    explainer = shap.TreeExplainer(model)
                    sv = np.asarray(explainer.shap_values(X_in))
                    if sv.ndim == 3:
                        sv = sv[:, :, 1]
                    vals = sv[0]
                    for col, v in zip(X_in.columns, vals):
                        model_shap[col] += w * float(v)
                else:
                    X_in = transform_ohe(X_fe, bundle)
                    explainer = shap.TreeExplainer(model)
                    sv = explainer.shap_values(X_in)
                    if isinstance(sv, list):
                        sv = sv[1]
                    sv_arr = np.asarray(sv)
                    if sv_arr.ndim == 3:
                        sv_arr = sv_arr[:, :, 1]
                    vals = sv_arr[0]
                    for ohe_col, v in zip(X_in.columns, vals):
                        orig = _map_ohe_feature_to_original(ohe_col, bundle["categorical_cols"])
                        if orig in model_shap:
                            model_shap[orig] += w * float(v)
                w_sum += w
            except Exception:
                continue

        if w_sum > 0:
            for f in feature_names:
                total_shap[f] += model_shap[f] / w_sum
            total_model_weight += 1.0

    if total_model_weight == 0:
        return None

    rows = []
    for f in feature_names:
        val = X_fe.iloc[0][f]
        shap_val = total_shap[f] / total_model_weight
        rows.append(
            {
                "Feature": f,
                "Customer_Value": str(val),
                "SHAP_Contribution": shap_val,
                "Abs_Impact": abs(shap_val),
                "Direction": "Increases Churn Risk" if shap_val > 0 else "Reduces Churn Risk",
            }
        )

    shap_df = pd.DataFrame(rows).sort_values("Abs_Impact", ascending=False).head(top_k).reset_index(drop=True)
    return shap_df
