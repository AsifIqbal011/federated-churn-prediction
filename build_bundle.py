"""
Builds `artifacts/notebook_inference_bundle.joblib` matching the exact 27-feature,
3-silo real geographic cross-silo pipeline and hyperparameters in
`finalcode/churn_v4_geographic 87.64acc.ipynb`.

Usage:
    python build_bundle.py                # Trains XGBoost, LightGBM, CatBoost locally
    python build_bundle.py --with-tabpfn  # Also trains TabPFN via tabpfn_API.txt / TABPFN_TOKEN
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTENC
from lifelines import KaplanMeierFitter
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

from inference import (
    CATEGORICAL_COLS,
    DEFAULT_BUSINESS_PARAMS,
    NUMERICAL_COLS,
    RAW_FEATURE_COLS,
    add_feature_engineering,
    configure_tabpfn_token,
    fairness_gap,
)

RANDOM_STATE = 42
CLIENT_SPLIT_MODE = "geographic_3"
PROFIT_ALPHA = 0.5
DATA_FILE = "Telco_customer_churn.xlsx"
BUNDLE_PATH = os.path.join("artifacts", "notebook_inference_bundle.joblib")

# StateCoreFed weights (Cell 22)
SCF_W_PERF = 0.35
SCF_W_FAIR = 0.25
SCF_W_COV = 0.20
SCF_W_DIV = 0.10
SCF_W_CLTV = 0.10

# AdaptiveFedProfit constants (Cell 29)
AFP_N_ROUNDS = 3
AFP_REPUTATION_DECAY = 0.85
AFP_MIN_WEIGHT = 1e-6
AFP_PROFIT_CLIP = 0.01


def oversample_set_50_50(X_in, y_in, cltv_in, gen_in, sen_in, rsn_in, core_in, random_state=RANDOM_STATE):
    n_neg = int((y_in == 0).sum())
    n_pos = int((y_in == 1).sum())
    if n_pos >= n_neg or n_pos < 2:
        return (
            X_in.copy().reset_index(drop=True),
            y_in.copy().reset_index(drop=True),
            cltv_in.copy().reset_index(drop=True),
            gen_in.copy().reset_index(drop=True),
            sen_in.copy().reset_index(drop=True),
            rsn_in.copy().reset_index(drop=True),
            core_in.copy().reset_index(drop=True),
        )

    aux_df = pd.DataFrame(
        {
            "__CLTV__": cltv_in.values,
            "__GENDER__": gen_in.values,
            "__SENIOR__": sen_in.values,
            "__REASON__": rsn_in.values,
            "__CORE_GROUP__": core_in.values,
        },
        index=X_in.index,
    )
    X_bundled = pd.concat([X_in, aux_df], axis=1)
    cat_cols = X_bundled.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    cat_indices = [X_bundled.columns.get_loc(c) for c in cat_cols]

    sampler = SMOTENC(
        categorical_features=cat_indices,
        sampling_strategy={0: n_neg, 1: n_neg},
        random_state=random_state,
        k_neighbors=min(5, max(1, n_pos - 1)),
    )
    X_res_bundled, y_res = sampler.fit_resample(X_bundled, y_in)
    aux_res = X_res_bundled[["__CLTV__", "__GENDER__", "__SENIOR__", "__REASON__", "__CORE_GROUP__"]]
    X_res = X_res_bundled.drop(columns=["__CLTV__", "__GENDER__", "__SENIOR__", "__REASON__", "__CORE_GROUP__"])

    return (
        X_res.reset_index(drop=True),
        pd.Series(y_res, name="Churn Value").reset_index(drop=True),
        aux_res["__CLTV__"].astype(float).reset_index(drop=True),
        aux_res["__GENDER__"].astype(str).reset_index(drop=True),
        aux_res["__SENIOR__"].astype(str).reset_index(drop=True),
        aux_res["__REASON__"].astype(str).reset_index(drop=True),
        aux_res["__CORE_GROUP__"].astype(str).reset_index(drop=True),
    )


def build_bundle(with_tabpfn: bool = False) -> None:
    print(f"Loading dataset from {DATA_FILE}...")
    df = pd.read_excel(DATA_FILE)
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
    df["Total Charges"] = df["Total Charges"].fillna(df["Monthly Charges"])

    y = df["Churn Value"].astype(int)
    cltv = df["CLTV"].astype(float)
    protected_gender = df["Gender"].astype(str).copy()
    protected_senior = df["Senior Citizen"].astype(str).copy()
    churn_reason = df["Churn Reason"].astype(str).copy() if "Churn Reason" in df.columns else pd.Series(["Unknown"] * len(df))
    state_core_group = df["City"].astype(str).copy()
    city_options = sorted(df["City"].dropna().astype(str).unique().tolist())

    # Authentic Regional Client Silos from Latitude (Cell 8)
    _lat = pd.to_numeric(df["Latitude"], errors="coerce")
    _lat = _lat.fillna(_lat.median())
    geo_region = pd.Series(
        np.select(
            [_lat < 34.8, (_lat >= 34.8) & (_lat < 37.0), _lat >= 37.0],
            ["SoCal_Metro", "Central_Region", "NorCal_BayArea"],
            default="SoCal_Metro",
        ),
        index=df.index,
        name="GeoRegion",
    )

    X_raw_20 = df[RAW_FEATURE_COLS].copy()
    X_fe = add_feature_engineering(X_raw_20)
    feature_order = X_fe.columns.tolist()
    print(f"Feature shape: {X_fe.shape} (categorical={len(CATEGORICAL_COLS)}, numerical={len(NUMERICAL_COLS)})")

    # 3-way split (80 / 10 / 10) stratified by Churn + GeoRegion (Cell 12)
    strat_key = y.astype(str) + "_" + geo_region.astype(str)
    (
        X_train_full, X_test_raw,
        y_train_full, y_test_raw,
        cltv_train_full, cltv_test_raw,
        gender_train_full, gender_test_raw,
        senior_train_full, senior_test_raw,
        reason_train_full, reason_test_raw,
        core_train_full, core_test_raw,
        region_train_full, _,
    ) = train_test_split(
        X_fe, y, cltv, protected_gender, protected_senior, churn_reason, state_core_group, geo_region,
        test_size=0.10, random_state=RANDOM_STATE, stratify=strat_key,
    )

    strat_key_full = y_train_full.astype(str) + "_" + region_train_full.astype(str)
    (
        X_train_raw, X_val_raw,
        y_train_raw, y_val_raw,
        cltv_train_raw, cltv_val_raw,
        gender_train_raw, gender_val_raw,
        senior_train_raw, senior_val_raw,
        reason_train_raw, reason_val_raw,
        core_train_raw, core_val_raw,
        region_train_raw, _,
    ) = train_test_split(
        X_train_full, y_train_full, cltv_train_full,
        gender_train_full, senior_train_full, reason_train_full, core_train_full, region_train_full,
        test_size=0.1111, random_state=RANDOM_STATE, stratify=strat_key_full,
    )

    X_val, y_val, cltv_val, gender_val, senior_val, _, _ = oversample_set_50_50(
        X_val_raw, y_val_raw, cltv_val_raw, gender_val_raw, senior_val_raw, reason_val_raw, core_val_raw
    )
    X_test, y_test, cltv_test, gender_test, senior_test, _, _ = oversample_set_50_50(
        X_test_raw, y_test_raw, cltv_test_raw, gender_test_raw, senior_test_raw, reason_test_raw, core_test_raw
    )

    # Create real geographic cross-silo clients with strictly local SMOTENC (Cell 13)
    region_order = sorted(region_train_raw.unique().tolist())
    clients = []
    client_summary_rows = []
    total_groups = max(1, state_core_group.nunique())

    for client_id, r_name in enumerate(region_order, start=1):
        mask = (region_train_raw == r_name).values
        X_raw_c = X_train_raw.iloc[mask].reset_index(drop=True)
        y_raw_c = y_train_raw.iloc[mask].reset_index(drop=True)
        cltv_raw_c = cltv_train_raw.iloc[mask].reset_index(drop=True)
        gen_raw_c = gender_train_raw.iloc[mask].reset_index(drop=True)
        sen_raw_c = senior_train_raw.iloc[mask].reset_index(drop=True)
        rsn_raw_c = reason_train_raw.iloc[mask].reset_index(drop=True)
        core_raw_c = core_train_raw.iloc[mask].reset_index(drop=True)

        X_c, y_c, cltv_c, gen_c, sen_c, _, core_c = oversample_set_50_50(
            X_raw_c, y_raw_c, cltv_raw_c, gen_raw_c, sen_raw_c, rsn_raw_c, core_raw_c,
            random_state=RANDOM_STATE + client_id,
        )
        grp_shares = core_c.value_counts(normalize=True).values
        core_div = float(1.0 - np.sum(np.square(grp_shares)))
        core_cov = float(core_c.nunique() / total_groups)

        clients.append(
            {
                "client_id": client_id,
                "region_name": r_name,
                "raw_samples": len(y_raw_c),
                "X": X_c,
                "y": y_c,
                "cltv": cltv_c,
                "core_group": core_c,
            }
        )
        client_summary_rows.append(
            {
                "Client_ID": client_id,
                "Region_Name": r_name,
                "Raw_Samples": len(y_raw_c),
                "Raw_Churn_Rate": round(float(y_raw_c.mean()), 4),
                "Balanced_Samples": len(y_c),
                "Mean_CLTV": round(float(cltv_c.mean()), 2),
                "Unique_Cities": int(core_c.nunique()),
                "Core_Coverage": round(core_cov, 4),
                "Core_Diversity": round(core_div, 4),
            }
        )

    client_summary_df = pd.DataFrame(client_summary_rows)
    X_train = pd.concat([c["X"] for c in clients], ignore_index=True)
    y_train = pd.concat([c["y"] for c in clients], ignore_index=True)
    cltv_train = pd.concat([c["cltv"] for c in clients], ignore_index=True)

    print(f"Split sizes (balanced): Train={len(y_train)} across {len(clients)} geographic silos, Val={len(y_val)}, Test={len(y_test)}")
    print(client_summary_df.to_string(index=False))

    # Preprocessors (Cell 14)
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    ohe.fit(X_train[CATEGORICAL_COLS])
    ordinal_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    ordinal_encoder.fit(X_train[CATEGORICAL_COLS])
    scaler = StandardScaler()
    scaler.fit(X_train[NUMERICAL_COLS])

    cltv_min_train = float(cltv_train.min())
    cltv_max_train = float(cltv_train.max())
    cltv_median_train = float(cltv_train.median())

    def compute_weights(y_d, cltv_d):
        y_arr = np.asarray(y_d, dtype=int)
        c_arr = np.asarray(cltv_d, dtype=float)
        c_norm = (c_arr - cltv_min_train) / (cltv_max_train - cltv_min_train + 1e-9)
        w = np.ones(len(y_arr))
        w[y_arr == 1] = 1.0 + PROFIT_ALPHA * c_norm[y_arr == 1]
        return w

    def to_ohe(df_in):
        cat_enc = ohe.transform(df_in[CATEGORICAL_COLS])
        cat_df = pd.DataFrame(cat_enc, columns=ohe.get_feature_names_out(CATEGORICAL_COLS), index=df_in.index)
        return pd.concat([df_in[NUMERICAL_COLS].reset_index(drop=True), cat_df.reset_index(drop=True)], axis=1)

    def to_tabpfn(df_in):
        return np.hstack([scaler.transform(df_in[NUMERICAL_COLS]), ordinal_encoder.transform(df_in[CATEGORICAL_COLS])])

    def to_catboost(df_in):
        out = df_in[feature_order].copy()
        for c in CATEGORICAL_COLS:
            out[c] = out[c].astype(str)
        return out

    # Kaplan-Meier survival curve (Cell 18)
    kmf = KaplanMeierFitter()
    kmf.fit(X_train["Tenure Months"].values.astype(float), event_observed=y_train.values.astype(int))
    tenure_grid = np.arange(0, 73, 1)
    km_survival_table = pd.DataFrame(
        {
            "Tenure_Month": tenure_grid,
            "Survival_Prob": [float(kmf.survival_function_at_times([t]).iloc[0]) for t in tenure_grid],
        }
    )
    eprofit_arr = float(1.0 - y_train.mean())

    # Train local client models with v4 Cell 19 hyperparameters
    local_models: Dict[str, List[Dict[str, Any]]] = {"XGBoost": [], "LightGBM": [], "CatBoost": [], "TabPFN": []}

    if with_tabpfn:
        configure_tabpfn_token()

    for c in clients:
        cid = c["client_id"]
        rname = c["region_name"]
        w = compute_weights(c["y"], c["cltv"])
        X_ohe_c = to_ohe(c["X"])
        X_cat_c = to_catboost(c["X"])

        print(f"Training Client {cid}/{len(clients)} ({rname})...")
        xgb = XGBClassifier(
            n_estimators=250, max_depth=6, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=1, gamma=0.2, reg_alpha=0.1,
            reg_lambda=3.0, objective="binary:logistic", eval_metric="logloss",
            scale_pos_weight=1.0, random_state=RANDOM_STATE, n_jobs=-1,
        )
        xgb.fit(X_ohe_c, c["y"], sample_weight=w)
        local_models["XGBoost"].append({"client_id": cid, "region_name": rname, "model": xgb, "num_samples": len(c["y"])})

        lgb = LGBMClassifier(
            n_estimators=400, max_depth=6, num_leaves=40, learning_rate=0.04,
            subsample=0.9, subsample_freq=1, colsample_bytree=0.85, min_child_samples=40,
            reg_alpha=0.5, reg_lambda=0.5, class_weight=None,
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        )
        lgb.fit(X_ohe_c, c["y"], sample_weight=w)
        local_models["LightGBM"].append({"client_id": cid, "region_name": rname, "model": lgb, "num_samples": len(c["y"])})

        cat = CatBoostClassifier(
            iterations=600, depth=5, learning_rate=0.05, l2_leaf_reg=5,
            border_count=128, loss_function="Logloss", eval_metric="Accuracy",
            random_seed=RANDOM_STATE, verbose=False, class_weights=[1.0, 1.0],
        )
        cat.fit(X_cat_c, c["y"], cat_features=CATEGORICAL_COLS, sample_weight=w)
        local_models["CatBoost"].append({"client_id": cid, "region_name": rname, "model": cat, "num_samples": len(c["y"])})

        if with_tabpfn:
            try:
                from tabpfn_client import TabPFNClassifier
                tab = TabPFNClassifier(model_path="v3.5_default", n_estimators=8)
                tab.fit(to_tabpfn(c["X"]), c["y"].values)
                local_models["TabPFN"].append({"client_id": cid, "region_name": rname, "model": tab, "num_samples": len(c["y"])})
                print(f"  TabPFN trained for Client {cid} ({rname}).")
            except Exception as exc:
                print(f"  TabPFN skipped for Client {cid} ({rname}): {exc}")

    # Validation metrics per client (Cell 21)
    X_val_ohe = to_ohe(X_val)
    X_val_cat = to_catboost(X_val)
    X_val_tab = to_tabpfn(X_val)

    val_rows = []
    val_prob_cache: Dict[str, Dict[int, np.ndarray]] = {}
    for model_name, infos in local_models.items():
        val_prob_cache[model_name] = {}
        for info in infos:
            cid = info["client_id"]
            c_obj = next(cl for cl in clients if cl["client_id"] == cid)
            if model_name in ("XGBoost", "LightGBM"):
                prob = info["model"].predict_proba(X_val_ohe)[:, 1]
            elif model_name == "CatBoost":
                prob = info["model"].predict_proba(X_val_cat)[:, 1]
            else:
                prob = info["model"].predict_proba(X_val_tab)[:, 1]
            val_prob_cache[model_name][cid] = prob
            y_pred = (prob >= 0.5).astype(int)
            gf = fairness_gap(y_val.values, y_pred, gender_val.values)
            sf = fairness_gap(y_val.values, y_pred, senior_val.values)
            avg_gap = float(np.mean([gf["DP_Gap"], gf["EO_Gap"], gf["FPR_Gap"], sf["DP_Gap"], sf["EO_Gap"], sf["FPR_Gap"]]))

            shares = c_obj["core_group"].value_counts(normalize=True).values
            val_rows.append(
                {
                    "Model": model_name,
                    "Client_ID": cid,
                    "Region_Name": c_obj["region_name"],
                    "Num_Samples": info["num_samples"],
                    "Accuracy": float(accuracy_score(y_val, y_pred)),
                    "Precision": float(precision_score(y_val, y_pred, zero_division=0)),
                    "Recall": float(recall_score(y_val, y_pred, zero_division=0)),
                    "F1": float(f1_score(y_val, y_pred, zero_division=0)),
                    "ROC_AUC": float(roc_auc_score(y_val, prob)),
                    "PR_AUC": float(average_precision_score(y_val, prob)),
                    "Brier_Score": float(brier_score_loss(y_val, prob)),
                    "Avg_Fairness_Gap": avg_gap,
                    "Core_Coverage": float(c_obj["core_group"].nunique() / total_groups),
                    "Core_Diversity": float(1.0 - np.sum(np.square(shares))),
                    "Mean_CLTV": float(c_obj["cltv"].mean()),
                }
            )

    client_model_metrics_df = pd.DataFrame(val_rows)
    print("\nClient Validation Summary:")
    print(client_model_metrics_df[["Model", "Client_ID", "Region_Name", "Accuracy", "Recall", "F1", "ROC_AUC", "Avg_Fairness_Gap"]].to_string(index=False))

    # Compute Aggregation Weights (Cell 24 & Cell 29)
    aggregation_weights: Dict[str, Dict[str, Dict[int, float]]] = {}
    for model_name in [m for m, lst in local_models.items() if lst]:
        mm = client_model_metrics_df[client_model_metrics_df["Model"] == model_name].copy()
        cids = mm["Client_ID"].astype(int).tolist()
        n_samp = mm["Num_Samples"].values.astype(float)

        def norm(arr):
            arr = np.asarray(arr, dtype=float)
            s = arr.sum()
            arr = arr / s if s > 0 else np.ones_like(arr) / len(arr)
            return {cid: float(w) for cid, w in zip(cids, arr)}

        perf = 0.60 * mm["ROC_AUC"].values + 0.40 * mm["F1"].values
        fair = 1.0 / (1.0 + mm["Avg_Fairness_Gap"].values)
        cltv_arr = mm["Mean_CLTV"].values
        cltv_norm = (cltv_arr - cltv_arr.min()) / (cltv_arr.max() - cltv_arr.min() + 1e-9)
        scf_score = (
            SCF_W_PERF * perf
            + SCF_W_FAIR * fair
            + SCF_W_COV * mm["Core_Coverage"].values
            + SCF_W_DIV * mm["Core_Diversity"].values
            + SCF_W_CLTV * cltv_norm
        )

        # AdaptiveFedProfit multi-round weights (Cell 29)
        rep = {cid: 1.0 for cid in cids}
        y_v = y_val.values.astype(int)
        c_v = cltv_val.values.astype(float)
        rr = DEFAULT_BUSINESS_PARAMS["retention_rate"]
        cc = DEFAULT_BUSINESS_PARAMS["campaign_cost"]
        afp_scores = np.ones(len(cids))
        for _ in range(AFP_N_ROUNDS):
            round_s = []
            for cid, ns in zip(cids, n_samp):
                vp = val_prob_cache[model_name][cid]
                pg = float(max(np.mean(y_v * rr * c_v * vp - (1 - y_v) * cc * vp), AFP_PROFIT_CLIP))
                cal = 1.0 / (1.0 + float(brier_score_loss(y_v, vp)))
                round_s.append(ns * max(pg, AFP_MIN_WEIGHT) * cal * rep[cid])
                rep[cid] = AFP_REPUTATION_DECAY * rep[cid] + (1.0 - AFP_REPUTATION_DECAY) * (pg * cal)
            afp_scores = np.asarray(round_s, dtype=float)

        aggregation_weights[model_name] = {
            "FedBagging": norm(n_samp),
            "FedPerformanceWeighted": norm(n_samp * np.maximum(perf, 1e-6)),
            "FedFairnessWeighted": norm(n_samp * fair),
            "StateCoreFed": norm(n_samp * np.maximum(scf_score, 1e-9)),
            "AdaptiveFedProfit": norm(afp_scores),
        }

    # Test sanity checks matching v4 objectives
    X_test_ohe = to_ohe(X_test)
    X_test_cat = to_catboost(X_test)
    xgb_w = aggregation_weights["XGBoost"]["StateCoreFed"]
    xgb_prob_test = np.sum([xgb_w[i["client_id"]] * i["model"].predict_proba(X_test_ohe)[:, 1] for i in local_models["XGBoost"]], axis=0)
    xgb_pred_30 = (xgb_prob_test >= 0.30).astype(int)
    tp = (y_test.values == 1) & (xgb_pred_30 == 1)
    fp = (y_test.values == 0) & (xgb_pred_30 == 1)
    test_profit_30 = (0.60 * cltv_test.values[tp] - 50.0).sum() - 50.0 * fp.sum()
    print(
        f"\nTest Sanity Check — XGBoost_StateCoreFed @ 0.30: "
        f"Acc={accuracy_score(y_test, xgb_pred_30):.4f}, "
        f"Recall={recall_score(y_test, xgb_pred_30):.4f}, "
        f"Total_Profit=${test_profit_30:,.2f}"
    )

    afp_probs = []
    for mname in ("XGBoost", "LightGBM", "CatBoost"):
        wmap = aggregation_weights[mname]["AdaptiveFedProfit"]
        X_in = X_test_cat if mname == "CatBoost" else X_test_ohe
        afp_probs.append(np.sum([wmap[i["client_id"]] * i["model"].predict_proba(X_in)[:, 1] for i in local_models[mname]], axis=0))
    sv_afp_prob = np.mean(afp_probs, axis=0)
    sv_pred_46 = (sv_afp_prob >= 0.46).astype(int)
    print(
        f"Test Sanity Check — SoftVoting_AdaptiveFedProfit (3 local models) @ 0.46: "
        f"Acc={accuracy_score(y_test, sv_pred_46):.4f}, "
        f"Recall={recall_score(y_test, sv_pred_46):.4f}, "
        f"F1={f1_score(y_test, sv_pred_46):.4f}"
    )

    bundle = {
        "local_models": local_models,
        "ohe": ohe,
        "ordinal_encoder": ordinal_encoder,
        "scaler": scaler,
        "categorical_cols": CATEGORICAL_COLS,
        "numerical_cols": NUMERICAL_COLS,
        "feature_order": feature_order,
        "city_options": city_options,
        "cltv_median_train": cltv_median_train,
        "cltv_min_train": cltv_min_train,
        "cltv_max_train": cltv_max_train,
        "km_survival_table": km_survival_table,
        "eprofit_arr": eprofit_arr,
        "client_summary_df": client_summary_df,
        "client_model_metrics_df": client_model_metrics_df,
        "aggregation_weights": aggregation_weights,
        "default_business_params": DEFAULT_BUSINESS_PARAMS,
    }

    os.makedirs(os.path.dirname(BUNDLE_PATH), exist_ok=True)
    joblib.dump(bundle, BUNDLE_PATH, compress=3)
    size_mb = os.path.getsize(BUNDLE_PATH) / (1024 * 1024)
    print(f"\nSaved compressed bundle to {BUNDLE_PATH} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build compressed federated churn inference bundle (v4 geographic).")
    parser.add_argument("--with-tabpfn", action="store_true", help="Include TabPFN client models (requires TABPFN_TOKEN).")
    args = parser.parse_args()
    build_bundle(with_tabpfn=args.with_tabpfn)
