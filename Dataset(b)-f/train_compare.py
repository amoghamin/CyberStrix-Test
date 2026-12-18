import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
import joblib
from network_corr import NETWORK_CORR_COLS

# ---- Load split data ----
train_df = pd.read_csv("output/train.csv")
test_df = pd.read_csv("output/test.csv")

# FROZEN — do not edit without re-running check.py (leakage check) on the new set.
FEATURE_COLS = [
    "n_inputs",
    "n_outputs",
    "n_unique_input_addresses",
    "n_unique_output_addresses",
    "total_input_btc",
    "input_output_ratio",
    "fan_in_5plus",
    "output_min_max_ratio",
    "fee",
    "fee_ratio",
    "input_addr_is_recent_output",
    "minutes_since_addr_last_output",
    "sender_tx_count_1h",
    "sender_tx_count_24h",
    "sender_time_since_last_tx_min",
    "sender_distinct_asn_last10",
    "sender_distinct_ip_last10",
    "sender_amount_zscore",
] + NETWORK_CORR_COLS

X_train = train_df[FEATURE_COLS]
y_train = train_df["is_anomaly"]
X_test = test_df[FEATURE_COLS]
y_test = test_df["is_anomaly"]

neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
scale_pos_weight = neg / pos

print(
    f"Train imbalance: {neg} normal, {pos} anomaly, "
    f"scale_pos_weight={scale_pos_weight:.2f}\n"
)

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced", max_iter=2000, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_split=40,
        min_samples_leaf=20,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=150,
        max_depth=1,
        learning_rate=0.03,
        min_child_weight=15,
        subsample=0.7,
        colsample_bytree=0.7,
        reg_lambda=12,
        reg_alpha=1,
        gamma=0.7,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        ),       
}

results = []
overfit_results = []
trained_models = {}

# ---- Train models and evaluate ----
for name, model in models.items():
    if name in ["XGBoost", "Random Forest"]:
        weight = 3.0 if name == "XGBoost" else 2.0

        weights = train_df["anomaly_type"].apply(
            lambda x: weight if x == "structuring" else 1.0
        )

        model.fit(X_train, y_train, sample_weight=weights)
    else:
        model.fit(X_train, y_train)
    # Training predictions
    train_pred = model.predict(X_train)
    train_proba = model.predict_proba(X_train)[:, 1]

    # Test predictions
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.4).astype(int)

    # Existing test-set metrics
    results.append(
        {
            "Model": name,
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, y_proba),
            "PR-AUC": average_precision_score(y_test, y_proba),
        }
    )

    # ---- Overfitting diagnostic ----
    train_f1 = f1_score(y_train, train_pred, zero_division=0)
    test_f1 = f1_score(y_test, y_pred, zero_division=0)

    train_roc = roc_auc_score(y_train, train_proba)
    test_roc = roc_auc_score(y_test, y_proba)

    train_pr = average_precision_score(y_train, train_proba)
    test_pr = average_precision_score(y_test, y_proba)

    f1_gap = train_f1 - test_f1
    roc_gap = train_roc - test_roc
    pr_gap = train_pr - test_pr

    # Heuristic warning thresholds
    if f1_gap > 0.10 or roc_gap > 0.05 or pr_gap > 0.10:
        status = "POSSIBLE OVERFITTING"
    else:
        status = "NO LARGE GAP DETECTED"

    overfit_results.append(
        {
            "Model": name,
            "Train F1": train_f1,
            "Test F1": test_f1,
            "F1 Gap": f1_gap,
            "Train ROC-AUC": train_roc,
            "Test ROC-AUC": test_roc,
            "ROC Gap": roc_gap,
            "Train PR-AUC": train_pr,
            "Test PR-AUC": test_pr,
            "PR Gap": pr_gap,
            "Status": status,
        }
    )

    trained_models[name] = (model, y_pred, y_proba)

# ---- Existing model comparison ----
results_df = pd.DataFrame(results)

print("=== Model Comparison (test set) ===")
print(results_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# ---- Overfitting report ----
overfit_df = pd.DataFrame(overfit_results)

print("\n=== OVERFITTING DIAGNOSTIC ===")
print(
    overfit_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}",
    )
)

print("\n=== OVERFITTING SUMMARY ===")
for _, row in overfit_df.iterrows():
    print(f"{row['Model']}: {row['Status']}")

# ---- Confusion matrix + per-anomaly-type recall for each model ----
for name, (model, y_pred, y_proba) in trained_models.items():
    print(f"\n=== {name}: Confusion Matrix ===")
    cm = confusion_matrix(y_test, y_pred)

    print("        Pred Normal  Pred Anomaly")
    print(f"True Normal   {cm[0][0]:>6}       {cm[0][1]:>6}")
    print(f"True Anomaly  {cm[1][0]:>6}       {cm[1][1]:>6}")

    test_df["pred"] = y_pred

    print(f"=== {name}: Recall by anomaly_type ===")
    for atype in test_df[test_df["is_anomaly"] == 1]["anomaly_type"].unique():
        subset = test_df[test_df["anomaly_type"] == atype]
        caught = (subset["pred"] == 1).sum()
        total = len(subset)

        print(f"  {atype}: {caught}/{total} caught ({caught / total:.1%})")

# ---- Save best model (by PR-AUC, most meaningful for imbalanced data) ----
best_name = results_df.loc[results_df["PR-AUC"].idxmax(), "Model"]
best_model, best_pred, best_proba = trained_models[best_name]

joblib.dump(best_model, "output/baseline_model.pkl")

print(
    f"\nBest model by PR-AUC: {best_name} "
    "-> saved to output/baseline_model.pkl"
)

# ---- Save XGBoost test-set predictions for alert-tagging ----
xgb_model, xgb_pred, xgb_proba = trained_models["XGBoost"]

xgb_scores = test_df[
    ["txid", "canonical_wallet_id", "is_anomaly", "anomaly_type"]
].copy()

xgb_scores["xgb_pred"] = xgb_pred
xgb_scores["xgb_proba"] = xgb_proba

xgb_scores.to_csv("output/xgboost_test_scores.csv", index=False)

print("XGBoost test-set scores -> output/xgboost_test_scores.csv")


# ---- Train/Test AUC, Gini and KS ----
from sklearn.metrics import roc_curve

print("\n=== TRAIN / TEST AUC, GINI & KS ===")

for name, (model, y_pred, y_proba) in trained_models.items():

    # Train metrics
    train_proba = model.predict_proba(X_train)[:, 1]
    train_auc = roc_auc_score(y_train, train_proba)
    train_gini = 2 * train_auc - 1

    train_fpr, train_tpr, _ = roc_curve(y_train, train_proba)
    train_ks = max(train_tpr - train_fpr)

    # Test metrics
    test_auc = roc_auc_score(y_test, y_proba)
    test_gini = 2 * test_auc - 1

    test_fpr, test_tpr, _ = roc_curve(y_test, y_proba)
    test_ks = max(test_tpr - test_fpr)

    print(f"\n{name}")
    print(f"Train AUC   : {train_auc:.4f}")
    print(f"Train Gini  : {train_gini:.4f}")
    print(f"Train KS    : {train_ks:.4f}")
    print(f"Test AUC    : {test_auc:.4f}")
    print(f"Test Gini   : {test_gini:.4f}")
    print(f"Test KS     : {test_ks:.4f}")
