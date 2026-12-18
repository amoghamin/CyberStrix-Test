
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

from network_corr import NETWORK_CORR_COLS

# ---- Load datasets ----
train_df = pd.read_csv("output/train.csv")
test_df = pd.read_csv("output/test.csv")

# Match the model's feature set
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

TARGET_TYPES = ["structuring", "profile_deviation"]


def analyze_type(df, atype, dataset_name):

    # Compare selected anomaly type against normal transactions
    mask = (
        (df["is_anomaly"] == 0)
        | (df["anomaly_type"] == atype)
    )

    subset = df.loc[mask].copy()

    y = (
        subset["anomaly_type"] == atype
    ).astype(int)

    positives = int(y.sum())
    negatives = int((y == 0).sum())

    print("\n" + "=" * 75)
    print(f"{atype.upper()} - {dataset_name}")
    print("=" * 75)

    print(f"Anomaly samples : {positives}")
    print(f"Normal samples  : {negatives}")

    if positives < 2 or negatives < 2:
        print("Insufficient samples for meaningful analysis.")
        return

    results = []

    for col in FEATURE_COLS:

        x = pd.to_numeric(
            subset[col], errors="coerce"
        )

        valid = x.notna()

        if valid.sum() == 0:
            continue

        x_valid = x[valid]
        y_valid = y[valid]

        if y_valid.nunique() < 2 or x_valid.nunique() < 2:
            continue

        try:
            auc = roc_auc_score(y_valid, x_valid)

            # AUC distance from 0.5 measures individual separation
            signal = abs(auc - 0.5) * 2

            anomaly_values = x_valid[y_valid == 1]
            normal_values = x_valid[y_valid == 0]

            anomaly_mean = anomaly_values.mean()
            normal_mean = normal_values.mean()

            anomaly_median = anomaly_values.median()
            normal_median = normal_values.median()

            pooled_std = np.sqrt(
                (
                    anomaly_values.var() +
                    normal_values.var()
                ) / 2
            )

            if pooled_std > 0:
                effect_size = (
                    anomaly_mean - normal_mean
                ) / pooled_std
            else:
                effect_size = 0

            results.append({
                "Feature": col,
                "AUC": auc,
                "Signal": signal,
                "Anomaly Mean": anomaly_mean,
                "Normal Mean": normal_mean,
                "Anomaly Median": anomaly_median,
                "Normal Median": normal_median,
                "Effect Size": effect_size,
                "Missing %": (1 - valid.mean()) * 100,
            })

        except Exception:
            continue

    result_df = pd.DataFrame(results)

    if result_df.empty:
        print("No usable features found.")
        return

    # Rank by individual feature separation
    result_df = result_df.sort_values(
        "Signal", ascending=False
    )

    print("\n=== TOP 15 FEATURES BY INDIVIDUAL SIGNAL ===")

    print(
        result_df.head(15).to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}"
        )
    )

    print("\n=== POSSIBLE LEAKAGE CANDIDATES ===")

    suspects = result_df[
        (result_df["AUC"] > 0.90)
        | (result_df["AUC"] < 0.10)
    ]

    if suspects.empty:
        print("No extreme single-feature AUC detected.")
    else:
        print(
            suspects[
                ["Feature", "AUC", "Signal"]
            ].to_string(index=False)
        )

        print(
            "\nNOTE: High signal does not automatically mean leakage."
            "\nInvestigate feature construction and whether the signal"
            "\nwould be available at real investigation time."
        )


# ---- Analyze selected anomaly types ----
for atype in TARGET_TYPES:

    analyze_type(train_df, atype, "TRAIN")
    analyze_type(test_df, atype, "TEST")

print("\nAnalysis complete.")
