import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


import pandas as pd
import numpy as np

def analyze_run(file, run_name):
    # Load data
    df = pd.read_csv(file)

    def normalize(column):
        return (column - column.min()) / (column.max() - column.min())

    df['NormBinding'] = normalize(df['affinity'])
    df['NormQED'] = normalize(df['QED'])
    df['NormLogP'] = 1 - normalize(df['LogP'])  # Invert if smaller is better
    df['NormSA'] = 1 - normalize(df['SA'])

    # Step 3: Define a scoring function
    # Adjust weights based on priority (example: equal weightage)
    w1, w2, w3, w4 = 0.7, 0.1, 0.1, 0.1  # Weights for Binding Affinity, QED, and LogP
    df['score'] = (
        w1 * df['NormBinding'] +
        w2 * df['NormQED'] +
        w3 * df['NormLogP'] +
        w4 * df['NormSA']
    )

    # --- Top 1000 by affinity (ascending if lower is better) ---
    top_affinity = df.sort_values(by="affinity", ascending=False).head(1000)
    top_affinity.to_csv(f"{run_name}_top1000_affinity.csv", index=False)

    # --- Top 1000 by score (descending if higher is better) ---
    top_score = df.sort_values(by="score", ascending=False).head(1000)
    top_score.to_csv(f"{run_name}_top1000_score.csv", index=False)

    # --- 1000 closest to mean affinity ---
    mean_affinity = df["affinity"].mean()
    df["affinity_dist"] = (df["affinity"] - mean_affinity).abs()
    mean_affinity_1000 = df.sort_values(by="affinity_dist").head(1000).drop(columns=["affinity_dist"])
    mean_affinity_1000.to_csv(f"{run_name}_mean1000_affinity.csv", index=False)

    # --- 1000 closest to mean score ---
    mean_score = df["score"].mean()
    df["score_dist"] = (df["score"] - mean_score).abs()
    mean_score_1000 = df.sort_values(by="score_dist").head(1000).drop(columns=["score_dist"])
    mean_score_1000.to_csv(f"{run_name}_mean1000_score.csv", index=False)

    # --- Print summary ---
    print(f"=== {run_name} ===")
    print(f"Mean affinity (full dataset): {mean_affinity:.4f}")
    print(f"Mean score (full dataset): {mean_score:.4f}")
    print(f"Top 1000 affinity mean: {top_affinity['affinity'].mean():.4f}")
    print(f"Top 1000 score mean: {top_score['score'].mean():.4f}")
    print()

# Example usage for two runs
analyze_run("docking_results_with_qed_logp_sa_stage1_BA_only.csv", "stage1_BA_only")
analyze_run("docking_results_with_qed_logp_sa_REINVENT4.csv", "REINVENT4_original")

# # Load the data
# #df = pd.read_csv("docking_results_with_qed_logp_sa_stage1_BA_only.csv")
# df = pd.read_csv("docking_results_with_qed_logp_sa_REINVENT4.csv")

# # Sort by affinity (ascending: lowest affinity values first)
# df_sorted = df.sort_values(by="affinity", ascending=False)

# # Select top 1000 rows
# top_1000 = df_sorted.head(1000)

# # Compute mean and median of affinity
# affinity_mean_top = top_1000["affinity"].mean()
# affinity_median_top = top_1000["affinity"].median()

# print(f"Top 1000 Mean affinity: {affinity_mean_top}")
# print(f"Top 1000 Median affinity: {affinity_median_top}")
"""
REINVENT 4 
    All molecules:
        Mean affinity: 4.895648188292509
        Median affinity: 5.0
    Top 1000 molecules:
        Top 1000 Mean affinity: 7.301800000000001
        Top 1000 Median affinity: 7.3


REINVENT 4 BA only
    All molecules: 
        Mean affinity: 7.312457182030279
        Median affinity: 7.5
    Top 1000 molecules:
        Top 1000 Mean affinity: 10.6624
        Top 1000 Median affinity: 10.6

"""