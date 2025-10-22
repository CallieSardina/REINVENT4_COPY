import pandas as pd
import matplotlib.pyplot as plt

def plot_metrics(r1_csv, r4_csv, output="metrics_over_time_r4_stage1_BA_only_unsorted.png"):
    # Load CSVs
    df_r1 = pd.read_csv(r1_csv).head(200000)
    df_r4 = pd.read_csv(r4_csv).head(200000)

    # Normalize column names
    df_r1 = df_r1.rename(columns=lambda x: x.strip().lower())
    df_r4 = df_r4.rename(columns=lambda x: x.strip().lower())

    df_r4["episode"] = range(1, len(df_r4) + 1)

    # Metrics to plot
    metrics = ["sa", "qed", "logp", "affinity"]

    fig, axes = plt.subplots(1, 4, figsize=(20, 4), sharex=False)
    axes = axes.flatten()

    window = 500  # adjust for more/less smoothing
    df_r4["qed"] = df_r4["qed"].rolling(window, min_periods=1).mean()
    df_r4["logp"] = df_r4["logp"].rolling(window, min_periods=1).mean()
    df_r4["sa"] = df_r4["sa"].rolling(window, min_periods=1).mean()
    df_r4["affinity"] = df_r4["affinity"].rolling(window, min_periods=1).mean()

    

    # # Plot R1 metrics (row 1)
    # for i, metric in enumerate(metrics):
    #     ax = axes[i]
    #     ax.plot(df_r1["episode"], df_r1[metric], alpha=0.7, label=f"R1 {metric.upper()}")
    #     ax.set_title(f"R1 {metric.upper()} over time")
    #     ax.set_xlabel("Episode")
    #     ax.set_ylabel(metric.upper())
    #     ax.legend()

    # Plot R4 metrics (row 2)
    colors = ['blue', 'green', 'red', 'orange']
    for i, metric in enumerate(metrics):
        ax = axes[i]
        ax.plot(df_r4["episode"], df_r4[metric], alpha=0.7, color=colors[i])
        ax.set_title(f"REINVENT 4 {metric.upper()} over time")
        ax.set_xlabel("RL learning step")
        ax.set_ylabel(metric.upper())
        ax.legend()

    plt.tight_layout()
    plt.savefig(output, dpi=300)
    plt.close()
    print(f"Saved plot as {output}")

# Load data
plot_metrics("docking_results_with_qed_logp_sa_REINVENT1.csv",
             "docking_results_with_qed_logp_sa_stage1_BA_only_unsorted.csv")


