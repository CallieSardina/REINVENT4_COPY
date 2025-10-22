import pandas as pd
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

# -----------------
# Helper functions
# -----------------
def get_scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaffold)

def normalize(column: pd.Series) -> pd.Series:
    return (column - column.min()) / (column.max() - column.min())

def process_file(input_csv, prefix, top_n=100):
    df = pd.read_csv(input_csv)

    # Drop rows with missing values
    df = df.dropna(subset=["affinity", "QED", "LogP", "SA"]).copy()

    # Normalized values
    df['NormBinding'] = normalize(df['affinity'])
    df['NormQED'] = normalize(df['QED'])
    df['NormLogP'] = 1 - normalize(df['LogP'])  # smaller LogP is better
    df['NormSA'] = 1 - normalize(df['SA'])      # smaller SA is better

    # Weighted score
    w1, w2, w3, w4 = 0.7, 0.1, 0.1, 0.1
    df['Score'] = (
        w1 * df['NormBinding'] +
        w2 * df['NormQED'] +
        w3 * df['NormLogP'] +
        w4 * df['NormSA']
    )

    # Compute scaffolds for all molecules
    df["scaffold"] = df["smile"].apply(get_scaffold)

    # Top-N subsets
    # top_affinity = df.sort_values("affinity", ascending=False).head(top_n).copy()
    sorted_aff = df.sort_values("affinity", ascending=False)  
    top_affinity = sorted_aff.iloc[500:1000].copy()
    top_score = df.sort_values("Score", ascending=False).head(top_n).copy()

    return df, top_affinity, top_score

def plot_scaffold_bars(df1_top, df2_top, label1, label2, mode="affinity"):
    """
    df1_top, df2_top: top-N DataFrames (either by affinity or score)
    label1, label2: dataset names ("REINVENT1", "REINVENT4")
    mode: "affinity" or "score"
    """
    # Count scaffolds
    sc1 = df1_top.groupby("scaffold").agg({"affinity":"mean","Score":"mean"}).reset_index()
    sc2 = df2_top.groupby("scaffold").agg({"affinity":"mean","Score":"mean"}).reset_index()

    # Assign scaffold IDs
    all_scaffolds = pd.concat([sc1[["scaffold"]], sc2[["scaffold"]]]).drop_duplicates().reset_index(drop=True)
    all_scaffolds["scaffold_id"] = [f"S{i+1}" for i in range(len(all_scaffolds))]
    all_scaffolds.to_csv(f"scaffold_id_lookup_{mode}.csv", index=False)

    # Merge scaffold IDs into each df
    sc1 = sc1.merge(all_scaffolds, on="scaffold")
    sc2 = sc2.merge(all_scaffolds, on="scaffold")

    # Mark common scaffolds
    common_scaffolds = set(sc1["scaffold"]).intersection(set(sc2["scaffold"]))

    # Select metric
    metric = "affinity" if mode == "affinity" else "Score"
    asc = False if mode == "affinity" else False

    # Build plotting frame
    plot_df = pd.concat([
        sc1[["scaffold_id", metric]].assign(dataset=label1),
        sc2[["scaffold_id", metric]].assign(dataset=label2)
    ])

    # Sort scaffolds by average metric
    order = (
        plot_df.groupby("scaffold_id")[metric]
        .mean()
        .sort_values(ascending=asc)
        .index
    )
    plot_df["scaffold_id"] = pd.Categorical(plot_df["scaffold_id"], categories=order, ordered=True)

    # Color scheme: orange if common, blue otherwise
    colors = []
    for sid in order:
        sc = all_scaffolds.loc[all_scaffolds["scaffold_id"] == sid, "scaffold"].values[0]
        if sc in common_scaffolds:
            colors.append("orange")
        else:
            colors.append("steelblue")

    # Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_df.groupby("scaffold_id")[metric].mean().loc[order].plot(
        kind="bar",
        color=colors,
        ax=ax
    )

    ax.set_ylabel(metric.capitalize())
    ax.set_xlabel("Scaffold ID")
    ax.set_title(f"Top scaffolds by {metric} ({label1} vs {label2})")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(f"scaffold_barplot_{mode}.png", dpi=300)
    plt.close()
    print(f"Saved scaffold bar plot for {mode}")

# -----------------
# Run both datasets
# -----------------
reinvent4_df, reinvent4_aff, reinvent4_score = process_file(
    "docking_results_with_qed_logp_sa_REINVENT4.csv", "REINVENT4", top_n=500
)
reinvent1_df, reinvent1_aff, reinvent1_score = process_file(
    "docking_results_with_qed_logp_sa_REINVENT1.csv", "REINVENT1"
)

# -----------------
# Generate scaffold plots
# -----------------
plot_scaffold_bars(reinvent1_aff, reinvent4_aff, "REINVENT1", "REINVENT4", mode="affinity")
plot_scaffold_bars(reinvent1_score, reinvent4_score, "REINVENT1", "REINVENT4", mode="score")





# import pandas as pd
# from rdkit import Chem
# from rdkit.Chem.Scaffolds import MurckoScaffold
# import matplotlib.pyplot as plt

# # ----------------------------
# # 1. Load CSV files
# # ----------------------------
# file1 = "docking_results_with_qed_logp_sa_REINVENT1.csv"
# file2 = "docking_results_with_qed_logp_sa_REINVENT4.csv"

# df1 = pd.read_csv(file1)
# df2 = pd.read_csv(file2)

# # ----------------------------
# # 2. Compute scaffolds
# # ----------------------------
# def get_scaffold(smiles):
#     if not isinstance(smiles, str) or smiles.strip() == "":
#         return None
#     mol = Chem.MolFromSmiles(smiles)
#     if mol is None:
#         return None
#     scaffold = MurckoScaffold.GetScaffoldForMol(mol)
#     return Chem.MolToSmiles(scaffold)

# for df in [df1, df2]:
#     df["scaffold"] = df["smile"].apply(get_scaffold)

# # ----------------------------
# # 3. Assign numeric IDs + save mapping
# # ----------------------------
# all_scaffolds_unique = pd.Series(pd.concat([df1["scaffold"], df2["scaffold"]]).dropna().unique())
# scaffold_to_id = {scaf: i for i, scaf in enumerate(all_scaffolds_unique, start=1)}

# for df in [df1, df2]:
#     df["scaffold_id"] = df["scaffold"].map(scaffold_to_id)

# # Save mapping
# scaffold_map = pd.DataFrame(list(scaffold_to_id.items()), columns=["scaffold", "scaffold_id"])
# scaffold_map.to_csv("scaffold_id_mapping.csv", index=False)

# # ----------------------------
# # 4. Find common scaffolds
# # ----------------------------
# common_scaffolds = set(df1["scaffold"].dropna()) & set(df2["scaffold"].dropna())

# # ----------------------------
# # 5. Normalize values for scoring
# # ----------------------------
# def normalize(series):
#     return (series - series.min()) / (series.max() - series.min())

# for df in [df1, df2]:
#     df["NormBinding"] = normalize(df["affinity"])
#     df["NormQED"] = normalize(df["QED"])
#     df["NormLogP"] = normalize(df["LogP"])
#     df["NormSA"] = normalize(df["SA"])
#     # Scoring function
#     w1, w2, w3, w4 = 0.7, 0.1, 0.1, 0.1
#     df["Score"] = (
#         w1 * df["NormBinding"] +
#         w2 * df["NormQED"] +
#         w3 * df["NormLogP"] +
#         w4 * df["NormSA"]
#     )

# # ----------------------------
# # 6. Aggregate by scaffold
# # ----------------------------
# def scaffold_summary(df):
#     return df.groupby(["scaffold", "scaffold_id"]).agg({
#         "affinity": "mean",
#         "Score": "mean"
#     }).reset_index()

# scaf1 = scaffold_summary(df1)
# scaf2 = scaffold_summary(df2)
# all_scaffolds = pd.concat([scaf1, scaf2], axis=0).groupby(["scaffold", "scaffold_id"]).mean().reset_index()
# all_scaffolds = scaf2.groupby(["scaffold", "scaffold_id"]).mean().reset_index()

# # ----------------------------
# # 7. Plot top scaffolds
# # ----------------------------
# def plot_scaffolds(df, metric, top_n=10):
#     # Select top scaffolds by metric
#     top_df = df.sort_values(by=metric, ascending=False).head(top_n)

#     # Assign colors: orange if scaffold is in common_scaffolds, else blue
#     colors = [
#         "orange" if scaf in common_scaffolds else "steelblue"
#         for scaf in top_df["scaffold"]
#     ]

#     # ---- Plot only top scaffolds ----
#     plt.figure(figsize=(12, 6))
#     x = range(len(top_df))  # categorical positions
#     plt.bar(x, top_df[metric], color=colors)

#     # Replace x ticks with scaffold IDs
#     plt.xticks(x, top_df["scaffold_id"], rotation=75, ha="right")

#     plt.xlabel("Scaffold ID")
#     plt.ylabel(metric)
#     plt.title(f"Top {top_n} Scaffolds by {metric} (orange = common scaffolds)")
#     plt.tight_layout()
#     plt.savefig(f"scaffold_stats_{metric}.png", dpi=300)
#     plt.close()
# # def plot_scaffolds(df, metric, top_n=10):
# #     top_df = df.sort_values(by=metric, ascending=False).head(top_n)

# #     # ---- Scaffold stats ----
# #     scaffold_stats = (
# #         df.groupby("scaffold_id")
# #         .agg(total_count=("scaffold_id", "count"))
# #         .reset_index()
# #     )

# #     top_scaffold_counts = top_df["scaffold_id"].value_counts().reset_index()
# #     top_scaffold_counts.columns = ["scaffold_id", "top_count"]

# #     scaffold_stats = scaffold_stats.merge(top_scaffold_counts, on="scaffold_id", how="left")
# #     scaffold_stats["top_count"] = scaffold_stats["top_count"].fillna(0).astype(int)

# #     # ---- Plot ----
# #     plt.figure(figsize=(12, 6))
# #     plt.bar(scaffold_stats["scaffold_id"], scaffold_stats["total_count"], label="All molecules", color="steelblue")
# #     plt.bar(scaffold_stats["scaffold_id"], scaffold_stats["top_count"], label=f"Top {top_n} by {metric}", color="orange")
# #     plt.xlabel("Scaffold ID")
# #     plt.ylabel("Counts")
# #     plt.title(f"Scaffold statistics – {metric}")
# #     plt.legend()
# #     plt.tight_layout()
# #     plt.savefig(f"scaffold_stats_{metric}.png", dpi=300)
# #     plt.close()

# plot_scaffolds(all_scaffolds, "affinity", top_n=50)
# plot_scaffolds(all_scaffolds, "Score", top_n=50)


# # import pandas as pd
# # from rdkit import Chem
# # from rdkit.Chem.Scaffolds import MurckoScaffold
# # import matplotlib.pyplot as plt

# # # ----------------------------
# # # 1. Load CSV files
# # # ----------------------------
# # file1 = "docking_results_with_qed_logp_sa_REINVENT1.csv"
# # file2 = "docking_results_with_qed_logp_sa_REINVENT4.csv"

# # df1 = pd.read_csv(file1)
# # df2 = pd.read_csv(file2)

# # # ----------------------------
# # # 2. Compute scaffolds
# # # ----------------------------
# # def get_scaffold(smiles):
# #     if not isinstance(smiles, str) or smiles.strip() == "":
# #         return None
# #     mol = Chem.MolFromSmiles(smiles)
# #     if mol is None:
# #         return None
# #     scaffold = MurckoScaffold.GetScaffoldForMol(mol)
# #     return Chem.MolToSmiles(scaffold)

# # df1["Scaffold"] = df1["smile"].apply(get_scaffold)
# # df2["Scaffold"] = df2["smile"].apply(get_scaffold)

# # # ----------------------------
# # # Assign numeric IDs + save mapping
# # # ----------------------------
# # all_scaffolds_unique = pd.Series(pd.concat([df1["Scaffold"], df2["Scaffold"]]).dropna().unique())
# # scaffold_to_id = {scaf: i for i, scaf in enumerate(all_scaffolds_unique, start=1)}

# # for df in [df1, df2]:
# #     df["scaffold_id"] = df["Scaffold"].map(scaffold_to_id)

# # # Save mapping
# # scaffold_map = pd.DataFrame(list(scaffold_to_id.items()), columns=["Scaffold", "scaffold_id"])
# # scaffold_map.to_csv("scaffold_id_mapping.csv", index=False)

# # # ----------------------------
# # # 3. Find common scaffolds
# # # ----------------------------
# # common_scaffolds = set(df1["Scaffold"].dropna()) & set(df2["Scaffold"].dropna())
# # print("Common Scaffolds: ", common_scaffolds)

# # # ----------------------------
# # # 4. Normalize values for scoring
# # # ----------------------------
# # def normalize(series):
# #     return (series - series.min()) / (series.max() - series.min())

# # for df in [df1, df2]:
# #     df["NormBinding"] = normalize(df["affinity"])   # binding = affinity
# #     df["NormQED"] = normalize(df["QED"])
# #     df["NormLogP"] = normalize(df["LogP"])
# #     df["NormSA"] = normalize(df["SA"])
# #     # Scoring function
# #     w1, w2, w3, w4 = 0.7, 0.1, 0.1, 0.1
# #     df["Score"] = (
# #         w1 * df["NormBinding"] +
# #         w2 * df["NormQED"] +
# #         w3 * df["NormLogP"] +
# #         w4 * df["NormSA"]
# #     )

# # # ----------------------------
# # # 5. Aggregate by scaffold
# # # ----------------------------
# # def scaffold_summary(df):
# #     return df.groupby("Scaffold").agg({
# #         "affinity": "mean",
# #         "Score": "mean"
# #     }).reset_index()

# # scaf1 = scaffold_summary(df1)
# # scaf2 = scaffold_summary(df2)

# # # Combine both datasets
# # all_scaffolds = pd.concat([scaf1, scaf2], axis=0).groupby("Scaffold").mean().reset_index()

# # # ----------------------------
# # # 6. Plot bar graphs
# # # ----------------------------
# # def plot_scaffolds(df, metric, top_k=1000):
# #     top_df = df.sort_values(by=metric, ascending=False).head(top_k)
# #     colors = ["orange" if scaf in common_scaffolds else "steelblue" for scaf in top_df["Scaffold"]]

# #     scaffold_stats = (
# #         df.groupby("scaffold_id")
# #         .agg(total_count=("scaffold_id", "count"))
# #         .reset_index()
# #     )

# #     plt.figure(figsize=(10,6))
# #     plt.bar(scaffold_stats["scaffold_id"], top_df[metric], color=colors)
# #     plt.xticks(rotation=90)
# #     plt.ylabel(metric)
# #     plt.title(f"Top {top_k} Scaffolds by {metric}")
# #     plt.tight_layout()
# #     plt.savefig(f"scaffold_counts_top{top_k}_{metric}.png")

# # plot_scaffolds(all_scaffolds, "affinity", top_k=1000)
# # plot_scaffolds(all_scaffolds, "Score", top_k=1000)


# # import argparse
# # import pandas as pd
# # import matplotlib.pyplot as plt
# # from rdkit import Chem
# # from rdkit.Chem.Scaffolds import MurckoScaffold

# # # ==== Scaffold extraction ====
# # def get_scaffold(smiles):
# #     if not isinstance(smiles, str) or smiles.strip() == "":
# #         return None
# #     mol = Chem.MolFromSmiles(smiles)
# #     if mol is None:
# #         return None
# #     scaffold = MurckoScaffold.GetScaffoldForMol(mol)
# #     return Chem.MolToSmiles(scaffold)

# # # ==== Normalize ====
# # def normalize(column):
# #     return (column - column.min()) / (column.max() - column.min())

# # def main(csv1, csv2, k, sort_by):
# #     # ---- Load and combine ----
# #     df1 = pd.read_csv(csv1)
# #     df2 = pd.read_csv(csv2)
# #     # df = df2
# #     df = pd.concat([df1, df2], ignore_index=True)

# #     # ---- Scaffold assignment ----
# #     df["scaffold"] = df["smile"].apply(get_scaffold)

# #     # Assign numeric IDs for scaffolds
# #     scaffold_to_id = {scaf: i for i, scaf in enumerate(df["scaffold"].dropna().unique(), start=1)}
# #     df["scaffold_id"] = df["scaffold"].map(scaffold_to_id)

# #     # Save scaffold mapping separately
# #     scaffold_map = pd.DataFrame(list(scaffold_to_id.items()), columns=["scaffold", "scaffold_id"])
# #     scaffold_map.to_csv("scaffold_id_mapping.csv", index=False)

# #     # ---- Normalization + Score ----
# #     df['NormBinding'] = normalize(df['affinity'])
# #     df['NormQED'] = normalize(df['QED'])
# #     df['NormLogP'] = 1 - normalize(df['LogP'])  
# #     df['NormSA'] = 1 - normalize(df['SA'])    

# #     w1, w2, w3, w4 = 0.7, 0.1, 0.1, 0.1
# #     df['Score'] = (
# #         w1 * df['NormBinding'] +
# #         w2 * df['NormQED'] +
# #         w3 * df['NormLogP'] +
# #         w4 * df['NormSA']
# #     )

# #     # ---- Pick top-k ----
# #     if sort_by.lower() == "score":
# #         top_df = df.sort_values("Score", ascending=False).head(k)
# #     elif sort_by.lower() == "affinity":
# #         top_df = df.sort_values("affinity", ascending=False).head(k)
# #     else:
# #         raise ValueError("sort_by must be 'score' or 'affinity'")

# #     # ---- Scaffold stats ----
# #     scaffold_stats = (
# #         df.groupby("scaffold_id")
# #         .agg(total_count=("scaffold_id", "count"))
# #         .reset_index()
# #     )

# #     top_scaffold_counts = top_df["scaffold_id"].value_counts().reset_index()
# #     top_scaffold_counts.columns = ["scaffold_id", "top_count"]

# #     scaffold_stats = scaffold_stats.merge(top_scaffold_counts, on="scaffold_id", how="left")
# #     scaffold_stats["top_count"] = scaffold_stats["top_count"].fillna(0).astype(int)

# #     # ---- Plot ----
# #     plt.figure(figsize=(12, 6))
# #     plt.bar(scaffold_stats["scaffold_id"], scaffold_stats["total_count"], label="All molecules")

# #     # Overlay colored portions for top-k counts
# #     plt.bar(
# #         scaffold_stats["scaffold_id"],
# #         scaffold_stats["top_count"],
# #         color="orange",
# #         label=f"Top {k} ({sort_by})"
# #     )

# #     plt.xticks(rotation=90)
# #     plt.ylabel("Molecule Count")
# #     plt.xlabel("Scaffold ID")
# #     plt.title(f"Scaffold Counts with Top-{k} Highlighted ({sort_by})")
# #     plt.legend()
# #     plt.tight_layout()
# #     plt.savefig(f"scaffold_counts_top{k}_{sort_by}.png", dpi=300)
# #     plt.show()

# # if __name__ == "__main__":
# #     parser = argparse.ArgumentParser()
# #     parser.add_argument("--csv1", type=str, required=True, help="First input CSV")
# #     parser.add_argument("--csv2", type=str, required=True, help="Second input CSV")
# #     parser.add_argument("--k", type=int, default=20, help="Top-k molecules to highlight")
# #     parser.add_argument("--sort_by", type=str, choices=["score", "affinity"], default="score")
# #     args = parser.parse_args()

# #     main(args.csv1, args.csv2, args.k, args.sort_by)
