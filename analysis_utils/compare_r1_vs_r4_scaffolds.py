import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

# -----------------
# Helper function
# -----------------
def get_scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaffold)

def normalize(column: pd.Series) -> pd.Series:
    return (column - column.min()) / (column.max() - column.min())

# -----------------
# Process one dataset
# -----------------
def process_file(input_csv, prefix, top_n=100):
    df = pd.read_csv(input_csv)

    # Filter invalid rows
    df = df.dropna(subset=["affinity", "QED", "LogP", "SA"]).copy()

    # Add normalized columns + Score
    df['NormBinding'] = normalize(df['affinity'])
    df['NormQED'] = normalize(df['QED'])
    df['NormLogP'] = 1 - normalize(df['LogP'])  # Invert if smaller is better
    df['NormSA'] = 1 - normalize(df['SA'])

    # Weighted score
    w1, w2, w3, w4 = 0.7, 0.1, 0.1, 0.1
    df['Score'] = (
        w1 * df['NormBinding'] +
        w2 * df['NormQED'] +
        w3 * df['NormLogP'] +
        w4 * df['NormSA']
    )

    # Compute scaffold for all molecules (not just top-N)
    df["scaffold"] = df["smile"].apply(get_scaffold)

    print(f"{prefix} dataset size: {len(df)}")

    # Top N by affinity (lowest)
    top_affinity = df.sort_values("affinity").head(top_n).copy()
    top_affinity.to_csv(f"{prefix}_top_affinity.csv", index=False)

    # Top N by score (highest)
    top_score = df.sort_values("Score", ascending=False).head(top_n).copy()
    top_score.to_csv(f"{prefix}_top_score.csv", index=False)

    return df, top_affinity, top_score

# def process_file(input_csv, prefix, top_n=100):
#     df = pd.read_csv(input_csv)

#     # Filter invalid rows
#     df = df.dropna(subset=["affinity", "QED", "LogP", "SA"]).copy()

#     # -----------------
#     # Add normalized columns + Score
#     # -----------------
#     df['NormBinding'] = normalize(df['affinity'])
#     df['NormQED'] = normalize(df['QED'])
#     df['NormLogP'] = 1 - normalize(df['LogP'])  # Invert if smaller is better
#     df['NormSA'] = 1 - normalize(df['SA'])

#     # Weights: Binding (0.7), QED (0.1), LogP (0.1), SA (0.1)
#     w1, w2, w3, w4 = 0.7, 0.1, 0.1, 0.1
#     df['Score'] = (
#         w1 * df['NormBinding'] +
#         w2 * df['NormQED'] +
#         w3 * df['NormLogP'] +
#         w4 * df['NormSA']
#     )

#     print(f"{prefix} dataset size: {len(df)}")

#     # -----------------
#     # Top N by affinity (lowest first)
#     # -----------------
#     top_affinity = df.sort_values("affinity").head(top_n).copy()
#     top_affinity["scaffold"] = top_affinity["smile"].apply(get_scaffold)
#     top_affinity.to_csv(f"{prefix}_top_affinity.csv", index=False)

#     # -----------------
#     # Top N by Score (highest first)
#     # -----------------
#     top_score = df.sort_values("Score", ascending=False).head(top_n).copy()
#     top_score["scaffold"] = top_score["smile"].apply(get_scaffold)
#     top_score.to_csv(f"{prefix}_top_score.csv", index=False)

#     return top_affinity, top_score

# -----------------
# Run both datasets
# -----------------
reinvent4_df, reinvent4_aff, reinvent4_score = process_file(
    "docking_results_with_qed_logp_sa_REINVENT4.csv", "REINVENT4"
)
reinvent1_df, reinvent1_aff, reinvent1_score = process_file(
    "docking_results_with_qed_logp_sa_REINVENT1.csv", "REINVENT1"
)
# reinvent4_aff, reinvent4_score = process_file(
#     "docking_results_with_qed_logp_sa_REINVENT4.csv", "REINVENT4"
# )
# reinvent1_aff, reinvent1_score = process_file(
#     "docking_results_with_qed_logp_sa_REINVENT1.csv", "REINVENT1"
# )

# -----------------
# Compare scaffolds by aff and score
# -----------------
# common_scaffolds = set(reinvent4_aff["scaffold"]).intersection(set(reinvent1_aff["scaffold"]))
# print(f"Common scaffolds (affinity top-100): {len(common_scaffolds)}")

# common_scaffolds = set(reinvent4_score["scaffold"]).intersection(set(reinvent1_score["scaffold"]))
# print(f"Common scaffolds (score top-100): {len(common_scaffolds)}")

# pd.DataFrame({"scaffold": list(common_scaffolds)}).to_csv("common_scaffolds_top_100_by_score.csv", index=False)

# Count molecules per scaffold in the *full datasets*
# -----------------
# Count scaffolds in each dataset
# -----------------
reinvent1_scaffold_counts = reinvent1_df.groupby("scaffold").size().reset_index(name="count_reinvent1")
reinvent4_scaffold_counts = reinvent4_df.groupby("scaffold").size().reset_index(name="count_reinvent4")

# -----------------
# Restrict to *common scaffolds only*
# -----------------
common_scaffolds = set(reinvent1_scaffold_counts["scaffold"]).intersection(
    set(reinvent4_scaffold_counts["scaffold"])
)

# Filter counts to common scaffolds
reinvent1_scaffold_counts = reinvent1_scaffold_counts[
    reinvent1_scaffold_counts["scaffold"].isin(common_scaffolds)
]
reinvent4_scaffold_counts = reinvent4_scaffold_counts[
    reinvent4_scaffold_counts["scaffold"].isin(common_scaffolds)
]

# -----------------
# Merge counts for common scaffolds only
# -----------------
scaffold_counts = (
    reinvent1_scaffold_counts
    .merge(reinvent4_scaffold_counts, on="scaffold", how="inner")
)

# Add total count
scaffold_counts["total_count"] = (
    scaffold_counts["count_reinvent1"] + scaffold_counts["count_reinvent4"]
)

# Save
scaffold_counts.to_csv("scaffold_molecule_counts_common.csv", index=False)

print(scaffold_counts.sort_values("total_count", ascending=False).head())
