import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.preprocessing import MinMaxScaler

# ==== Scaffold extraction helper ====
def get_scaffold(smile: str) -> str:
    try:
        mol = Chem.MolFromSmiles(smile)
        if mol is None:
            return None
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold)
    except:
        return None

# ==== Load CSV ====
df = pd.read_csv("docking_results_with_qed_logp_sa_stage1_BA_only.csv")

# Compute scaffolds
df["Scaffold"] = df["smile"].apply(get_scaffold)

# -------------------------------
# Part 1: Affinity > 7 filtering
# -------------------------------
affinity_df = df[df["affinity"] > 7].copy()

# Count molecules per scaffold
scaffold_counts = affinity_df["Scaffold"].value_counts()

# Pick top 5 scaffolds
top5_scaffolds_aff = scaffold_counts.head(5).index.tolist()

# Filter molecules belonging to top 5 scaffolds
affinity_top5_df = affinity_df[affinity_df["Scaffold"].isin(top5_scaffolds_aff)]

# Save CSV
affinity_top5_df.to_csv("top5_scaffolds_affinity_stage1_BA_only.csv", index=False)

print("Saved top5_scaffolds_affinity.csv")

# -------------------------------
# Part 2: Top 1000 scoring molecules
# -------------------------------

# Normalize features
scaler = MinMaxScaler()
df_norm = df.copy()
df_norm[["NormBinding", "NormQED", "NormLogP", "NormSA"]] = scaler.fit_transform(
    df[["affinity", "QED", "LogP", "SA"]]
)

# Compute weighted score
w1, w2, w3, w4 = 0.7, 0.1, 0.1, 0.1
df_norm["Score"] = (
    w1 * df_norm["NormBinding"] +
    w2 * df_norm["NormQED"] +
    w3 * df_norm["NormLogP"] +
    w4 * df_norm["NormSA"]
)

# Pick top 1000 scoring molecules
top1000_df = df_norm.nlargest(1000, "Score").copy()

# Count scaffolds
scaffold_counts_score = top1000_df["Scaffold"].value_counts()

# Top 5 scaffolds
top5_scaffolds_score = scaffold_counts_score.head(5).index.tolist()

# Filter
score_top5_df = df[df["Scaffold"].isin(top5_scaffolds_score)]

# Save CSV
score_top5_df.to_csv("top5_scaffolds_score_stage1_BA_only.csv", index=False)

print("Saved top5_scaffolds_score.csv")
