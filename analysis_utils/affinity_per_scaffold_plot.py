from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict

# ==== Input ====
input_csv = "docking_results_with_qed_logp_sa_stage2_BA_only.csv"  
df = pd.read_csv(input_csv)
df = df.head(1000)

# ==== Get Murcko scaffolds ====
def get_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaffold)

df["scaffold"] = df["smile"].apply(get_scaffold)

# top_20 = df.head(20)
# print(top_20)
# top_20.to_csv('top_20_scaffolds_REINVENT4.csv', index=False)

# df['affinity'] = df['Binding Affinity']

# ==== Group by scaffold ====
scaffold_stats = (
    df.groupby("scaffold")
    .agg(
        scaffold_occurrence=("scaffold", "count"),
        avg_affinity=("affinity", "mean")
    )
    .reset_index()
)

# ==== Scatter plot ====
plt.figure(figsize=(8, 6))
plt.scatter(scaffold_stats["scaffold_occurrence"], scaffold_stats["avg_affinity"], alpha=0.7)
plt.xlabel("Scaffold Occurrence")
plt.ylabel("Average Affinity")
plt.title("Average Affinity vs Scaffold Occurrence")
plt.grid(True)
plt.tight_layout()
plt.savefig("affinity_per_scaffold_plot_stage2_BA_only.png")
