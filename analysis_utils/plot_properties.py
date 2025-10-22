"""
plot_properties.py
"""
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("docking_results_with_qed_logp_sa_stage2_BA_only.csv")
print(df)

# Step 2: Normalize the values
def normalize(column):
    return (column - column.min()) / (column.max() - column.min())

df['NormBinding'] = normalize(df['affinity'])
df['NormQED'] = normalize(df['QED'])
df['NormLogP'] = 1 - normalize(df['LogP'])  # Invert if smaller is better
df['NormSA'] = 1 - normalize(df['SA'])

# Step 3: Define a scoring function
w1, w2, w3, w4 = 0.7, 0.1, 0.1, 0.1 # Weights for Binding Affinity, QED, LogP, and SA
df['Score'] = (
    w1 * df['NormBinding'] +
    w2 * df['NormQED'] +
    w3 * df['NormLogP'] +
    w4 * df['NormSA']
)

plt.figure(figsize=(12, 8))
plt.subplot(2, 3, 1)
plt.scatter(df['QED'], df['affinity'], c=df['Score'], cmap='viridis')
plt.colorbar(label='Score')
plt.xlabel('QED')
plt.ylabel('Docking Score')
plt.title('QED vs Docking Score')

plt.subplot(2, 3, 2)
plt.scatter(df['LogP'], df['affinity'], c=df['Score'], cmap='viridis')
plt.colorbar(label='Score')
plt.xlabel('LogP')
plt.ylabel('Docking Score')
plt.title('LogP vs Docking Score')

plt.subplot(2, 3, 3)
plt.scatter(df['SA'], df['affinity'], c=df['Score'], cmap='viridis')
plt.colorbar(label='Score')
plt.xlabel('SA')
plt.ylabel('Docking Score')
plt.title('SA vs Docking Score')

plt.subplot(2, 3, 4)
plt.hist(df['QED'], bins=40, color='blue', alpha=0.7)
plt.xlabel('QED')
plt.ylabel('Frequency')
plt.title('QED Distribution')

plt.subplot(2, 3, 5)
plt.hist(df['LogP'], bins=40, color='green', alpha=0.7)
plt.xlabel('LogP')
plt.ylabel('Frequency')
plt.title('LogP Distribution')

plt.subplot(2, 3, 6)
plt.hist(df['SA'], bins=40, color='red', alpha=0.7)
plt.xlabel('SA')
plt.ylabel('Frequency')
plt.title('SA Distribution')

plt.tight_layout()

# # Read selected_molecules.csv (top common scaffolds) and order by QED
# selected_molecules_df = pd.read_csv("selected_molecules.csv")
# for smile in selected_molecules_df.sort_values(by="QED", ascending=False)["smiles"]:
#     print(smile)

plt.savefig("plot_properties_stage2_BA_only.png")