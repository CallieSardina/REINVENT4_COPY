import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load the data
df = pd.read_csv("docking_results_with_qed_logp_sa_stage2_BA_only_unsorted.csv")
# df = pd.read_csv("rl_generated_full_run_nac_hex_sorted.csv")

# Display the first few rows to understand the data structure
print(df.head())

# Step 1: Filter compounds based on basic criteria
#filtered_df = df[(df['QED'] > 0.4) & (df['LogP'] < 5) & (df['SA'] < 7)]
filtered_df = df

print(f"Filtered dataset size: {len(filtered_df)}")

# Step 2: Normalize the values
def normalize(column):
    return (column - column.min()) / (column.max() - column.min())

filtered_df['NormBinding'] = normalize(filtered_df['affinity'])
filtered_df['NormQED'] = normalize(filtered_df['QED'])
filtered_df['NormLogP'] = 1 - normalize(filtered_df['LogP'])  # Invert if smaller is better
filtered_df['NormSA'] = 1 - normalize(filtered_df['SA'])

# Step 3: Define a scoring function
# Adjust weights based on priority (example: equal weightage)
w1, w2, w3, w4 = 0.7, 0.1, 0.1, 0.1  # Weights for Binding Affinity, QED, and LogP
filtered_df['Score'] = (
    w1 * filtered_df['NormBinding'] +
    w2 * filtered_df['NormQED'] +
    w3 * filtered_df['NormLogP'] +
    w4 * filtered_df['NormSA']
)

# Step 4: Rank and select the top 20 compounds
filtered_df = filtered_df.sort_values(by='Score', ascending=False)
top_5000 = filtered_df.head(5000)

# Save the top compounds to a new file
#top_5000.to_csv("rl_results/top_20_molecules.csv", index=False)
#print("Top 5000 molecules saved to rl_results/top_5000_molecules.csv")
filtered_df.to_csv("all_molecules_weighted_stage2_BA_only_unsorted.csv")

# Step 5: Visualize the results
# Scatter plots to analyze distributions
plt.figure(figsize=(12, 8))
plt.subplot(2, 3, 1)
plt.scatter(filtered_df['QED'], filtered_df['affinity'], c=filtered_df['Score'], cmap='viridis')
plt.colorbar(label='Score')
plt.xlabel('QED')
plt.ylabel('Docking Score')
plt.title('QED vs Docking Score')

plt.subplot(2, 3, 2)
plt.scatter(filtered_df['LogP'], filtered_df['affinity'], c=filtered_df['Score'], cmap='viridis')
plt.colorbar(label='Score')
plt.xlabel('LogP')
plt.ylabel('Docking Score')
plt.title('LogP vs Docking Score')

plt.subplot(2, 3, 3)
plt.scatter(filtered_df['SA'], filtered_df['affinity'], c=filtered_df['Score'], cmap='viridis')
plt.colorbar(label='Score')
plt.xlabel('SA')
plt.ylabel('Docking Score')
plt.title('SA vs Docking Score')

plt.subplot(2, 3, 4)
plt.hist(filtered_df['QED'], bins=20, color='blue', alpha=0.7)
plt.xlabel('QED')
plt.ylabel('Frequency')
plt.title('QED Distribution')

plt.subplot(2, 3, 5)
plt.hist(filtered_df['LogP'], bins=20, color='green', alpha=0.7)
plt.xlabel('LogP')
plt.ylabel('Frequency')
plt.title('LogP Distribution')

plt.subplot(2, 3, 6)
plt.hist(filtered_df['SA'], bins=20, color='red', alpha=0.7)
plt.xlabel('SA')
plt.ylabel('Frequency')
plt.title('SA Distribution')

plt.tight_layout()
plt.savefig("filter_top_molecules_stage2_BA_only_unsorted.png")

# HERE AFF FREQ
# affinities = filtered_df['affinity']
# aff_clipped = affinities.clip(lower=0, upper=10)
# print("After clipping count:", len(aff_clipped), "Min/Max:", aff_clipped.min(), aff_clipped.max())

# # Choose which to plot:
# data_to_plot = aff_clipped  # or aff_clipped

# Filter by affinity
filtered_df = filtered_df.sort_values(by='affinity', ascending=False)
top_1000 = filtered_df.head(1000)

# top_1000.to_csv("top_1000_molecules.csv", index=False) 

data_to_plot = top_1000['affinity']
# Create figure & axes explicitly (avoids multiple-figure confusion)
fig, ax = plt.subplots(figsize=(8, 5))

# Plot histogram with explicit range and bins
n, bins, patches = ax.hist(
    data_to_plot,
    bins=20,
    range=(0, 15),
    edgecolor='black',
    alpha=0.9
)

# Force x-axis limits and disable autoscale to be safe
ax.set_xlim(0, 15)
ax.set_autoscalex_on(False)

# Optional: set nice x-ticks every 1 unit
# ax.set_xticks(np.linspace(0, 10, 15))

# Labels, title, grid
ax.set_xlabel("Binding Affinity")
ax.set_ylabel("Frequency")
ax.set_title("Binding Affinity Distribution")
ax.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig("affinity_freq_filtered_stage2_BA_only_unsorted.png", dpi=300)
plt.close(fig)

print("Saved: affinity_freq_filtered.png")


# Filter by score
filtered_df = filtered_df.sort_values(by='Score', ascending=False)
top_1000 = filtered_df.head(1000)

# top_1000.to_csv("top_1000_molecules.csv", index=False) 

data_to_plot = top_1000['Score']
# Create figure & axes explicitly (avoids multiple-figure confusion)
fig, ax = plt.subplots(figsize=(8, 5))

# Plot histogram with explicit range and bins
n, bins, patches = ax.hist(
    data_to_plot,
    bins=20,
    range=(0.5, 1),
    edgecolor='black',
    alpha=0.9
)

# Force x-axis limits and disable autoscale to be safe
ax.set_xlim(0.5, 1)
ax.set_autoscalex_on(False)

# Optional: set nice x-ticks every 1 unit
# ax.set_xticks(np.linspace(0.8, 1, 11))

# Labels, title, grid
ax.set_xlabel("Score")
ax.set_ylabel("Frequency")
ax.set_title("Score Distribution")
ax.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig("score_distribution_stage2_BA_only_unsorted.png", dpi=300)
plt.close(fig)

print("Saved: score_distribution.png")

filtered_df = filtered_df.sort_values(by='Score', ascending=False)
top_1000 = filtered_df.head(1000)

# top_1000.to_csv("top_1000_molecules.csv", index=False) 

data_to_plot = top_1000['affinity']
# Create figure & axes explicitly (avoids multiple-figure confusion)
fig, ax = plt.subplots(figsize=(8, 5))

# Plot histogram with explicit range and bins
n, bins, patches = ax.hist(
    data_to_plot,
    bins=20,
    range=(0, 15),
    edgecolor='black',
    alpha=0.9
)

# Force x-axis limits and disable autoscale to be safe
ax.set_xlim(0, 15)
ax.set_autoscalex_on(False)

# Optional: set nice x-ticks every 1 unit
# ax.set_xticks(np.linspace(0, 10, 15))

# Labels, title, grid
ax.set_xlabel("Affinity")
ax.set_ylabel("Frequency")
ax.set_title("Affinities for Top Scoring Molecules")
ax.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig("aff_for_top_scoring_stage2_BA_only_unsorted.png", dpi=300)
plt.close(fig)

print("Saved: aff_score.png")
