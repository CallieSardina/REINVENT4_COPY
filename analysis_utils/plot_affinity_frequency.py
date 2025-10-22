import pandas as pd
import matplotlib.pyplot as plt

# Load CSV file
# Replace 'data.csv' with your file path
df = pd.read_csv("docking_results_with_qed_logp_sa_stage2_BA_only.csv")

# Ensure the 'affinity' column exists
if 'affinity' not in df.columns:
    raise ValueError("The CSV file must contain a column named 'affinity'.")

# Extract affinities
affinities = df['affinity'].dropna()

# Create histogram (frequency vs affinity)
plt.figure(figsize=(8, 5))
plt.hist(affinities, bins=20, edgecolor='black')

plt.xlim(0, 10) 

# Labels and title
plt.xlabel("Binding Affinity")
plt.ylabel("Frequency")
plt.title("Binding Affinity Distribution")
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Show plot
plt.savefig("affinity_freq_stage2_BA_only.png")


