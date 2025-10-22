import json
import sys
import pandas as pd

def extract_toxicities(filepath, output_csv="toxicities.csv"):
    with open(filepath, "r") as f:
        raw = json.load(f)   # first parse: gives you one big string
        data = json.loads(raw)  # second parse: converts string → dict

    results = []
    targets = {
        "AMES Mutagenesis": "[Toxicity/AMES Mutagenesis] Probability",
        "SR-p53": "[Toxicity/SR-p53] Probability",
        "hERG Blockers": "[Toxicity/hERG Blockers] Probability",
        "Micronucleos": "[Toxicity/Micronucleos] Probability"
    }

    for idx, entry in data.items():
        row = {"SMILES": entry.get("SMILES", f"mol_{idx}")}
        for name, key in targets.items():
            row[name] = entry.get(key, None)
        results.append(row)

    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    print(f"✅ Saved extracted toxicities to {output_csv}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python extract_toxicities.py <input_json> [output_csv]")
    else:
        input_file = sys.argv[1]
        output_file = sys.argv[2] if len(sys.argv) > 2 else "toxicities.csv"
        extract_toxicities(input_file, output_file)
