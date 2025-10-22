from rdkit import Chem
from rdkit.Chem import AllChem
from itertools import combinations

# Input SMILES strings
# smiles1 = "OC1(c2ccccc2F)C(F)(F)C(F)(F)OC(F)(c2nnn[n@H]2)C1"  # RL3-1
# smiles2 = "O=C1CC(C(F)(F)F)(c2ccccc2)OC(c2nnn[nH]2)(F)C1(F)F"  # RL3-307
# smiles3 = "O=C1NC(c2ccccc2)(C(F)(F)F)OC(C)(c2nnn[nH]2)C12CC2"  # RL3-3861
# smiles4 = "O=C1NC(C(F)(F)F)(c2ccccc2F)OC(F)(c2nnn[nH]2)N1"  #RL3-32011

smiles1 = "CC1CCC2(C)CCC3(C)C(=CC(O)C4C5C(CCC43C)C(C)(C)C(O)C(O)C5(C)C(=O)O)C2C1C"
smiles2 = "ON=C(c1cccnc1Oc1ccc2c(c1)CCC(c1ccncc1)O2)N1CCOCC1"
smiles3 = "CC1CN(Cc2ccc(O)c(-c3cc(C(=O)NCc4ccc(F)cc4)n[nH]3)c2)CC(C)N1"
smiles4 = "CCCCC(=O)OC1CCC2(C)C(C1)CC(O)C1C2CCC2(C)C(C(C)C)CCC12"
smiles5 = "CCCNC(=O)N1CCn2c(c(C(N)=O)c(-c3cc(C(F)(F)F)ccc3OC)c2C2CC2)C1"

rl_molecules = [smiles1, smiles2, smiles3, smiles4]

for lig1, lig2 in combinations(rl_molecules, 2):
    print(lig1, lig2)
    # Convert SMILES to molecules
    mol1 = Chem.MolFromSmiles(lig1)
    mol2 = Chem.MolFromSmiles(lig2)

    # Generate fingerprints (e.g., Morgan fingerprints)
    fp1 = AllChem.GetMorganFingerprintAsBitVect(mol1, radius=2, nBits=2048)
    fp2 = AllChem.GetMorganFingerprintAsBitVect(mol2, radius=2, nBits=2048)

    # Calculate Tanimoto coefficient
    similarity = Chem.DataStructs.TanimotoSimilarity(fp1, fp2)

    print(f"Tanimoto Similarity: {similarity}")