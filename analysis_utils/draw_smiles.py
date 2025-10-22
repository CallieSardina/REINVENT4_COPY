from rdkit import Chem
from rdkit.Chem import Draw

smiles = "Cc1cccc(C(O)(c2cc(O)ccc2-c2cncnc2C)C(F)(F)F)c1"
mol = Chem.MolFromSmiles(smiles)

# Save directly as PNG
Draw.MolToFile(mol, "mol.png", size=(300,300))