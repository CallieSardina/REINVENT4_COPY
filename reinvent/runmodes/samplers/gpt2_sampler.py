"""GPT-2 sampler compatible with Reinvent framework"""

__all__ = ["GPT2Sampler"]
import logging
from rdkit import Chem

from .sampler import Sampler, remove_duplicate_sequences, validate_smiles
from .params import SAMPLE_BATCH_SIZE
from ...models.model_factory.sample_batch import SampleBatch
from reinvent.models.model_factory.sample_batch import BatchRow, SampleBatch, SmilesState

import numpy as np 

logger = logging.getLogger(__name__)

class GPT2Sampler(Sampler):
    """Sampler for GPT-2 based models (AceGEN vocab)."""


    def sample(self, dummy=None) -> SampleBatch:
        """Samples the GPT2 model and returns a Reinvent-compatible SampleBatch."""

        # 1) build batch sizes
        batch_sizes = [SAMPLE_BATCH_SIZE] * (self.batch_size // SAMPLE_BATCH_SIZE)
        remainder = self.batch_size % SAMPLE_BATCH_SIZE
        if remainder:
            batch_sizes.append(remainder)

        # 2) collect BatchRow objects (what SampleBatch.from_list expects)
        batch_rows = []
        for bs in batch_sizes:
            seqs = self.model.sample(bs)  # list of str OR DTOs
            for seq in seqs:
                # extract SMILES string and nll robustly
                if isinstance(seq, str):
                    out = seq
                    nll = 0.0
                    inp = None
                else:
                    out = getattr(seq, "output", None) or getattr(seq, "smiles", None) or str(seq)
                    nll = float(getattr(seq, "nll", 0.0))
                    inp = getattr(seq, "input", None)
                    # print("nll: ", nll)

                # enforce types (no None, always strings)
                if out is None:
                    out = ""
                out = str(out)

                row = BatchRow(
                    input=inp,
                    output=out,
                    nll=nll,
                    smiles=out,
                    state=SmilesState.VALID,  # will be corrected by validate_smiles
                )
                batch_rows.append(row)

        # 3) create SampleBatch exactly how Reinvent expects
        sampled = SampleBatch.from_list(batch_rows)
        sampled.items1 = None  # Reinvent convention

        # 4) optionally remove duplicates (keeps Reinvent behavior)
        if self.unique_sequences:
            sampled = remove_duplicate_sequences(sampled, is_reinvent=True)

        # 5) validate SMILES and set smilies/states (same as Reinvent)
        mols = [Chem.MolFromSmiles(s, sanitize=False) if s else None for s in sampled.output]
        validated_smiles, states = validate_smiles(mols, sampled.output, isomeric=self.isomeric)
        # enforce string types for validated_smiles
        validated_smiles = [s if isinstance(s, str) else "" for s in validated_smiles]

        sampled.smilies = validated_smiles
        sampled.states = states

        # 6) Ensure items2 (output) are strings (defensive)
        # 6) Ensure items2 is a list of SMILES strings
        sampled.items2 = [getattr(x, "smiles", x) for x in sampled.items2]
        sampled.items2 = [s if isinstance(s, str) else "" for s in sampled.items2]

        # after validate_smiles
        sampled.items2 = [
            s if all(c in self.model.vocabulary.vocab for c in s.split()) else "" 
            for s in sampled.items2
        ]

        # 7) Create and attach valid_mask so scoring code can iterate
        sampled.valid_mask = np.array([s != "" for s in sampled.smilies], dtype=bool)

        # # 8) Debug snapshot (remove or comment out later)
        # print("DEBUG SampleBatch types:", {
        #     "items1": type(sampled.items1),
        #     "items2": type(sampled.items2),
        #     "items2_elem_types": [type(x).__name__ for x in sampled.items2[:10]],
        #     "smilies_elem_types": [type(x).__name__ for x in (sampled.smilies or [])[:10]],
        #     "nlls_type": type(sampled.nlls),
        #     "states_type": type(sampled.states),
        #     "valid_mask": getattr(sampled, "valid_mask", None)
        # })
        # print("DEBUG sample items2 (first 10):", sampled.items2[:10])
        # print("DEBUG sample smilies (first 10):", sampled.smilies[:10])

        return sampled

