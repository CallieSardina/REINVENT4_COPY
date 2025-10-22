print("Loaded druglike plugin")

import numpy as np
import math
import os
import csv
from dataclasses import dataclass
from .add_tag import add_tag
from .scoring_utils import QED, LogP, SA_score, Docking 
from reinvent_plugins.components.component_results import ComponentResults

@add_tag("__component")
class BindingAffinity:
    def __init__(self, params):
        self.weight = [1.0]  # Can be made configurable via params
        self.params = params

    def __call__(self, smiles, valid_mask, **kwargs):
        valid_smiles = [s for s, v in zip(smiles, valid_mask) if v]
        if not valid_smiles:
            return self._empty_result(len(smiles))

        affinities, seed = Docking(valid_smiles)

        # Affinity [0,10] assumed to be already scaled
        affinity_scaled = np.array(affinities)

        rewards = np.array([
            0.0 if aff == 0 else aff
            for aff in affinity_scaled
        ], dtype=np.float32)

        full_rewards = np.zeros(len(smiles), dtype=np.float32)
        full_rewards[valid_mask] = rewards

        # print("scores: ", full_rewards)

        scores=[full_rewards]

        metadata = {
            "component_type": "druglike",
            "transformed_scores": [full_rewards],
            "raw_scores": [full_rewards],
            "weight": self.weight,
        }

        return ComponentResults(scores=scores)
    
    def _empty_result(self, n):
        metadata = {
            "component_type": "druglike",
            "transformed_scores": [np.zeros(n)],
            "raw_scores": [np.zeros(n)],
            "weight": self.weight,
        }

        return ComponentResults(scores=[np.zeros(n)])
