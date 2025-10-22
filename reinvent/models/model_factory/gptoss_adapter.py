"""Adapter for GPT-2 based Reinvent model"""

from __future__ import annotations

from reinvent.models.model_factory.model_adapter import (
    ModelAdapter,
    SampledSequencesDTO,
    BatchLikelihoodDTO,
)
from reinvent.models.reinvent.model_GPTOSS import GPTOSSModel
import torch
from typing import List, Tuple


class GPTOSSAdapter(ModelAdapter):
    def likelihood(self, sequences: torch.Tensor) -> torch.Tensor:
        return self.model.likelihood(sequences)

    def likelihood_smiles(self, smiles_list: List[str]) -> BatchLikelihoodDTO:
        nlls = self.model.likelihood_smiles(smiles_list)
        return BatchLikelihoodDTO(nlls)

    def sample(self, batch_size: int = 128) -> Tuple[torch.Tensor, list, torch.Tensor]:
        seqs, smiles, nlls = self.model.sample(batch_size=batch_size)
        sampled = [SampledSequencesDTO("", smi, nll.item()) for smi, nll in zip(smiles, nlls)]
        return sampled
