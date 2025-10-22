"""Adapter for GPT-2 based Reinvent model"""

from __future__ import annotations

from reinvent.models.model_factory.model_adapter import (
    ModelAdapter,
    SampledSequencesDTO,
    BatchLikelihoodDTO,
)
from reinvent.models.reinvent.models.gpt2_model import GPT2Model
import torch
from typing import List, Tuple


class GPT2Adapter(ModelAdapter):
    def likelihood(self, sequences: torch.Tensor) -> torch.Tensor:
        return self.model.likelihood(sequences)

    def likelihood_smiles(self, smiles_list: List[str]) -> BatchLikelihoodDTO:
        result = self.model.likelihood_smiles(smiles_list)
        # unwrap if it's a DTO
        if hasattr(result, "nlls"):
            return result.nlls  # return the torch.Tensor
        return result

    def sample(self, batch_size: int = 128) -> Tuple[torch.Tensor, list, torch.Tensor]:
        seqs, smiles, nlls = self.model.sample(batch_size=batch_size)
        sampled = [SampledSequencesDTO("", smi, nll.item()) for smi, nll in zip(smiles, nlls)]
        return sampled
