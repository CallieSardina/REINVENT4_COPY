"""GPT-OSS based Reinvent de novo model.

Replacement for the classical RNN/LSTM model in REINVENT4,
using OpenAI’s GPT-OSS checkpoint.
"""

from __future__ import annotations
from typing import Tuple, TypeVar, Iterator, TYPE_CHECKING

import torch
import torch.nn as tnn
from transformers import AutoTokenizer, AutoModelForCausalLM

from reinvent.models.reinvent.models import vocabulary as mv
from reinvent.models.reinvent.utils import collate_fn
from reinvent.models.model_mode_enum import ModelModeEnum

if TYPE_CHECKING:
    from reinvent.models.meta_data import ModelMetaData

M = TypeVar("M", bound="GPTOSSModel")


class GPTOSSModel:
    """
    Implements a GPT-OSS model for SMILES generation in REINVENT.
    """

    _model_type = "GPTOSS"
    _version = 1

    def __init__(
        self,
        vocabulary: mv.Vocabulary,
        tokenizer: mv.SMILESTokenizer,
        meta_data: ModelMetaData,
        network_params: dict = None,
        max_sequence_length: int = 256,
        mode: str = "training",
        device=torch.device("cpu"),
        pretrained_model_name: str = "openai/gpt-oss-20b",  # or "openai/gpt-oss-120b"
    ):
        self.vocabulary = vocabulary
        self.tokenizer = tokenizer
        self.meta_data = meta_data
        self.max_sequence_length = max_sequence_length
        self.device = device

        if not isinstance(network_params, dict):
            network_params = {}

        self._model_modes = ModelModeEnum()

        # ---- GPT-OSS network ----
        self.network = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name,
            torch_dtype=torch.float16,   # or bfloat16 if supported
            device_map="auto"
        )

        # Adjust embeddings to match SMILES vocab size
        if self.network.get_input_embeddings().weight.size(0) != len(self.vocabulary):
            self.network.resize_token_embeddings(len(self.vocabulary))

        self.set_mode(mode)
        self._nll_loss = tnn.NLLLoss(reduction="none")

    # ---- Mode ----
    def set_mode(self, mode: str) -> None:
        if mode == self._model_modes.TRAINING:
            self.network.train()
        elif mode == self._model_modes.INFERENCE:
            self.network.eval()
        else:
            raise ValueError(f"Invalid model mode '{mode}'")

    # ---- Save/load ----
    @classmethod
    def create_from_dict(cls: type[M], save_dict: dict, mode: str, device: torch.device) -> M:
        model_type = save_dict.get("model_type")
        if model_type and model_type != cls._model_type:
            raise RuntimeError(f"Wrong type: {model_type} but expected {cls._model_type}")

        if isinstance(save_dict["vocabulary"], dict):
            vocabulary = mv.Vocabulary.load_from_dictionary(save_dict["vocabulary"])
        else:
            vocabulary = save_dict["vocabulary"]

        model = cls(
            vocabulary=vocabulary,
            tokenizer=save_dict.get("tokenizer", mv.SMILESTokenizer()),
            meta_data=save_dict.get("metadata"),
            network_params=save_dict.get("network_params"),
            max_sequence_length=save_dict["max_sequence_length"],
            mode=mode,
            device=device,
            pretrained_model_name=save_dict.get("pretrained_model_name", "openai/gpt-oss-20b"),
        )

        model.network.load_state_dict(save_dict["network"])
        return model

    def get_save_dict(self):
        return dict(
            model_type=self._model_type,
            version=self._version,
            metadata=self.meta_data,
            vocabulary=self.vocabulary.get_dictionary(),
            tokenizer=self.tokenizer,
            max_sequence_length=self.max_sequence_length,
            network=self.network.state_dict(),
            network_params=self.network.config.to_dict(),
            pretrained_model_name=self.network.name_or_path,
        )

    def save(self, file_path: str) -> None:
        torch.save(self.get_save_dict(), file_path)

    save_to_file = save

    # ---- Likelihood ----
    def likelihood_smiles(self, smiles: str) -> torch.Tensor:
        tokens = [self.tokenizer.tokenize(smile) for smile in smiles]
        encoded = [self.vocabulary.encode(token) for token in tokens]
        sequences = [
            torch.tensor(encode, dtype=torch.long, device=self.device) for encode in encoded
        ]
        padded_sequences = collate_fn(sequences)
        return self.likelihood(padded_sequences)

    def likelihood(self, sequences: torch.Tensor) -> torch.Tensor:
        outputs = self.network(sequences[:, :-1])
        logits = outputs.logits
        log_probs = logits.log_softmax(dim=2)
        return self._nll_loss(log_probs.transpose(1, 2), sequences[:, 1:]).sum(dim=1)

    # ---- Sampling ----
    @torch.no_grad()
    def sample(self, batch_size: int = 128) -> Tuple[torch.Tensor, list, torch.Tensor]:
        seqs, likelihoods = self._sample(batch_size=batch_size)
        smiles = [
            self.tokenizer.untokenize(self.vocabulary.decode(seq)) for seq in seqs.cpu().numpy()
        ]
        return seqs, smiles, likelihoods

    @torch.no_grad()
    def _sample(self, batch_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
        start_token = self.vocabulary[mv.START_TOKEN]
        input_ids = torch.full(
            (batch_size, 1), start_token, dtype=torch.long, device=self.device
        )

        outputs = self.network.generate(
            input_ids=input_ids,
            max_length=self.max_sequence_length,
            do_sample=True,
            top_k=50,
            pad_token_id=self.vocabulary[mv.PAD_TOKEN],
            eos_token_id=self.vocabulary[mv.END_TOKEN],
        )

        nlls = self.likelihood(outputs)
        return outputs, nlls

    # ---- Params ----
    def get_network_parameters(self) -> Iterator[tnn.Parameter]:
        return self.network.parameters()
