"""GPT-2 based Reinvent de novo model with AceGEN vocabulary + tokenizer."""

from __future__ import annotations
from typing import Tuple, TypeVar, Iterator, TYPE_CHECKING

import torch
import torch.nn as tnn
from transformers import GPT2Config, GPT2LMHeadModel

# Use AceGEN’s tokenizer + vocab
from acegen_vocabulary.vocabulary import Vocabulary
from acegen_vocabulary.tokenizers import SMILESTokenizerEnamine

from reinvent.models.reinvent.utils import collate_fn
from reinvent.models.model_mode_enum import ModelModeEnum

if TYPE_CHECKING:
    from reinvent.models.meta_data import ModelMetaData

M = TypeVar("M", bound="GPT2Model")


class GPT2Model:
    """
    Implements a GPT-2 model for SMILES generation with AceGEN vocabulary.
    """

    _model_type = "GPT2"
    _version = 1

    def __init__(
        self,
        vocabulary: Vocabulary,
        tokenizer: SMILESTokenizerEnamine | None,
        meta_data: ModelMetaData,
        network_params: dict = None,
        max_sequence_length: int = 256,
        mode: str = "training",
        device=torch.device("cpu"),
    ):
        self.vocabulary = vocabulary
        self.tokenizer = tokenizer or SMILESTokenizerEnamine()  # fallback
        self.meta_data = meta_data
        self.max_sequence_length = max_sequence_length
        self.device = device

        if not isinstance(network_params, dict):
            network_params = {}

        self._model_modes = ModelModeEnum()

        # ---- GPT-2 network ----
        print("GPT2CONFIG VOCAB SIZE: ", len(self.vocabulary))
        config = GPT2Config(
            vocab_size=network_params.get("vocab_size", len(self.vocabulary)),
            n_layer=network_params.get("n_layer", 6),
            n_head=network_params.get("n_head", 8),
            n_embd=network_params.get("n_embd", 512),
            n_positions=network_params.get("n_positions", 2048),  # <-- match checkpoint!
            bos_token_id=self.vocabulary[self.vocabulary.start_token],
            eos_token_id=self.vocabulary[self.vocabulary.end_token]
        )
        # config = GPT2Config(
        #     vocab_size=len(self.vocabulary),
        #     n_layer=network_params.get("n_layer", 6),
        #     n_head=network_params.get("n_head", 8),
        #     n_embd=network_params.get("n_embd", 512),
        #     bos_token_id=self.vocabulary["GO"],
        #     eos_token_id=self.vocabulary["EOS"],
        #     pad_token_id=self.vocabulary["<pad>"],
        # )
        self.network = GPT2LMHeadModel(config).to(self.device)
        #self.network.resize_token_embeddings(len(self.vocabulary))

        self.set_mode(mode)
        self._nll_loss = tnn.NLLLoss(reduction="none")

        print(">>> USING ACEGEN GPT2 MODEL <<<")
        print("Vocab size in this build:", len(vocabulary))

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
        # model_type = save_dict.get("model_type")
        # if model_type and model_type != cls._model_type:
        #     raise RuntimeError(f"Wrong type: {model_type} but expected {cls._model_type}")

        # # Load AceGEN vocab + tokenizer
        # if isinstance(save_dict["vocabulary"], dict):
        #     vocabulary = Vocabulary.create_from_dict(save_dict["vocabulary"])
        # else:
        #     vocabulary = save_dict["vocabulary"]

        # print("IN CREATE_FROM_DICT: ",vocabulary)

        # tokenizer = save_dict.get("tokenizer", SMILESTokenizerEnamine())
        # # tokenizer = save_dict.get("tokenizer")
        # if tokenizer is None:

        tokenizer = SMILESTokenizerEnamine()

        
        # if isinstance(save_dict["vocabulary"], dict):
        #     vocabulary = Vocabulary.create_from_dict(save_dict["vocabulary"])
        # else:
        #     vocabulary = save_dict["vocabulary"]        

        vocabulary = Vocabulary.load("acegen_vocabulary/gpt2_enamine_real_vocab.txt")
        
        # vocabulary = prune_vocabulary(vocabulary, vocab_txt)

        # Set the tokenizer inside the vocabulary
        vocabulary.tokenizer = tokenizer

        model = cls(
            vocabulary=vocabulary,
            tokenizer=tokenizer,
            meta_data=save_dict.get("metadata"),
            network_params=save_dict.get("network_params"),
            max_sequence_length=save_dict["max_sequence_length"],
            mode=mode,
            device=device,
        )

        model.network.load_state_dict(save_dict["network"])
        return model

    def get_save_dict(self):
        return dict(
            model_type=self._model_type,
            version=self._version,
            metadata=self.meta_data,
            vocabulary=self.vocabulary.state_dict(),   # AceGEN vocab state
            tokenizer=self.tokenizer,
            max_sequence_length=self.max_sequence_length,
            network=self.network.state_dict(),
            network_params=self.network.config.to_dict(),
        )

    def save(self, file_path: str) -> None:
        torch.save(self.get_save_dict(), file_path)

    save_to_file = save

    # ---- Likelihood ----
    def likelihood_smiles(self, smiles: list[str]) -> torch.Tensor:
        # Ensure smiles_list is a list of strings
        smiles_list = [str(s) for s in smiles]

        # Encode directly; let Vocabulary handle tokenization
        encoded = [self.vocabulary.encode(s) for s in smiles_list]

        # Convert to torch tensors
        sequences = [
            torch.tensor(enc, dtype=torch.long, device=self.device) for enc in encoded
        ]

        # Replace any empty tensors with [EOS] token
        sequences = [
            seq if len(seq) > 0 else torch.tensor([self.vocabulary.end_token_index], device=self.device)
            for seq in sequences
        ]

        # Pad sequences
        padded_sequences = collate_fn(sequences)

        return self.likelihood(padded_sequences)
    # def likelihood_smiles(self, smiles: list[str]) -> torch.Tensor:
    #     # Ensure smiles_list is a list of strings
    #     smiles_list = [str(s) for s in smiles]
    #     # encoded = [self.vocabulary.encode(s) for s in smiles_list]
    #     tokens = [self.tokenizer.tokenize(s) for s in smiles_list]
    #     tokens = [t for t in tokens if t]  # remove empty lists
    #     encoded = [self.vocabulary.encode(toks) for toks in tokens]
    #     # tokens = [self.vocabulary.tokenizer.tokenize(s) for s in smiles_list]
    #     # encoded = [self.vocabulary.encode(toks) for toks in tokens]
    #     # tokens = [self.tokenizer.tokenize(s) for s in smiles]
    #     # encoded = [self.vocabulary.encode(toks) for toks in tokens]
    #     sequences = [
    #         torch.tensor(enc, dtype=torch.long, device=self.device) for enc in encoded
    #     ]
    #     encoded_seqs = [
    #         seq if len(seq) > 0 else torch.tensor([self.vocabulary[self.vocabulary.end_token]])
    #         for seq in sequences
    #     ]
    #     if not encoded_seqs:
    #         # No sequences to process; return empty tensor or some default
    #         return torch.empty(0, dtype=torch.long)
    #     padded_sequences = collate_fn(encoded_seqs)
    #     # padded_sequences = collate_fn(sequences)
    #     return self.likelihood(padded_sequences)

    def likelihood(self, sequences: torch.Tensor) -> torch.Tensor:
        outputs = self.network(sequences[:, :-1])
        logits = outputs.logits
        log_probs = logits.log_softmax(dim=2)
        return self._nll_loss(log_probs.transpose(1, 2), sequences[:, 1:]).sum(dim=1)

    # ---- Sampling ----
    @torch.no_grad()
    def sample(self, batch_size: int = 128) -> Tuple[torch.Tensor, list, torch.Tensor]:
        print("DEBUG: GPT2Model.sample() called")
        seqs, likelihoods = self._sample(batch_size=batch_size)
        smiles = [
            self.tokenizer.untokenize(self.vocabulary.decode(seq)) for seq in seqs.cpu().numpy()
        ]
        smiles = []
        for seq in seqs.cpu().numpy():
            decoded = self.vocabulary.decode(seq)
            if isinstance(decoded, str):
                smiles.append(decoded)
            else:
                smiles.append(self.tokenizer.untokenize(decoded))
        return seqs, smiles, likelihoods

    @torch.no_grad()
    def _sample(self, batch_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
        start_token = self.vocabulary["GO"]
        input_ids = torch.full(
            (batch_size, 1), start_token, dtype=torch.long, device=self.device
        )

        # ---- Generate sequences ----
        outputs = self.network.generate(
            input_ids=input_ids,
            max_length=self.max_sequence_length,
            do_sample=True,
            top_k=50,
            pad_token_id=self.vocabulary["<pad>"],
            eos_token_id=self.vocabulary["EOS"],
            return_dict_in_generate=False,  # ensure tensor output
        )

        # ---- Compute likelihoods ----
        nlls = self.likelihood(outputs)

        return outputs, nlls

    # ---- Params ----
    def get_network_parameters(self) -> Iterator[tnn.Parameter]:
        return self.network.parameters()


# """GPT-2 based Reinvent de novo model.

# Replacement for the classical RNN/LSTM model in REINVENT4.
# """

# from __future__ import annotations
# from typing import Tuple, TypeVar, Iterator, TYPE_CHECKING

# import torch
# import torch.nn as tnn
# from transformers import GPT2Config, GPT2LMHeadModel

# from reinvent.models.reinvent.models import vocabulary as mv
# from reinvent.models.reinvent.utils import collate_fn
# from reinvent.models.model_mode_enum import ModelModeEnum

# if TYPE_CHECKING:
#     from reinvent.models.meta_data import ModelMetaData

# M = TypeVar("M", bound="GPT2Model")


# class GPT2Model:
#     """
#     Implements a GPT-2 model for SMILES generation.
#     """

#     _model_type = "GPT2"
#     _version = 1

#     def __init__(
#         self,
#         vocabulary: mv.Vocabulary,
#         tokenizer: mv.SMILESTokenizer,
#         meta_data: ModelMetaData,
#         network_params: dict = None,
#         max_sequence_length: int = 256,
#         mode: str = "training",
#         device=torch.device("cpu"),
#     ):
#         self.vocabulary = vocabulary
#         self.tokenizer = tokenizer
#         self.meta_data = meta_data
#         self.max_sequence_length = max_sequence_length
#         self.device = device

#         if not isinstance(network_params, dict):
#             network_params = {}

#         self._model_modes = ModelModeEnum()

#         # ---- GPT-2 network ----
#         config = GPT2Config(
#             vocab_size=len(self.vocabulary),
#             n_layer=network_params.get("n_layer", 6),
#             n_head=network_params.get("n_head", 8),
#             n_embd=network_params.get("n_embd", 512),
#             bos_token_id=self.vocabulary[mv.START_TOKEN],
#             eos_token_id=self.vocabulary[mv.STOP_TOKEN]
#         )
#         self.network = GPT2LMHeadModel(config).to(self.device)

#         self.set_mode(mode)
#         self._nll_loss = tnn.NLLLoss(reduction="none")

#     # ---- Mode ----
#     def set_mode(self, mode: str) -> None:
#         if mode == self._model_modes.TRAINING:
#             self.network.train()
#         elif mode == self._model_modes.INFERENCE:
#             self.network.eval()
#         else:
#             raise ValueError(f"Invalid model mode '{mode}'")

#     # ---- Save/load ----
#     @classmethod
#     def create_from_dict(cls: type[M], save_dict: dict, mode: str, device: torch.device) -> M:
#         model_type = save_dict.get("model_type")
#         if model_type and model_type != cls._model_type:
#             raise RuntimeError(f"Wrong type: {model_type} but expected {cls._model_type}")

#         if isinstance(save_dict["vocabulary"], dict):
#             vocabulary = mv.Vocabulary.load_from_dictionary(save_dict["vocabulary"])
#         else:
#             vocabulary = save_dict["vocabulary"]

#         model = cls(
#             vocabulary=vocabulary,
#             tokenizer=save_dict.get("tokenizer", mv.SMILESTokenizer()),
#             meta_data=save_dict.get("metadata"),
#             network_params=save_dict.get("network_params"),
#             max_sequence_length=save_dict["max_sequence_length"],
#             mode=mode,
#             device=device,
#         )

#         model.network.load_state_dict(save_dict["network"])
#         return model

#     def get_save_dict(self):
#         return dict(
#             model_type=self._model_type,
#             version=self._version,
#             metadata=self.meta_data,
#             vocabulary=self.vocabulary.get_dictionary(),
#             tokenizer=self.tokenizer,
#             max_sequence_length=self.max_sequence_length,
#             network=self.network.state_dict(),
#             network_params=self.network.config.to_dict(),
#         )

#     def save(self, file_path: str) -> None:
#         torch.save(self.get_save_dict(), file_path)

#     save_to_file = save

#     # ---- Likelihood ----
#     def likelihood_smiles(self, smiles: str) -> torch.Tensor:
#         tokens = [self.tokenizer.tokenize(smile) for smile in smiles]
#         encoded = [self.vocabulary.encode(token) for token in tokens]
#         sequences = [
#             torch.tensor(encode, dtype=torch.long, device=self.device) for encode in encoded
#         ]
#         padded_sequences = collate_fn(sequences)
#         return self.likelihood(padded_sequences)

#     def likelihood(self, sequences: torch.Tensor) -> torch.Tensor:
#         outputs = self.network(sequences[:, :-1])
#         logits = outputs.logits
#         log_probs = logits.log_softmax(dim=2)
#         return self._nll_loss(log_probs.transpose(1, 2), sequences[:, 1:]).sum(dim=1)

#     # ---- Sampling ----
#     @torch.no_grad()
#     def sample(self, batch_size: int = 128) -> Tuple[torch.Tensor, list, torch.Tensor]:
#         seqs, likelihoods = self._sample(batch_size=batch_size)
#         smiles = [
#             self.tokenizer.untokenize(self.vocabulary.decode(seq)) for seq in seqs.cpu().numpy()
#         ]
#         return seqs, smiles, likelihoods

#     @torch.no_grad()
#     def _sample(self, batch_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
#         start_token = self.vocabulary[mv.START_TOKEN]
#         input_ids = torch.full(
#             (batch_size, 1), start_token, dtype=torch.long, device=self.device
#         )

#         outputs = self.network.generate(
#             input_ids=input_ids,
#             max_length=self.max_sequence_length,
#             do_sample=True,
#             top_k=50,
#             pad_token_id=self.vocabulary[mv.PAD_TOKEN],
#             eos_token_id=self.vocabulary[mv.END_TOKEN],
#         )

#         nlls = self.likelihood(outputs)
#         return outputs, nlls

#     # ---- Params ----
#     def get_network_parameters(self) -> Iterator[tnn.Parameter]:
#         return self.network.parameters()
