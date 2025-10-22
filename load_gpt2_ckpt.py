import torch
import datetime
from transformers import GPT2LMHeadModel
from reinvent.models.meta_data import ModelMetaData

# import AceGEN tokenizer + vocabulary classes
from acegen_vocabulary.tokenizers import SMILESTokenizerEnamine
from acegen_vocabulary.vocabulary import Vocabulary

# -----------------------------
# paths
# -----------------------------
acegen_model_path = "priors/gpt2_enamine_real_reinvent"  
acegen_vocab_path = "acegen_vocabulary/gpt2_enamine_real_vocab.txt"  # 63-token
output_ckpt       = "priors/gpt2_enamine_real_r4.ckpt"

# -----------------------------
# load pretrained GPT2
# -----------------------------
print("Loading ACEGEN GPT-2 checkpoint...")
acegen_model = GPT2LMHeadModel.from_pretrained(acegen_model_path)

# -----------------------------
# load tokenizer + vocab
# -----------------------------
acegen_tokenizer = SMILESTokenizerEnamine()
acegen_vocab = Vocabulary.load(
    voc_path=acegen_vocab_path,
    tokenizer=acegen_tokenizer,
    start_token="GO",
    end_token="EOS"
)

print("GPT2 model vocab size:", acegen_model.config.vocab_size)
print("AceGEN vocab size:", len(acegen_vocab))

# -----------------------------
# wrap in metadata
# -----------------------------
metadata = ModelMetaData(
    hash_id="acegen_gpt2_enamine_63",
    hash_id_format="string",
    model_id="GPT2_Acegen_Enamine",
    origina_data_source="Acegen Enamine Dataset",
    creation_date=str(datetime.datetime.now())
)

# -----------------------------
# save checkpoint (AceGEN only)
# -----------------------------
save_dict = {
    "model_type": "GPT2",
    "tokenizer": acegen_tokenizer,              # AceGEN tokenizer
    "vocabulary": acegen_vocab.state_dict(),    # full vocab state
    "metadata": metadata,
    "network_params": acegen_model.config.to_dict(),
    "max_sequence_length": acegen_model.config.n_positions,
    "network": acegen_model.state_dict(),
}

torch.save(save_dict, output_ckpt)
print(f"Saved AceGEN GPT-2 checkpoint at {output_ckpt}")
