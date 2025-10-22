"""
Create a GPT-OSS prior checkpoint for REINVENT 4 using the new OSS API.
"""

import torch
from transformers import AutoTokenizer
from gpt_oss import generate  # new API

# REINVENT imports
from reinvent.models.reinvent.models.model_GPTOSS import GPTOSSModel as ReinventGPTOSS
from reinvent.models.reinvent.models import vocabulary as mv

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

MODEL_NAME = "openai/gpt-oss-20b"  # adjust if needed

# Load tokenizer
hf_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
hf_tokenizer.pad_token = hf_tokenizer.eos_token

# Load GPT-OSS pretrained model using new API
gptoss_model = generate.load_model(
    model_name=MODEL_NAME,
    device=device
)

# Optional: wrap GPT-OSS in REINVENT interface
smiles_vocab = mv.Vocabulary(hf_tokenizer.get_vocab())
smiles_tokenizer = mv.SMILESTokenizer()

meta_data = {}
reinvent_prior = ReinventGPTOSS(
    network=gptoss_model,
    vocabulary=smiles_vocab,
    tokenizer=smiles_tokenizer,
    meta_data=meta_data,
    max_sequence_length=256,
    mode="inference",
    device=device,
)

# Save prior checkpoint
prior_ckpt_path = "priors/gptoss_prior.ckpt"
torch.save(reinvent_prior.get_save_dict(), prior_ckpt_path)
print(f"Saved GPTOSS prior at {prior_ckpt_path}")
