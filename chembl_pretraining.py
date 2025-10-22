from datasets import load_dataset
from rdkit import Chem
from reinvent.models.reinvent.models import rnn, vocabulary as mv
from tokenizers import ByteLevelBPETokenizer
from transformers import GPT2TokenizerFast

#from hf
from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer
from transformers import DataCollatorForLanguageModeling
from transformers import GPT2Config, GPT2LMHeadModel
from transformers import TrainingArguments, Trainer

import os
from transformers import DataCollatorForLanguageModeling

ds = load_dataset("jonghyunlee/ChEMBL_v33_pretraining", split="train")
print(ds) 

smiles_list = ds["SMILES"]

def valid_smiles(s: str) -> bool:
    mol = Chem.MolFromSmiles(s)
    return mol is not None

smiles_list = [s for s in smiles_list if valid_smiles(s)]



# # To use REINVENT's tokeneizer: 
# tokenizer = mv.SMILESTokenizer
# tokenized = [ vocabulary.encode(tokenizer.tokenize(s)) for s in smiles_list ]

# # To use GPT-2's pretrained tokenizer:
# # load the gpt-2 tokenizer
# tokenizer = AutoTokenizer.from_pretrained("gpt2")
# tokenizer.pad_token=tokenizer.eos_token


# To train a BPE tokenizer on this SMILES list
tokenizer = ByteLevelBPETokenizer()
tokenizer.train_from_iterator(smiles_list, vocab_size=2000, min_frequency=2)
os.makedirs("smiles_bpe", exist_ok=True)
tokenizer.save_model("smiles_bpe")

# Then wrap as HF tokenizer
hf_tokenizer = GPT2TokenizerFast.from_pretrained("smiles_bpe")
hf_tokenizer.pad_token = hf_tokenizer.eos_token


# ##############################
# GPT-2 PRETRAINING
# ##############################

from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments

# config = GPT2Config(
#     vocab_size=len(hf_tokenizer),
#     n_layer=8,
#     n_head=8,
#     n_embd=512,
#     bos_token_id=hf_tokenizer.bos_token_id,
#     eos_token_id=hf_tokenizer.eos_token_id,
#     pad_token_id=hf_tokenizer.pad_token_id,
# )

# load the model
config = GPT2Config()
model = GPT2LMHeadModel(config)

# Create Hugging Face dataset with tokenized input
def tokenize_fn(example):
    return hf_tokenizer(example["SMILES"], truncation=True, max_length=128, padding="max_length")

tokenized_dataset = ds.map(tokenize_fn, batched=False, remove_columns=["ID", "SMILES"])

training_args = TrainingArguments(
    output_dir="./gpt2_prior",
    overwrite_output_dir=True,
    num_train_epochs=5,
    per_device_train_batch_size=32,
    save_steps=10000,
    save_total_limit=3,
    prediction_loss_only=True,
    logging_steps=100,
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=hf_tokenizer,
    mlm=False  # GPT-2 is causal LM, not masked LM
)

trainer = Trainer(
    model,
    training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator
)

trainer.train()
model.save_pretrained("./gpt2_prior")
hf_tokenizer.save_pretrained("./gpt2_prior")

print("Saved pretrained GPT2 prior!")
