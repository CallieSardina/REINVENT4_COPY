from datasets import load_dataset
from rdkit import Chem
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import DataCollatorForLanguageModeling
from transformers import TrainingArguments, Trainer
import os


# Load dataset

ds = load_dataset("jonghyunlee/ChEMBL_v33_pretraining", split="train")
print(ds)

# Validate SMILES strings
def valid_smiles(s: str) -> bool:
    mol = Chem.MolFromSmiles(s)
    return mol is not None

smiles_list = [s for s in ds["SMILES"] if valid_smiles(s)]
print(f"Kept {len(smiles_list)} valid SMILES")

#  Load GPT-OSS tokenizer & model
model_name = "openai/gpt-oss-20b"  

tokenizer = AutoTokenizer.from_pretrained(model_name)
# GPT models usually don't have pad token, need to set it
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",       # automatically place layers across GPUs
    torch_dtype="auto",      # use mixed precision if supported
)

# Tokenize dataset
def tokenize_fn(example):
    tokens = tokenizer(
        example["SMILES"],
        truncation=True,
        max_length=128,
        padding="max_length"
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

tokenized_dataset = ds.map(tokenize_fn, batched=False, remove_columns=["ID", "SMILES"])

#  Data collator
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False  # causal LM
)

# Training setup
training_args = TrainingArguments(
    output_dir="./gpt_oss_prior",
    overwrite_output_dir=True,
    num_train_epochs=1,   
    per_device_train_batch_size=1,  
    gradient_accumulation_steps=32, 
    save_steps=500,
    save_total_limit=2,
    logging_steps=50,
    fp16=True,            # enable if using NVIDIA GPUs
    bf16=False,            # enable if using A100/H100/MI300X
    prediction_loss_only=True,
    report_to="none"    
)

# Trainer
trainer = Trainer(
    model,
    training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)

# Train
trainer.train()

# Save final model + tokenizer
os.makedirs("gpt_oss_prior_chembl", exist_ok=True)
model.save_pretrained("./gpt_oss_prior_chembl")
tokenizer.save_pretrained("./gpt_oss_prior_chembl")

print("Saved pretrained GPT-OSS prior on ChEMBL!")
