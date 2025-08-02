from pathlib import Path

import torch
from datasets import Dataset, DatasetDict
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from llm_and_compression.utils.io import read_fasta
from llm_and_compression.utils.seed import set_global_random_seed

VOCAB_SIZE = 128
MODEL_NAME = f"vojtam/DNAGPT2_{VOCAB_SIZE}"

NEW_MODEL_NAME = f"DNAGPT2_{VOCAB_SIZE}_finetuned_arabidopsis"
OUTPUT_DIR = Path(f"./models/{NEW_MODEL_NAME}")


device = "cuda" if torch.cuda.is_available() else "cpu"
set_global_random_seed(42)

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


tokenizer.pad_token = "[PAD]"
tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids("[PAD]")

train_seqs = [
    read_fasta(
        f"../../data/TAIR/raw/Arabidopsis_thaliana.TAIR10.dna.chromosome.{chrom}.fa"
    )
    for chrom in range(2, 5)
]
val_seqs = [
    read_fasta("../../data/TAIR/raw/Arabidopsis_thaliana.TAIR10.dna.chromosome.5.fa")
]

train_dataset = Dataset.from_dict({"text": train_seqs})
val_dataset = Dataset.from_dict({"text": val_seqs})

raw_datasets = DatasetDict({"train": train_dataset, "validation": val_dataset})


context_length = model.config.n_positions
print(f"Context length: {context_length}")


def tokenize_function(examples):
    return tokenizer(examples["text"], return_special_tokens_mask=False)


tokenized_datasets = raw_datasets.map(
    tokenize_function, batched=True, remove_columns=raw_datasets["train"].column_names
)


def group_texts(examples):
    concatenated_examples = {k: sum(examples[k], []) for k in examples.keys()}
    total_length = len(concatenated_examples[list(examples.keys())[0]])
    total_length = (total_length // context_length) * context_length
    result = {
        k: [t[i : i + context_length] for i in range(0, total_length, context_length)]
        for k, t in concatenated_examples.items()
    }
    result["labels"] = result["input_ids"].copy()
    return result


lm_datasets = tokenized_datasets.map(group_texts, batched=True)


print(f"Number of training examples: {len(lm_datasets['train'])}")
print(f"Number of validation examples: {len(lm_datasets['validation'])}")

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR),
    overwrite_output_dir=True,
    num_train_epochs=5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=4,  # Effective batch size = 8 * 4 = 32
    eval_strategy="steps",
    eval_steps=500,
    save_strategy="steps",
    save_steps=500,
    learning_rate=5e-5,
    weight_decay=0.01,
    logging_steps=100,
    load_best_model_at_end=True,  #
    metric_for_best_model="loss",
    greater_is_better=False,
    bf16=True
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    else False,
    report_to="wandb",
    run_name=NEW_MODEL_NAME,
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=lm_datasets["train"],
    eval_dataset=lm_datasets["validation"],
    data_collator=data_collator,
    tokenizer=tokenizer,
)

trainer.train()

final_model_path = f"./{NEW_MODEL_NAME}_final"
trainer.save_model(final_model_path)
print(f"Fine-tuned model saved to {final_model_path}")


# from huggingface_hub import notebook_login
# notebook_login()
# trainer.push_to_hub()


LOCAL_MODEL_DIR = "./DNAGPT2_128_finetuned_arabidopsis_final"

HUB_REPO_ID = "vojtam/DNAGPT2_128_finetuned_arabidopsis"

print(f"Loading model and tokenizer from {LOCAL_MODEL_DIR}...")
model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL_DIR)
tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_DIR)

model.push_to_hub(
    repo_id=HUB_REPO_ID,
    commit_message="finetune 5 epochs",
)

tokenizer.push_to_hub(
    repo_id=HUB_REPO_ID,
    commit_message="Adding tokenizer",
)
