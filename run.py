#!/bin/python3

import torch
import random
import numpy as np
import os
from transformers import AutoTokenizer, GPT2LMHeadModel, AutoModelForCausalLM
import pickle


from typing import List, Dict
from tqdm import tqdm
from datasets import load_dataset

from arithmetic_encoder.coder import Coder
from arithmetic_encoder.LanguageModelAE import LanguageModel

tokenizer = AutoTokenizer.from_pretrained("vojtam/dnagpt_smaller_dict")
model = AutoModelForCausalLM.from_pretrained("vojtam/dnagpt_smaller_dict")
TOKENIZER_VOCAB_SIZE = len(tokenizer.vocab.items())

# Ensure the model is on the same device
model.to('cuda')

def precompute_cdfs_batch(token_ids, vocab_size=TOKENIZER_VOCAB_SIZE, device='cuda', scale_factor=50000, batch_size=32, max_context_len=50):
    contexts = [token_ids[i - max_context_len : i] if i > max_context_len else token_ids[:i] for i in range(1, len(token_ids))]
    start_cdf = scale_cdf(np.array([[1/TOKENIZER_VOCAB_SIZE for _ in range(TOKENIZER_VOCAB_SIZE,)]]).cumsum())
    
    results = []

    for i in tqdm(range(0, len(token_ids), batch_size)):
        batch_contexts = contexts[i:i+batch_size]

        if not batch_contexts:
            continue

        # Pad sequences in the batch
        padded_contexts = [context + [tokenizer.pad_token_id] * (max_context_len - len(context)) for context in batch_contexts]
        attention_mask = [[0 if token == tokenizer.pad_token_id else 1 for token in context] for context in padded_contexts]

        batch_cdfs = next_token_cdf_batch(padded_contexts, attention_mask)
        results.append(batch_cdfs)

    stacked_cdfs = np.concatenate(results)
    scaled_cdfs = np.apply_along_axis(scale_cdf, 1, stacked_cdfs)
    stacked_cdfs = scaled_cdfs.reshape(-1, scaled_cdfs.shape[-1])
    cdfs_result = np.insert(stacked_cdfs, 0, start_cdf, axis=0)
    return cdfs_result

@torch.no_grad()
def next_token_cdf_batch(ids_batch, attention_masks=None, device='cuda'):

    batch = torch.tensor(ids_batch).to(device)
    masks = torch.tensor(attention_masks).to(device) if attention_masks is not None else None

    outputs = model(batch, attention_mask=masks)

    if masks is not None:
        last_non_pad_indices = masks.sum(dim=1) - 1
    else:
        last_non_pad_indices = torch.tensor([len(seq) - 1 for seq in ids_batch]).to(device)

    # Select logits for the last non-padded token of each sequence
    batch_size, seq_len, vocab_size = outputs.logits.shape

    logits = outputs.logits[torch.arange(batch_size), last_non_pad_indices]
    probs = torch.softmax(logits, dim=-1)
    probs_array = probs.cpu().numpy()
    cdf = probs_array.cumsum(axis=1)

    return cdf

def scale_cdf(cdf, scale_factor=50000):
    scaled = np.round(cdf * scale_factor).astype(int)
    if scaled[0] == 0:
        scaled[0] = 1
    for token, scaled_prob in enumerate(scaled):
        if token > 0 and scaled[token - 1] >= scaled_prob:
            scaled[token] = scaled[token - 1] + 1
    return scaled

def run_encoding(out_dir, input_seq_path):
    dna_seq = ""
    with open(input_seq_path, 'r') as f:
        dna_seq = f.read()
    input_ids = tokenizer.encode(dna_seq, return_tensors='pt').tolist()[0][:10000]

    cdfs = precompute_cdfs_batch(input_ids, batch_size=512)

    with open(os.path.join(out_dir, 'cdfs.pkl'), 'wb') as file:
        pickle.dump(cdfs, file)
    
    languageModel = LanguageModel(cdfs, list(range(TOKENIZER_VOCAB_SIZE)))
    coder = Coder(languageModel, state_bits = 64,  reset_model_after_finish=True)
    compressed = coder.encode(input_ids)
    
    with open(os.path.join(out_dir, 'compressed.pkl'), 'wb') as file:
        pickle.dump(compressed, file)

if __name__ == '__main__':
    run_encoding('run_chr22', 'chr22_filtered_seq.txt')