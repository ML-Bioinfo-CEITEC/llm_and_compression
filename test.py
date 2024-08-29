import os
import torch
import numpy as np
from tqdm import tqdm
from torch.nn.parallel import DataParallel

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def next_token_cdf_batch(input_ids_batch, model, device="cuda"):
    input_tensor = torch.tensor(input_ids_batch).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        logits = outputs.logits[:, -1, :]
        probs = torch.softmax(logits, dim=-1)

    probs_array = probs.cpu().numpy()
    token_cdfs = np.cumsum(probs_array, axis=1)
    return token_cdfs


def precompute_cdfs(token_ids, model, vocab_size=25000, device="cuda", batch_size=32):
    contexts = [token_ids[:i] for i in range(1, len(token_ids))]

    model = model.to(device)
    if torch.cuda.device_count() > 1:
        model = DataParallel(model)

    token_cdfs = []
    for i in tqdm(range(0, len(contexts), batch_size)):
        batch = contexts[i : i + batch_size]
        max_len = max(len(seq) for seq in batch)
        padded_batch = [seq + [0] * (max_len - len(seq)) for seq in batch]
        batch_cdfs = next_token_cdf_batch(padded_batch, model, device)
        token_cdfs.extend(batch_cdfs)

    start_cdf = np.array([1 / vocab_size for _ in range(vocab_size)]).cumsum()
    cdfs_result = np.vstack([start_cdf, np.array(token_cdfs)])

    assert len(token_ids) == len(cdfs_result)
    return cdfs_result


def main():
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained("dnagpt/human_gpt2-v1")
    model = AutoModelForCausalLM.from_pretrained("dnagpt/human_gpt2-v1")

    dna = "AACGTAGCATCGGATCTATCTATCGACACTTGGTTATCGATCTACGAGCATCTCGTTAGC"
    input_ids = tokenizer.encode(dna, return_tensors="pt").tolist()[0]

    cdfs_result = precompute_cdfs(input_ids, model)
    print(cdfs_result.shape)
    print(cdfs_result[0])


if __name__ == "__main__":
    main()
