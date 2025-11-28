import inspect
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin
from torch.nn import functional as F

VOCAB_SIZE = 32


# Attribution: adapted from https://github.com/karpathy/build-nanogpt


class CausalSelfAttention(nn.Module):
    # causal == masked future tokens

    def __init__(self, config):
        super().__init__()

        assert (
            config.n_embd % config.n_head == 0
        )  # embedding dimension must be divisible by number of attn heads

        # key, query, value linear projections for all heads, concatenated
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)

        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

        self.n_head = config.n_head
        self.n_embd = config.n_embd

        # triangular mask so that we don't attend to future tokens
        # the name 'bias' is confusing but this is how they call it in HF

        # register_buffer is a way to save something as a state of the model
        # but it is not parameter of the model, just some helper variable

        # [
        #   [
        #     [[1, 0, 0, 0],
        #      [1, 1, 0, 0],
        #      [1, 1, 1, 0],
        #      [1, 1, 1, 1]]
        #   ]
        # ]
        # if block_size = 4
        # self.register_buffer(
        #     name="bias",
        #     tensor=torch.tril(torch.ones(config.block_size)).view(
        #         1, 1, config.block_size, config.block_size
        #     ),
        # )

    def forward(self, x):
        B, T, C = (
            x.size()
        )  # batch size, sequence length, embedding dimensionality == n_embd

        # calculate query, key, values for all heads in batch
        # and move batch forward to be the batch dim
        # C (number of channels) = num_heads * head_size
        # in GPT-2 (124M), num_heads=12, head_size=64, so C = 12 * 64 = 768 channels

        # get the concat. projection for query, key, value
        qkv = self.c_attn(x)
        # split the concatenated projection q, k, v
        q, k, v = qkv.split(self.n_embd, dim=2)

        k = k.view(B, T, self.n_head, C // self.n_head).transpose(
            1, 2
        )  # (B, num_heads, T, head_size)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(
            1, 2
        )  # (B, num_heads, T, head_size)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(
            1, 2
        )  # (B, num_heads, T, head_size)

        # compute attention
        # q == (B,num_heads,T,head_size)
        # k = (B,num_heads,T,head_size)
        # for q @ k we need the last dimension of q to equal the second to last dimension of k
        # so we transpose the k by setting exchanging T with head_size. B, num_heads are batch dimensions
        # so now k = (B, num_heads, head_size, T)
        # result is: q @ k = (B, num_heads, T, T)
        # att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        # att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        # att = F.softmax(att, dim=-1)

        # y = (
        #     att @ v
        # )  # (B, num_heads, T, T) x (B, num_heads, T, head_size) -> (B, num_heads, T, head_size)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # flash attention
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = VOCAB_SIZE
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    model_type: str = "gpt2"


class GPT(nn.Module, PyTorchModelHubMixin):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),  # token embeddings
                wpe=nn.Embedding(
                    config.block_size, config.n_embd
                ),  # positional embeddings
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd),
            )
        )

        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # weight sharing scheme between the input embedding layer and the output
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, "NANOGPT_SCALE_INIT"):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        # shape of the input token indices
        B, T = idx.size()

        assert T <= self.config.block_size, (
            f"cannot forward sequence of length {T}, block size is only {self.config.block_size}"
        )

        pos = torch.arange(
            0, T, dtype=torch.long, device=idx.device
        )  # shape (T) tensor([0, 1, ..., T])
        tok_emb = self.transformer.wte(idx)  # token embeddings of shape (B, T, n_embd)
        pos_emb = self.transformer.wpe(pos)  # position embeddings of shape (T, n_embd)
        x = tok_emb + pos_emb  # position-aware token embeddings (B, T, n_embd)

        # forward through the blocks of the transformer
        for block in self.transformer.h:
            x = block(x)

        # forward through the final layernorm
        x = self.transformer.ln_f(x)

        # forward through the classifier head obtaining logits
        logits = self.lm_head(x)  # (B, T, vocab_size)
        loss = None
        if targets is not None:
            # cross_entropy does not like 3D and more inputs and therefore we need to flatten the logits to 2D
            # the first argument of -1 in view tells it to guess which dimensions to collapes (B and T) and logits.size(-1) tells it to get us vocab_size elements

            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def configure_optimizers(self, weight_decay, learning_rate, device_type):
        # start with all of the candidate parameters (that require grad)
        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(
            f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters"
        )
        print(
            f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters"
        )
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        print(f"using fused AdamW: {use_fused}")
        optimizer = torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8, fused=use_fused
        )
        return optimizer


def load_tokens(filename):
    npt = np.load(filename)
    npt = npt.astype(np.int32)
    ptt = torch.tensor(npt, dtype=torch.long)
    return ptt


class DataLoader:
    def __init__(self, B: int, T: int, split: str):
        self.B = B
        self.T = T

        assert split in {"train", "val"}

        data_root = Path("token_shards") / "dnabert_data_shards" / f"{VOCAB_SIZE}"
        shards = os.listdir(data_root)
        shards = [s for s in shards if split in s]
        shards = sorted(shards)
        shards = [os.path.join(data_root, s) for s in shards]
        self.shards = shards

        assert len(shards) > 0, f"no shards found for split {split}"

        print(f"found {len(shards)} shards for split {split}")
        self.reset()

    def reset(self):
        self.current_shard = 0
        self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_pos = 0

    def next_batch(self):
        buf = self.tokens[self.current_pos : self.current_pos + self.B * self.T + 1]
        x = (buf[:-1]).view(self.B, self.T)
        y = (buf[1:]).view(self.B, self.T)

        self.current_pos += self.B * self.T

        if self.current_pos + (self.B * self.T + 1) > len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.shards)
            self.tokens = load_tokens(self.shards[self.current_shard])
            self.current_pos = 0
        return x, y
