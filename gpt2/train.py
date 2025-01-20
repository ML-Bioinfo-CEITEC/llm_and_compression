from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from tokenizers import Tokenizer
from torch.nn import functional as F
from transformers import GPT2TokenizerFast

# ----------------------------------------------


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
    block_size: int = 256
    vocab_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 768


class GPT(nn.Module):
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


device = "cuda" if torch.cuda.is_available() else "cpu"


# -----------------------------------------------------------------------------

with open(Path("DNA_data/GRCh38.p14.fna.line.valid"), "r") as f:
    seq_text = f.read()

sample_seq = seq_text[:1000]

# Tokenize

tokenizer_path = Path("./tokenizers/GRCh38.p14_tokenizer_256.json")

new_tokenizer = Tokenizer.from_file(str(tokenizer_path))
tokenizer = GPT2TokenizerFast(tokenizer_object=new_tokenizer)

tokens = tokenizer.encode(sample_seq)

B, T = 4, 32

buf = torch.tensor(
    tokens[: B * T + 1]
)  # for B, T = 4, 32 we get a buffer of 129 tokens
x = buf[:-1].view(B, T)  # get everything up to last token and arrange in B by T matrix
y = buf[1:].view(
    B, T
)  # get everything but the first token and arrange in B by T matrix

model = GPT(GPTConfig())
model.to(device)
logits, loss = model(x, y)
print(loss)
