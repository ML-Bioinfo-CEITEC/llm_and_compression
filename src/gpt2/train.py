import math
import os
import time
from pathlib import Path

import torch
import wandb

from gpt2.model import GPT, DataLoader, GPTConfig

# ----------------------------------------------


# ----------------------------------------------

VOCAB_SIZE = 1024

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"using device: {device}")

torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)

total_batch_size = 524288  # 2**19, ~0.5M tokens
B = 128  # micro batch size | 256 fits into H100 (with 256 vocab) | 64 fits into
T = 1024  # sequence length
assert total_batch_size % (B * T) == 0, "make sure total_batch_size is divisible by B*T"
grad_accum_steps = total_batch_size // (B * T)
print(f"total desired batch size: {total_batch_size}")
print(f"=> calculated gradient accumulation steps: {grad_accum_steps}")


# -----------------------------------------------------------------------------

tokenizer_config_path = Path(
    f"./tokenizers/sentencepiece/dna_sp_tokenizer_{VOCAB_SIZE}.json"
)


model_run_name = f"DNAGPT2_{VOCAB_SIZE}_small"

train_loader = DataLoader(B=B, T=T, split="train")

val_loader = DataLoader(B=T, T=T, split="val")

torch.set_float32_matmul_precision("high")
config = GPTConfig()
model_uncompiled = GPT(config)

model_uncompiled.to(device)
model = torch.compile(model_uncompiled)


optimizer = model.configure_optimizers(
    weight_decay=0.1, learning_rate=8e-4, device_type=device
)

log_dir = "log"
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, model_run_name + "_" + "log.txt")
with open(log_file, "w") as f:  # open for writing to clear the file
    pass

checkpoint_dir = Path("checkpoints")
checkpoint_dir.mkdir(parents=True, exist_ok=True)

max_lr = 8e-4
min_lr = max_lr * 0.1
warmup_steps = 1000

max_steps = 14344  # 7520674116 tokens / 2**19 is one epoch
num_epochs = 1
best_val_loss = 1e9

wandb.init(project="DNAGPT2", name=model_run_name, config=config)


def get_lr(it):
    max_steps_overall = max_steps * num_epochs
    # 1) linear warmup for warmup_steps
    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps
    # 2)
    if it > max_steps_overall:
        return min_lr
    # 3) in between use cosine decay
    decay_ratio = (it - warmup_steps) / (max_steps_overall - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


for epoch in range(num_epochs):
    print(f"epoch: {epoch}")
    for step in range(max_steps):
        t0 = time.time()
        global_step = step + epoch * max_steps
        last_step = step == max_steps - 1
        # evaluate on validation
        if step > 0 and step % 100 == 0:
            model.eval()
            val_loader.reset()
            with torch.no_grad():
                val_loss_accum = 0.0
                val_loss_steps = 20
                for _ in range(val_loss_steps):
                    x, y = val_loader.next_batch()
                    x, y = x.to(device), y.to(device)
                    with torch.autocast(device_type=device, dtype=torch.bfloat16):
                        logits, loss = model(x, y)
                    loss = loss / val_loss_steps
                    val_loss_accum += loss.detach()
            val_loss = val_loss_accum.item()
            if val_loss < best_val_loss:
                best_val_loss = val_loss
            print(f"validation loss: {val_loss:.4f}")
            with open(log_file, "a") as f:
                f.write(f"{epoch} {step} val {val_loss:.4f}\n")

            perplexity = math.exp(val_loss)
            print(f"validation perplexity: {perplexity:.2f}")
            wandb.log(
                {
                    "epoch": epoch,
                    "step": step,
                    "val/loss": val_loss,
                    "val/perplexity": perplexity,
                }
            )

        if step > 0 and step % 600 == 0 or last_step:
            checkpoint_path = (
                checkpoint_dir / model_run_name / f"{model_run_name}_{epoch}_{step}.pt"
            )
            (checkpoint_dir / model_run_name).mkdir(exist_ok=True)
            # TODO: save lr scheduler and its parameters for proper resuming
            torch.save(
                {
                    "epoch": epoch,
                    "step": step,
                    "config": model_uncompiled.config,
                    "model": model_uncompiled.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                },
                checkpoint_path,
            )
            print(f"checkpoint saved to {checkpoint_path}")
        model.train()
        optimizer.zero_grad()

        loss_accum = 0.0
        for micro_step in range(grad_accum_steps):
            # fetch batch
            x, y = train_loader.next_batch()
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                logits, loss = model(x, y)
            loss = loss / grad_accum_steps
            loss_accum += loss.detach()
            loss.backward()
        norm = torch.nn.utils.clip_grad_norm(model.parameters(), 1.0)
        lr = get_lr(global_step)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        optimizer.step()

        torch.cuda.synchronize()  # sync the gpu to correctly measure elapsed time

        t1 = time.time()
        dt = t1 - t0  # time difference in seconds
        tokens_processed = train_loader.B * train_loader.T * grad_accum_steps
        tokens_per_sec = tokens_processed / dt
        print(
            f"step {step:5d} | loss: {loss_accum.item():.6f} | lr {lr:.4e} | norm: {norm:.4f} | dt: {dt * 1000:.2f}ms | tok/sec: {tokens_per_sec:.2f}"
        )
        with open(log_file, "a") as f:
            f.write(f"{epoch} {step} train {loss_accum.item():.6f}\n")
        wandb.log(
            {
                "epoch": epoch,
                "step": global_step,
                "train/loss": loss_accum.item(),
                "train/lr": lr,
                "grad_norm": norm,
                "train/tokens_per_sec": tokens_per_sec,
            }
        )
