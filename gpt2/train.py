import math
import os
import time
from pathlib import Path

import torch

from model import GPT, DataLoader, GPTConfig

# ----------------------------------------------


device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"using device: {device}")

torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)

total_batch_size = 524288  # 2**19, ~0.5M tokens
B = 64  # micro batch size | 256 fits into H100 (with 256 vocab) | 64 fits into
T = 1024  # sequence length
assert total_batch_size % (B * T) == 0, "make sure total_batch_size is divisible by B*T"
grad_accum_steps = total_batch_size // (B * T)
print(f"total desired batch size: {total_batch_size}")
print(f"=> calculated gradient accumulation steps: {grad_accum_steps}")


# -----------------------------------------------------------------------------

tokenizer_config_path = Path("./tokenizers/GRCh38.p14_tokenizer_256.json")


model_run_name = "test"

train_loader = DataLoader(B=B, T=T, split="train")

val_loader = DataLoader(B=T, T=T, split="valid")

torch.set_float32_matmul_precision("high")
model_uncompiled = GPT(GPTConfig())

model_uncompiled.to(device)
model = torch.compile(model_uncompiled)


# import code code.interact(local=locals())

optimizer = model.configure_optimizers(
    weight_decay=0.1, learning_rate=6e-4, device_type=device
)

log_dir = "log"
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, model_run_name + "_" + "log.txt")
with open(log_file, "w") as f:  # open for writing to clear the file
    pass

checkpoint_dir = Path("checkpoints")
checkpoint_dir.mkdir(parents=True, exist_ok=True)

max_lr = 6e-4
min_lr = max_lr * 0.1
warmup_steps = 300

# max_steps = 1331  # 698084604 tokens / 2**19 is one epoch
# num_epochs = 5
max_steps = 10
num_epochs = 1


def get_lr(it):
    # 1) linear warmup for warmup_steps
    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps
    # 2)
    if it > max_steps:
        return min_lr
    # 3) in between use cosine decay
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


for epoch in range(num_epochs):
    print(f"epoch: {epoch}")
    for step in range(max_steps):
        t0 = time.time()
        last_step = step == max_steps - 1
        # evaluate on validation
        if step % 100 == 0:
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
            print(f"validation loss: {val_loss_accum.item():.4f}")
            with open(log_file, "a") as f:
                f.write(f"{epoch} {step} val {val_loss_accum.item():.4f}\n")
            print(f"validation perplexity: {math.exp(val_loss_accum):.2f}")

        if step > 0 and step % 600 == 0 or last_step:
            checkpoint_path = checkpoint_dir / f"{model_run_name}_{epoch}_{step}.pt"
            # TODO: save lr scheduler and its parameters for proper resuming
            torch.save(
                {
                    "epoch": epoch,
                    "step": step,
                    "config": model.config,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss_accum.item(),
                },
                checkpoint_path,
            )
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
        lr = get_lr(step)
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
            f.write(f"{epoch}{step} train {loss_accum.item():.6f}\n")

# Training finished, save the final model
# trained_models_dir = Path("trained_models")
# model_dir_name = Path(f"{model_run_name}_{loss_accum.item():.2f}")

# model_path = trained_models_dir / model_dir_name
# model_path.mkdir(parents=True, exist_ok=True)
# torch.save(model.state_dict(), model_path / "pytorch_model_compiled.bin")
# torch.save(model_uncompiled.state_dict(), model_path / "pytorch_model.bin")


model_uncompiled.save_pretrained("my-awesome-model")


# import safetensors
# from safetensors.torch import save_file

# safetensors_path = "my-awesome-model/model.safetensors"
# tensors = dict()
# with safetensors.safe_open(safetensors_path, framework="pt") as f:
#     for key in f.keys():
#         tensors[key] = f.get_tensor(key)

# save_file(tensors, safetensors_path, metadata={"format": "pt"})

# model_uncompiled = model_uncompiled.from_pretrained("my-awesome-model")
# model_uncompiled.push_to_hub("vojtam/my-awesome-model")
