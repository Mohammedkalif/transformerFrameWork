import os
import math
import urllib.request
from contextlib import nullcontext
import torch
from transformerBuilder import kalif

# -----------------------------------------------------------------------------
# 1. Hyperparameters & Device Setup
# -----------------------------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Mixed precision setup for 4GB VRAM efficiency & speed
use_amp = (device == "cuda")
ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if use_amp else nullcontext()
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

batch_size = 16       # Reduced from 64 to fit comfortably in 3.70 GiB VRAM
max_len = 256         # Context window length
d_model = 384
n_head = 6
n_layer = 6
dropout = 0.2

max_iters = 3000      # Total training steps
eval_interval = 250   # Evaluate validation loss every N steps
eval_iters = 50
learning_rate = 3e-4  # Peak learning rate
min_lr = 3e-5         # Minimum learning rate after cosine decay
warmup_iters = 200    # Linear warmup steps
weight_decay = 0.1
grad_clip = 1.0

torch.manual_seed(1337)

# -----------------------------------------------------------------------------
# 2. Download TinyShakespeare & Build Character Tokenizer
# -----------------------------------------------------------------------------
data_path = "input.txt"
if not os.path.exists(data_path):
    print("Downloading TinyShakespeare dataset...")
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    urllib.request.urlretrieve(url, data_path)

with open(data_path, "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
print(f"Dataset length: {len(text):,} characters | Vocab size: {vocab_size}")

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    src = train_data if split == "train" else val_data
    ix = torch.randint(len(src) - max_len, (batch_size,))
    x = torch.stack([src[i : i + max_len] for i in ix])
    y = torch.stack([src[i + 1 : i + max_len + 1] for i in ix])
    return x.to(device), y.to(device)

# -----------------------------------------------------------------------------
# 3. Initialize Your `kalif` nanoGPT Model
# -----------------------------------------------------------------------------
model = kalif(
    encoder=False,
    decoder=True,
    vocab_size=vocab_size,
    d_model=d_model,
    n_head=n_head,
    n_layer=n_layer,
    max_len=max_len,
    decoder_attention_type="casual",
    pe="learned",
    activation="GELU",
    layer_norm_type="pre",
    bias=False,
    dropout=dropout
).to(device)

num_params = sum(p.numel() for p in model.parameters())
print(f"Model initialized with {num_params / 1e6:.2f}M parameters.\n")

# -----------------------------------------------------------------------------
# 4. Configure AdamW Optimizer (Separate 2D Weights from 1D Biases/LayerNorms)
# -----------------------------------------------------------------------------
param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]

optim_groups = [
    {"params": decay_params, "weight_decay": weight_decay},
    {"params": nodecay_params, "weight_decay": 0.0}
]
optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=(0.9, 0.95))

# Learning rate scheduler: Linear Warmup -> Cosine Decay
def get_lr(step):
    if step < warmup_iters:
        return learning_rate * (step + 1) / warmup_iters
    if step > max_iters:
        return min_lr
    decay_ratio = (step - warmup_iters) / (max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                _, loss = model(X, targets=Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

# -----------------------------------------------------------------------------
# 5. Training Loop
# -----------------------------------------------------------------------------
print("Starting training...")
model.train()

for step in range(max_iters):
    # Update learning rate for current step
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    # Periodic evaluation
    if step % eval_interval == 0 or step == max_iters - 1:
        losses = estimate_loss()
        print(f"Step {step:4d}/{max_iters} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f} | LR: {lr:.6f}")

    # Forward & Backward pass with Mixed Precision
    xb, yb = get_batch("train")
    with ctx:
        logits, loss = model(xb, targets=yb)

    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optimizer)
    scaler.update()

# Save trained model checkpoint
checkpoint_path = "kalif_nanogpt.pt"
model.save(checkpoint_path)
print(f"\nModel saved to {checkpoint_path}!")

# -----------------------------------------------------------------------------
# 6. Generate Shakespeare-Style Text
# -----------------------------------------------------------------------------
print("\n--- Generated Text ---")
prompt = "Hello"
context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
generated_ids = model.generate(context, max_new_tokens=500, temperature=0.8, top_k=40)
print(decode(generated_ids[0].tolist()))
