"""
Vanilla Diffusion Model (DDPM) on MNIST — Interactive Dash Dashboard
=====================================================================
This script implements a Denoising Diffusion Probabilistic Model (DDPM)
trained on MNIST and provides a Dash web interface with two tabs:

  Tab 1 – Training:  Start training, watch the loss curve live, and see
                      sample images produced by the model at the current epoch.
  Tab 2 – Inference:  Load a previously saved checkpoint and generate new
                      digit images on demand.

Run:
    python 1_vanilla_diffussion.py

Then open http://127.0.0.1:8050 in your browser.
"""

import os, threading
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from dash import html, State

from shared.diffusion_utils import (
    DEVICE, precompute_schedule, q_sample, p_sample,
    tensor_to_b64, SinusoidalPositionEmbedding, Block,
    Downsample, Upsample
)
from shared.dash_app import (
    TrainingState, make_training_tab, make_loss_figure,
    build_app, register_callbacks,
)

# ──────────────────────────────────────────────────────────────────────
# 0. Settings
# ──────────────────────────────────────────────────────────────────────
IMG_SIZE = 28
CHANNELS = 1
CHECKPOINT_DIR = Path("checkpoints/vanilla")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────
# 1. U-Net model (simplified, fully convolutional)
# ──────────────────────────────────────────────────────────────────────

class SimpleUNet(nn.Module):
    """
    A small U-Net for 28×28 grayscale images.
    Architecture:
        conv0 → [Block, Downsample] x 2 → Bottleneck → [Upsample, Block] x 2 → output
    """
    def __init__(self, image_channels=1, down_channels=(64, 128, 256),
                 time_emb_dim=32):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU(),
        )
        self.conv0 = nn.Conv2d(image_channels, down_channels[0], 3, padding=1)

        self.downs = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for i in range(len(down_channels) - 1):
            self.downs.append(Block(down_channels[i], down_channels[i+1], time_emb_dim))
            self.downsamples.append(Downsample(down_channels[i+1]))

        self.bottleneck = Block(down_channels[-1], down_channels[-1], time_emb_dim)

        self.ups = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        rev = list(reversed(down_channels)) # 256, 128, 64
        for i in range(len(rev) - 1):
            self.upsamples.append(Upsample(rev[i]))
            # After upsampling, we concatenate with a residual that has the
            # same number of channels, so the block input has 2 * rev[i] channels.
            self.ups.append(Block(2 * rev[i], rev[i+1], time_emb_dim))

        self.output = nn.Conv2d(down_channels[0], image_channels, 1)

    def forward(self, x, timestep):
        t = self.time_mlp(timestep)
        x = F.pad(x, (2, 2, 2, 2))  # 28→32
        x = self.conv0(x)
        
        residuals = []
        for block, down in zip(self.downs, self.downsamples):
            x = block(x, t)
            residuals.append(x)
            x = down(x)
        
        x = self.bottleneck(x, t)
        
        for upsample, block in zip(self.upsamples, self.ups):
            x = upsample(x)
            res = residuals.pop()
            # Spatially align if needed (e.g. 8x8 vs 7x7, though here it is power-of-2)
            if x.shape[2:] != res.shape[2:]:
                x = F.interpolate(x, size=res.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, res], dim=1)
            x = block(x, t)
            
        x = self.output(x)
        return x[:, :, 2:30, 2:30]  # crop 32→28

# ──────────────────────────────────────────────────────────────────────
# 2. Sampling (reverse diffusion in pixel space)
# ──────────────────────────────────────────────────────────────────────

@torch.no_grad()
def sample_images(model, schedule, n=16, timesteps=300):
    """Generate n images via full reverse diffusion."""
    model.eval()
    img = torch.randn(n, CHANNELS, IMG_SIZE, IMG_SIZE, device=DEVICE)
    for i in reversed(range(timesteps)):
        t = torch.full((n,), i, device=DEVICE, dtype=torch.long)
        img = p_sample(model, img, i, t, schedule)
    model.train()
    return img.clamp(-1, 1)

# ──────────────────────────────────────────────────────────────────────
# 3. Forward noising visualization
# ──────────────────────────────────────────────────────────────────────

def make_noising_figure(schedule, timesteps):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    sample_img = dataset[0][0].unsqueeze(0).to(DEVICE)

    steps = [0, timesteps // 4, timesteps // 2, 3 * timesteps // 4, timesteps - 1]
    images = []
    for step in steps:
        t = torch.tensor([step], device=DEVICE)
        noisy, _ = q_sample(sample_img, t, schedule)
        images.append(noisy.squeeze(0))
    return tensor_to_b64(torch.stack(images), nrow=len(steps))

# ──────────────────────────────────────────────────────────────────────
# 4. Training loop
# ──────────────────────────────────────────────────────────────────────

training_state = TrainingState()


def training_loop(epochs, batch_size, lr, timesteps, patience):
    ts = training_state
    ts.timesteps = timesteps
    ts.total_epochs = epochs

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    full_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    val_size = int(0.1 * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=2)

    schedule = precompute_schedule(timesteps)
    model = SimpleUNet().to(DEVICE)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)

    ts.model = model
    ts.schedule = schedule
    ts.noising_b64 = make_noising_figure(schedule, timesteps)
    ts.status = "Training…"
    ts.is_training = True

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        if ts.should_stop:
            ts.status = "⏹ Stopped by user"
            break

        model.train()
        epoch_loss, count = 0.0, 0
        for images, _ in train_loader:
            if ts.should_stop:
                break
            images = images.to(DEVICE)
            t = torch.randint(0, timesteps, (images.size(0),), device=DEVICE)
            noisy, noise = q_sample(images, t, schedule)
            loss = F.mse_loss(model(noisy, t), noise)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            epoch_loss += loss.item()
            count += 1

        avg_train = epoch_loss / max(count, 1)

        model.eval()
        val_loss, val_count = 0.0, 0
        with torch.no_grad():
            for images, _ in val_loader:
                images = images.to(DEVICE)
                t = torch.randint(0, timesteps, (images.size(0),), device=DEVICE)
                noisy, noise = q_sample(images, t, schedule)
                val_loss += F.mse_loss(model(noisy, t), noise).item()
                val_count += 1
        avg_val = val_loss / max(val_count, 1)

        with ts.lock:
            ts.epoch = epoch
            ts.losses.append(avg_train)
            ts.val_losses.append(avg_val)

        samples = sample_images(model, schedule, n=16, timesteps=timesteps)
        with ts.lock:
            ts.sample_b64 = tensor_to_b64(samples, nrow=4)

        ts.status = f"Epoch {epoch}/{epochs}  —  Train: {avg_train:.5f}  Val: {avg_val:.5f}"

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
        else:
            patience_counter += 1

        if patience > 0 and patience_counter >= patience:
            ts.early_stopped = True
            ts.status = f"⏸ Early stop at epoch {epoch} (patience {patience})  —  Best val: {best_val_loss:.5f}"
            _save_ckpt(epoch, model, optimiser, ts, timesteps)
            break

        if epoch % 5 == 0 or epoch == epochs:
            _save_ckpt(epoch, model, optimiser, ts, timesteps)

    ts.is_training = False
    if not ts.should_stop and not ts.early_stopped:
        ts.status = f"✅ Training complete — {epochs} epochs"


def _save_ckpt(epoch, model, optimiser, ts, timesteps):
    ckpt_path = CHECKPOINT_DIR / f"ddpm_mnist_epoch{epoch:03d}.pt"
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimiser.state_dict(),
        "losses": ts.losses,
        "val_losses": ts.val_losses,
        "timesteps": timesteps,
    }, ckpt_path)

# ──────────────────────────────────────────────────────────────────────
# 5. Inference callback
# ──────────────────────────────────────────────────────────────────────

def generate_fn(ckpt_path, n_samples):
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    timesteps = ckpt.get("timesteps", 300)
    schedule = precompute_schedule(timesteps)
    model = SimpleUNet().to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    n_samples = min(max(n_samples or 16, 1), 64)
    nrow = min(n_samples, 8)
    samples = sample_images(model, schedule, n=n_samples, timesteps=timesteps)
    b64 = tensor_to_b64(samples, nrow=nrow)

    img_el = html.Img(src=b64, className="sample-img",
                      style={"maxWidth": "500px", "margin": "0 auto"})
    status = f"✅  Generated {n_samples} images using {Path(ckpt_path).name}"
    fig = make_loss_figure(ckpt.get("losses", []), ckpt.get("val_losses", []))
    return img_el, status, fig

# ──────────────────────────────────────────────────────────────────────
# 6. Build & run
# ──────────────────────────────────────────────────────────────────────

app = build_app(
    title="Denoising Diffusion Probabilistic Model",
    subtitle="MNIST digit generation with live training dashboard",
    training_tab=make_training_tab(),
    checkpoint_dir=CHECKPOINT_DIR,
)

register_callbacks(app, training_state, training_loop, generate_fn, CHECKPOINT_DIR)

if __name__ == "__main__":
    print(f"\n✨ DDPM MNIST Diffusion Dashboard")
    print(f"   Device : {DEVICE}")
    print(f"   Open   : http://127.0.0.1:8050\n")
    app.run(debug=True, port=8050)
