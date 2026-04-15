"""
Latent Diffusion Model on MNIST — Interactive Dash Dashboard
=============================================================
This script implements a **Latent Diffusion Model (LDM)** trained on MNIST.
Instead of running diffusion directly on pixel space, it:

  1. Trains a **Variational Autoencoder (VAE)** to compress 28×28 images
     into a compact latent representation (e.g. 4-channel 7×7).
  2. Runs the **DDPM diffusion process in latent space** — faster and more
     efficient than pixel-space diffusion.
  3. Decodes generated latents back to pixel space for visualization.

The Dash interface mirrors the vanilla DDPM dashboard with added parameters
for latent dimension and a two-phase training: VAE pre-training → latent
diffusion training.

Run:
    python 2_latent_diffussion.py

Then open http://127.0.0.1:8051 in your browser.
"""

import os, threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from dash import dcc, html, State

from shared.diffusion_utils import (
    DEVICE, precompute_schedule, q_sample, sample_latents,
    tensor_to_b64, SinusoidalPositionEmbedding, Block,
)
from shared.dash_app import (
    TrainingState, INPUT_STYLE, make_training_tab, make_loss_figure,
    build_app, register_callbacks,
)

# ──────────────────────────────────────────────────────────────────────
# 0. Settings
# ──────────────────────────────────────────────────────────────────────
IMG_SIZE = 28
CHANNELS = 1
LATENT_CHANNELS = 4       # number of latent feature maps
LATENT_SIZE = 7            # spatial resolution of latent (28 / 4 = 7)
CHECKPOINT_DIR = Path("checkpoints/latent")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────
# 1. VAE (encoder + decoder)
# ──────────────────────────────────────────────────────────────────────

class Encoder(nn.Module):
    """Compress 1×28×28 → latent_ch×7×7  (2 down-samples: 28→14→7)."""
    def __init__(self, in_ch=1, latent_ch=LATENT_CHANNELS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, stride=2, padding=1),   # 28→14
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),      # 14→7
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),                # 7→7
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.mu_conv = nn.Conv2d(128, latent_ch, 1)
        self.logvar_conv = nn.Conv2d(128, latent_ch, 1)

    def forward(self, x):
        h = self.net(x)
        return self.mu_conv(h), self.logvar_conv(h)


class Decoder(nn.Module):
    """Reconstruct latent_ch×7×7 → 1×28×28  (2 up-samples: 7→14→28)."""
    def __init__(self, latent_ch=LATENT_CHANNELS, out_ch=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(latent_ch, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),  # 7→14
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),   # 14→28
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, out_ch, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)


class VAE(nn.Module):
    """Full VAE: encode → reparameterize → decode."""
    def __init__(self, latent_ch=LATENT_CHANNELS):
        super().__init__()
        self.encoder = Encoder(latent_ch=latent_ch)
        self.decoder = Decoder(latent_ch=latent_ch)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar

    def encode(self, x):
        mu, logvar = self.encoder(x)
        return self.reparameterize(mu, logvar)

    def decode(self, z):
        return self.decoder(z)


def vae_loss(recon, x, mu, logvar, kl_weight=1e-3):
    """Reconstruction (MSE) + KL divergence."""
    recon_loss = F.mse_loss(recon, x, reduction="mean")
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_weight * kl, recon_loss, kl

# ──────────────────────────────────────────────────────────────────────
# 2. Latent-space U-Net
# ──────────────────────────────────────────────────────────────────────

class LatentUNet(nn.Module):
    """
    U-Net operating on latent_ch × 7 × 7 tensors.
    Topology: 7 → Pad(8) → Down(4) → Bottleneck → Up(8) → Crop(7)
    """
    def __init__(self, latent_ch=LATENT_CHANNELS, down_channels=(64, 128),
                 time_emb_dim=32):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU(),
        )
        self.conv0 = nn.Conv2d(latent_ch, down_channels[0], 3, padding=1)

        # Downs
        self.downs = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for i in range(len(down_channels) - 1):
            self.downs.append(Block(down_channels[i], down_channels[i+1], time_emb_dim))
            self.downsamples.append(Downsample(down_channels[i+1]))

        self.bottleneck = Block(down_channels[-1], down_channels[-1], time_emb_dim)

        # Ups
        self.ups = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        rev = list(reversed(down_channels)) # 128, 64
        for i in range(len(rev) - 1):
            self.upsamples.append(Upsample(rev[i]))
            # After upsampling, we concatenate with a residual that has the
            # same number of channels, so the block input has 2 * rev[i] channels.
            self.ups.append(Block(2 * rev[i], rev[i+1], time_emb_dim))

        self.output = nn.Conv2d(down_channels[0], latent_ch, 1)

    def forward(self, x, timestep):
        t = self.time_mlp(timestep)
        # Pad 7→8
        x = F.pad(x, (1, 0, 1, 0))  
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
            if x.shape[2:] != res.shape[2:]:
                x = F.interpolate(x, size=res.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, res], dim=1)
            x = block(x, t)
            
        x = self.output(x)
        return x[:, :, 1:, 1:]  # crop 8→7

# ──────────────────────────────────────────────────────────────────────
# 3. Forward noising visualization (in latent space)
# ──────────────────────────────────────────────────────────────────────

def make_noising_figure(vae, schedule, timesteps):
    """Show original → encoded → noised-at-various-t → decoded."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    sample_img = dataset[0][0].unsqueeze(0).to(DEVICE)

    vae.eval()
    with torch.no_grad():
        z = vae.encode(sample_img)

    steps = [0, timesteps // 4, timesteps // 2, 3 * timesteps // 4, timesteps - 1]
    decoded_images = []
    with torch.no_grad():
        # First: original image
        decoded_images.append(sample_img.squeeze(0))
        for step in steps:
            t = torch.tensor([step], device=DEVICE)
            noisy_z, _ = q_sample(z, t, schedule)
            decoded = vae.decode(noisy_z)
            decoded_images.append(decoded.squeeze(0))

    return tensor_to_b64(torch.stack(decoded_images), nrow=len(decoded_images))

# ──────────────────────────────────────────────────────────────────────
# 4. Sample generation (latent → pixel)
# ──────────────────────────────────────────────────────────────────────

@torch.no_grad()
def sample_images(unet, vae, schedule, n=16, timesteps=300):
    """Generate images: sample latents via reverse diffusion, decode with VAE."""
    z = sample_latents(unet, schedule, n, LATENT_CHANNELS, LATENT_SIZE, timesteps)
    vae.eval()
    images = vae.decode(z)
    return images.clamp(-1, 1)

# ──────────────────────────────────────────────────────────────────────
# 5. Training state + loop
# ──────────────────────────────────────────────────────────────────────

training_state = TrainingState()


def training_loop(epochs, batch_size, lr, timesteps, patience):
    """Two-phase training: VAE pre-training → latent diffusion training."""
    ts = training_state
    ts.timesteps = timesteps
    ts.total_epochs = epochs

    # ── Data ──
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

    # ── Phase 1: Train VAE ──
    vae_epochs = max(5, epochs // 4)  # spend ~25% of epochs on VAE
    diff_epochs = epochs - vae_epochs

    vae = VAE().to(DEVICE)
    vae_opt = torch.optim.Adam(vae.parameters(), lr=lr)

    ts.status = "Phase 1: Training VAE…"
    ts.is_training = True

    for epoch in range(1, vae_epochs + 1):
        if ts.should_stop:
            ts.status = "⏹ Stopped by user"
            break

        vae.train()
        epoch_loss, count = 0.0, 0
        for images, _ in train_loader:
            if ts.should_stop:
                break
            images = images.to(DEVICE)
            recon, mu, logvar = vae(images)
            loss, _, _ = vae_loss(recon, images, mu, logvar)
            vae_opt.zero_grad()
            loss.backward()
            vae_opt.step()
            epoch_loss += loss.item()
            count += 1

        avg_train = epoch_loss / max(count, 1)

        # VAE validation
        vae.eval()
        val_loss_total, val_count = 0.0, 0
        with torch.no_grad():
            for images, _ in val_loader:
                images = images.to(DEVICE)
                recon, mu, logvar = vae(images)
                loss, _, _ = vae_loss(recon, images, mu, logvar)
                val_loss_total += loss.item()
                val_count += 1
        avg_val = val_loss_total / max(val_count, 1)

        with ts.lock:
            ts.epoch = epoch
            ts.losses.append(avg_train)
            ts.val_losses.append(avg_val)

        # Show VAE reconstructions as "samples"
        with torch.no_grad():
            sample_in = next(iter(val_loader))[0][:16].to(DEVICE)
            recon_out, _, _ = vae(sample_in)
            # Show original (top row) + reconstruction (bottom row)
            display = torch.cat([sample_in, recon_out], dim=0)
        with ts.lock:
            ts.sample_b64 = tensor_to_b64(display, nrow=8)

        ts.status = f"VAE {epoch}/{vae_epochs}  —  Train: {avg_train:.5f}  Val: {avg_val:.5f}"

    if ts.should_stop:
        ts.is_training = False
        return

    # ── Phase 2: Train diffusion in latent space ──
    schedule = precompute_schedule(timesteps)
    unet = LatentUNet().to(DEVICE)
    diff_opt = torch.optim.Adam(unet.parameters(), lr=lr)

    ts.model = unet
    ts.schedule = schedule

    # Show noising process in latent space (decoded for visualization)
    ts.noising_b64 = make_noising_figure(vae, schedule, timesteps)

    ts.status = "Phase 2: Training Latent Diffusion…"

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, diff_epochs + 1):
        if ts.should_stop:
            ts.status = "⏹ Stopped by user"
            break

        global_epoch = vae_epochs + epoch

        # ── Train ──
        unet.train()
        vae.eval()
        epoch_loss, count = 0.0, 0
        for images, _ in train_loader:
            if ts.should_stop:
                break
            images = images.to(DEVICE)
            with torch.no_grad():
                z = vae.encode(images)

            t = torch.randint(0, timesteps, (z.size(0),), device=DEVICE)
            noisy_z, noise = q_sample(z, t, schedule)
            pred = unet(noisy_z, t)
            loss = F.mse_loss(pred, noise)

            diff_opt.zero_grad()
            loss.backward()
            diff_opt.step()
            epoch_loss += loss.item()
            count += 1

        avg_train = epoch_loss / max(count, 1)

        # ── Validate ──
        unet.eval()
        val_loss_total, val_count = 0.0, 0
        with torch.no_grad():
            for images, _ in val_loader:
                images = images.to(DEVICE)
                z = vae.encode(images)
                t = torch.randint(0, timesteps, (z.size(0),), device=DEVICE)
                noisy_z, noise = q_sample(z, t, schedule)
                val_loss_total += F.mse_loss(unet(noisy_z, t), noise).item()
                val_count += 1
        avg_val = val_loss_total / max(val_count, 1)

        with ts.lock:
            ts.epoch = global_epoch
            ts.losses.append(avg_train)
            ts.val_losses.append(avg_val)

        # Generate samples from latent diffusion → VAE decode
        samples = sample_images(unet, vae, schedule, n=16, timesteps=timesteps)
        with ts.lock:
            ts.sample_b64 = tensor_to_b64(samples, nrow=4)

        ts.status = (f"Diff {epoch}/{diff_epochs} (epoch {global_epoch}/{epochs})  —  "
                     f"Train: {avg_train:.5f}  Val: {avg_val:.5f}")

        # ── Early stopping ──
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
        else:
            patience_counter += 1

        if patience > 0 and patience_counter >= patience:
            ts.early_stopped = True
            ts.status = (f"⏸ Early stop at epoch {global_epoch} "
                         f"(patience {patience})  —  Best val: {best_val_loss:.5f}")
            _save_ckpt(global_epoch, unet, vae, diff_opt, ts, timesteps)
            break

        if epoch % 5 == 0 or epoch == diff_epochs:
            _save_ckpt(global_epoch, unet, vae, diff_opt, ts, timesteps)

    ts.is_training = False
    if not ts.should_stop and not ts.early_stopped:
        ts.status = f"✅ Training complete — {epochs} epochs"


def _save_ckpt(epoch, unet, vae, optimiser, ts, timesteps):
    ckpt_path = CHECKPOINT_DIR / f"ldm_mnist_epoch{epoch:03d}.pt"
    torch.save({
        "epoch": epoch,
        "unet_state_dict": unet.state_dict(),
        "vae_state_dict": vae.state_dict(),
        "optimizer_state_dict": optimiser.state_dict(),
        "losses": ts.losses,
        "val_losses": ts.val_losses,
        "timesteps": timesteps,
        "latent_channels": LATENT_CHANNELS,
        "latent_size": LATENT_SIZE,
    }, ckpt_path)

# ──────────────────────────────────────────────────────────────────────
# 6. Inference callback
# ──────────────────────────────────────────────────────────────────────

def generate_fn(ckpt_path, n_samples):
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    timesteps = ckpt.get("timesteps", 300)
    schedule = precompute_schedule(timesteps)

    vae = VAE(latent_ch=ckpt.get("latent_channels", LATENT_CHANNELS)).to(DEVICE)
    vae.load_state_dict(ckpt["vae_state_dict"])
    vae.eval()

    unet = LatentUNet(latent_ch=ckpt.get("latent_channels", LATENT_CHANNELS)).to(DEVICE)
    unet.load_state_dict(ckpt["unet_state_dict"])
    unet.eval()

    n_samples = min(max(n_samples or 16, 1), 64)
    nrow = min(n_samples, 8)
    samples = sample_images(unet, vae, schedule, n=n_samples, timesteps=timesteps)
    b64 = tensor_to_b64(samples, nrow=nrow)

    img_el = html.Img(src=b64, className="sample-img",
                      style={"maxWidth": "500px", "margin": "0 auto"})
    status = f"✅  Generated {n_samples} images using {Path(ckpt_path).name}"
    fig = make_loss_figure(ckpt.get("losses", []), ckpt.get("val_losses", []))
    return img_el, status, fig

# ──────────────────────────────────────────────────────────────────────
# 7. Build & run
# ──────────────────────────────────────────────────────────────────────

app = build_app(
    title="Latent Diffusion Model",
    subtitle="MNIST digit generation — diffusion in VAE latent space",
    training_tab=make_training_tab(),
    checkpoint_dir=CHECKPOINT_DIR,
)

register_callbacks(app, training_state, training_loop, generate_fn, CHECKPOINT_DIR)

if __name__ == "__main__":
    print(f"\n✨ Latent Diffusion MNIST Dashboard")
    print(f"   Device : {DEVICE}")
    print(f"   Latent : {LATENT_CHANNELS}ch × {LATENT_SIZE}×{LATENT_SIZE}")
    print(f"   Open   : http://127.0.0.1:8051\n")
    app.run(debug=False, port=8051)
