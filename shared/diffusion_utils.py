import base64
import io
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import make_grid
from PIL import Image


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def precompute_schedule(
    timesteps: int,
    beta_start: float = 1e-4,
    beta_end: float = 2e-2,
) -> Dict[str, torch.Tensor]:
    """
    Pre-compute DDPM noise schedule and all derived quantities.
    """
    betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32, device=DEVICE)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = torch.cat(
        [torch.ones(1, device=DEVICE, dtype=torch.float32), alphas_cumprod[:-1]], dim=0
    )

    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)

    posterior_variance = (
        betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
    )
    # Numerical stability trick from the DDPM paper / reference code
    posterior_log_variance_clipped = torch.log(
        torch.clamp(posterior_variance, min=1e-20)
    )
    posterior_mean_coef1 = (
        betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
    )
    posterior_mean_coef2 = (
        (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)
    )

    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": alphas_cumprod,
        "alphas_cumprod_prev": alphas_cumprod_prev,
        "sqrt_alphas_cumprod": sqrt_alphas_cumprod,
        "sqrt_one_minus_alphas_cumprod": sqrt_one_minus_alphas_cumprod,
        "sqrt_recip_alphas": sqrt_recip_alphas,
        "posterior_variance": posterior_variance,
        "posterior_log_variance_clipped": posterior_log_variance_clipped,
        "posterior_mean_coef1": posterior_mean_coef1,
        "posterior_mean_coef2": posterior_mean_coef2,
    }


def _extract(coeff: torch.Tensor, t: torch.Tensor, x_shape) -> torch.Tensor:
    """
    Helper to gather per-timestep coefficients and reshape for broadcasting.
    """
    out = coeff.gather(-1, t)
    while out.dim() < len(x_shape):
        out = out.unsqueeze(-1)
    return out


def q_sample(x0: torch.Tensor, t: torch.Tensor, schedule: Dict[str, torch.Tensor]):
    """
    Diffusion forward process q(x_t | x_0).

    Returns:
        x_t, noise
    """
    noise = torch.randn_like(x0, device=DEVICE)
    sqrt_alphas_cumprod = _extract(schedule["sqrt_alphas_cumprod"], t, x0.shape)
    sqrt_one_minus_alphas_cumprod = _extract(
        schedule["sqrt_one_minus_alphas_cumprod"], t, x0.shape
    )
    x_t = sqrt_alphas_cumprod * x0.to(DEVICE) + sqrt_one_minus_alphas_cumprod * noise
    return x_t, noise


@torch.no_grad()
def p_sample(
    model: nn.Module,
    x: torch.Tensor,
    i: int,
    t: torch.Tensor,
    schedule: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """
    One reverse diffusion step p(x_{t-1} | x_t).

    Args:
        model: noise-predicting U-Net taking (x_t, t).
        x: current noisy sample x_t.
        i: current integer timestep index (used to check for final step).
        t: tensor of timesteps (batch,) matching x.
        schedule: precomputed schedule dict.
    """
    betas = schedule["betas"]
    sqrt_alphas_cumprod = schedule["sqrt_alphas_cumprod"]
    sqrt_one_minus_alphas_cumprod = schedule["sqrt_one_minus_alphas_cumprod"]
    posterior_variance = schedule["posterior_variance"]
    posterior_mean_coef1 = schedule["posterior_mean_coef1"]
    posterior_mean_coef2 = schedule["posterior_mean_coef2"]

    # Predict noise epsilon_theta(x_t, t)
    eps_theta = model(x, t)

    # Compute predicted x0 from predicted noise
    sqrt_alpha_cum = _extract(sqrt_alphas_cumprod, t, x.shape)
    sqrt_one_minus = _extract(sqrt_one_minus_alphas_cumprod, t, x.shape)
    x0_pred = (x - sqrt_one_minus * eps_theta) / torch.clamp(
        sqrt_alpha_cum, min=1e-8
    )

    # Compute posterior mean
    mean = (
        _extract(posterior_mean_coef1, t, x.shape) * x0_pred
        + _extract(posterior_mean_coef2, t, x.shape) * x
    )

    if i == 0:
        return mean

    # Add noise for t > 0
    noise = torch.randn_like(x, device=DEVICE)
    var = _extract(posterior_variance, t, x.shape)
    return mean + torch.sqrt(torch.clamp(var, min=1e-20)) * noise


@torch.no_grad()
def sample_latents(
    unet: nn.Module,
    schedule: Dict[str, torch.Tensor],
    n: int,
    latent_channels: int,
    latent_size: int,
    timesteps: int,
) -> torch.Tensor:
    """
    Run reverse diffusion in latent space.

    Returns:
        Latent tensor of shape (n, latent_channels, latent_size, latent_size).
    """
    x = torch.randn(
        n, latent_channels, latent_size, latent_size, device=DEVICE
    )
    for i in reversed(range(timesteps)):
        t = torch.full((n,), i, device=DEVICE, dtype=torch.long)
        x = p_sample(unet, x, i, t, schedule)
    return x


def tensor_to_b64(tensor: torch.Tensor, nrow: int = 8) -> str:
    """
    Convert a batch or grid of images in [-1, 1] or [0, 1] to a PNG data URI.
    """
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)

    # Assume input is in [-1, 1] range as used in training;
    # map to [0, 1] for visualization.
    grid = make_grid((tensor.clamp(-1, 1) + 1) / 2, nrow=nrow)
    ndarr = (grid.mul(255).clamp(0, 255).byte().cpu().numpy())
    if ndarr.shape[0] == 1:
        mode = "L"
    else:
        # CHW -> HWC
        ndarr = ndarr.transpose(1, 2, 0)
        mode = "RGB"
    img = Image.fromarray(ndarr, mode=mode)
    buff = io.BytesIO()
    img.save(buff, format="PNG")
    b64 = base64.b64encode(buff.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class SinusoidalPositionEmbedding(nn.Module):
    """
    Standard sinusoidal timestep embedding, as in Transformer / DDPM.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        if timesteps.dim() == 0:
            timesteps = timesteps[None]
        timesteps = timesteps.float().to(DEVICE)
        half_dim = self.dim // 2
        emb = torch.log(torch.tensor(10000.0, device=timesteps.device)) / (
            half_dim - 1
        )
        emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
        emb = timesteps[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if self.dim % 2 == 1:  # zero-pad if dim is odd
            emb = F.pad(emb, (0, 1))
        return emb


class Block(nn.Module):
    """
    A simple residual block with time embedding conditioning.
    """

    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch

        self.norm1 = nn.GroupNorm(num_groups=8, num_channels=in_ch)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)

        self.norm2 = nn.GroupNorm(num_groups=8, num_channels=out_ch)
        self.act2 = nn.SiLU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

        self.time_mlp = nn.Linear(time_emb_dim, out_ch)

        if in_ch != out_ch:
            self.skip = nn.Conv2d(in_ch, out_ch, 1)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act1(self.norm1(x)))

        # Add time embedding
        t = self.time_mlp(t_emb)
        while t.dim() < h.dim():
            t = t.unsqueeze(-1)
        h = h + t

        h = self.conv2(self.act2(self.norm2(h)))
        return h + self.skip(x)


class Downsample(nn.Module):
    """
    Downsample by a factor of 2 using a strided convolution.
    """

    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """
    Upsample by a factor of 2 using a transposed convolution.
    """

    def __init__(self, ch: int):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_transpose(x)


