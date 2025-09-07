import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- utils ----------

def sinusoidal_time_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Create sinusoidal timestep embeddings.
    timesteps: (batch,)
    returns: (batch, dim)
    """
    device = timesteps.device
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(0, half, device=device, dtype=torch.float32) / (half - 1 + 1e-8)
    )
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.act2 = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_ch)
        )
        self.res_conv = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act1(self.norm1(x)))
        temb = self.time_mlp(t_emb).unsqueeze(-1).unsqueeze(-1)
        h = h + temb
        h = self.conv2(self.dropout(self.act2(self.norm2(h))))
        return h + self.res_conv(x)


class AttentionBlock(nn.Module):
    """Simple self-attention for small 28x28 features."""
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        h_in = x
        x = self.norm(x)
        q = self.q(x).reshape(b, c, h*w).transpose(1, 2)   # (b, hw, c)
        k = self.k(x).reshape(b, c, h*w)                   # (b, c, hw)
        w_attn = torch.softmax(q @ k / math.sqrt(c), dim=-1)
        v = self.v(x).reshape(b, c, h*w).transpose(1, 2)   # (b, hw, c)
        h_out = (w_attn @ v).transpose(1, 2).reshape(b, c, h, w)
        return h_in + self.proj(h_out)


class UNet(nn.Module):
    """
    A lightweight UNet backbone for 28x28 grayscale MNIST.
    """
    def __init__(self, in_ch: int = 1, base_ch: int = 64, ch_mults=(1, 2, 2), num_res_blocks: int = 2,
                 time_dim: int = 128, dropout: float = 0.0, num_classes: Optional[int] = None):
        super().__init__()
        self.time_dim = time_dim
        self.num_classes = num_classes

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )

        if num_classes is not None:
            self.label_emb = nn.Embedding(num_classes, time_dim)
        else:
            self.label_emb = None

        self.in_conv = nn.Conv2d(in_ch, base_ch, 3, padding=1)

        self.downs = nn.ModuleList()
        chs = [base_ch]
        in_chs = base_ch
        for i, mult in enumerate(ch_mults):
            out_chs = base_ch * mult
            for _ in range(num_res_blocks):
                self.downs.append(ResidualBlock(in_chs, out_chs, time_dim, dropout))
                in_chs = out_chs
                if i >= 1:
                    self.downs.append(AttentionBlock(in_chs))
                chs.append(in_chs)
            if i != len(ch_mults) - 1:
                self.downs.append(nn.Conv2d(in_chs, in_chs, 3, stride=2, padding=1))
                chs.append(in_chs)

        self.mid1 = ResidualBlock(in_chs, in_chs, time_dim, dropout)
        self.mid_attn = AttentionBlock(in_chs)
        self.mid2 = ResidualBlock(in_chs, in_chs, time_dim, dropout)

        self.ups = nn.ModuleList()
        for i, mult in reversed(list(enumerate(ch_mults))):
            out_chs = base_ch * mult
            for _ in range(num_res_blocks + 1):
                self.ups.append(ResidualBlock(in_chs + chs.pop(), out_chs, time_dim, dropout))
                in_chs = out_chs
                if i >= 1:
                    self.ups.append(AttentionBlock(in_chs))
            if i != 0:
                self.ups.append(nn.ConvTranspose2d(in_chs, in_chs, 4, stride=2, padding=1))

        self.out_norm = nn.GroupNorm(8, in_chs)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(in_chs, in_ch, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: Optional[torch.Tensor] = None) -> torch.Tensor:
        t_emb = sinusoidal_time_embedding(t, self.time_dim)
        if self.label_emb is not None:
            if y is None:
                raise ValueError("Conditional UNet requires class labels y.")
            t_emb = t_emb + self.label_emb(y)
        t_emb = self.time_mlp(t_emb)

        hs = []
        h = self.in_conv(x)
        hs.append(h)
        for m in self.downs:
            if isinstance(m, ResidualBlock):
                h = m(h, t_emb); hs.append(h)
            elif isinstance(m, AttentionBlock):
                h = m(h)
            else:
                h = m(h); hs.append(h)

        h = self.mid2(self.mid_attn(self.mid1(h, t_emb)), t_emb)

        for m in self.ups:
            if isinstance(m, ResidualBlock):
                h = torch.cat([h, hs.pop()], dim=1)
                h = m(h, t_emb)
            elif isinstance(m, AttentionBlock):
                h = m(h)
            else:
                h = m(h)

        h = self.out_conv(self.out_act(self.out_norm(h)))
        return h


class DDPM(nn.Module):
    def __init__(self, model: Optional[nn.Module] = None, timesteps: int = 1000, beta_schedule: str = "linear"):
        super().__init__()
        self.timesteps = timesteps
        self.model = model or UNet(in_ch=1, base_ch=64, ch_mults=(1, 2, 2), num_res_blocks=2, time_dim=128)
        self.register_buffer("betas", self.make_beta_schedule(beta_schedule, timesteps))
        alphas = 1.0 - self.betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1, device=alphas.device), alphas_cumprod[:-1]], dim=0)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        self.register_buffer("posterior_variance", self.betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod))

    @staticmethod
    def make_beta_schedule(schedule: str, timesteps: int) -> torch.Tensor:
        if schedule == "linear":
            return torch.linspace(1e-4, 0.02, timesteps, dtype=torch.float32)
        elif schedule == "cosine":
            s = 0.008
            steps = timesteps + 1
            x = torch.linspace(0, timesteps, steps, dtype=torch.float32)
            alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi / 2) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            return betas.clamp(1e-8, 0.999)
        else:
            raise ValueError(f"Unknown beta schedule: {schedule}")

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        if noise is None: noise = torch.randn_like(x_start)
        return self.sqrt_alphas_cumprod[t][:, None, None, None] * x_start + \
               self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None] * noise

    def p_losses(self, x_start: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise)
        pred = self.model(x_noisy, t)
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def p_sample(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        betas_t = self.betas[t][:, None, None, None]
        sqrt_recip_alpha_t = self.sqrt_recip_alphas[t][:, None, None, None]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        eps = self.model(x, t)
        mean = (1 / torch.sqrt(1 - betas_t)) * (x - betas_t / sqrt_one_minus_alphas_cumprod_t * eps)
        if (t == 0).all(): return mean
        var = self.posterior_variance[t][:, None, None, None]
        noise = torch.randn_like(x)
        return mean + torch.sqrt(var) * noise

    @torch.no_grad()
    def sample(self, batch_size: int, shape=(1, 28, 28), device: torch.device = torch.device("cpu")) -> torch.Tensor:
        img = torch.randn(batch_size, *shape, device=device)
        for i in reversed(range(self.timesteps)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            img = self.p_sample(img, t)
        return img.clamp(-1, 1)


class ConditionalDDPM(DDPM):
    def __init__(self, num_classes: int = 10, timesteps: int = 1000, beta_schedule: str = "linear"):
        super().__init__(
            model=UNet(in_ch=1, base_ch=64, ch_mults=(1, 2, 2), num_res_blocks=2, time_dim=128, num_classes=num_classes),
            timesteps=timesteps,
            beta_schedule=beta_schedule,
        )

    def p_losses(self, x_start: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise)
        pred = self.model(x_noisy, t, y)
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def p_sample(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        betas_t = self.betas[t][:, None, None, None]
        sqrt_recip_alpha_t = self.sqrt_recip_alphas[t][:, None, None, None]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        eps = self.model(x, t, y)
        mean = (1 / torch.sqrt(1 - betas_t)) * (x - betas_t / sqrt_one_minus_alphas_cumprod_t * eps)
        if (t == 0).all(): return mean
        var = self.posterior_variance[t][:, None, None, None]
        noise = torch.randn_like(x)
        return mean + torch.sqrt(var) * noise

    @torch.no_grad()
    def sample(self, y: torch.Tensor, shape=(1, 28, 28), device: torch.device = torch.device("cpu")) -> torch.Tensor:
        batch_size = y.shape[0]
        img = torch.randn(batch_size, *shape, device=device)
        for i in reversed(range(self.timesteps)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            img = self.p_sample(img, t, y)
        return img.clamp(-1, 1)

