"""Stage 1: an autoencoder that compresses frozen DINOv2 patch features into K code tokens.

    patch features [B, 256, 384]  --Compressor-->  code [B, K, code_dim]  --Decoder-->  patches [B, 256, 384]

Compressor styles: "register" (ours: K learned registers are processed together with the patch tokens and only the
registers are kept) and "perceiver" (baseline: K learned latents cross-attend to the patches in every block). The
decoder sees only the code; planning uses only the compressor.
"""
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Stage1Config:
    in_dim: int = 384          # width of the frozen patch features (DINOv2 ViT-S/14)
    num_patches: int = 256     # 16 x 16 patches at 224 px
    dim: int = 384             # transformer width
    depth: int = 4             # blocks in the compressor and in the decoder
    heads: int = 6
    mlp_ratio: float = 4.0
    num_registers: int = 64    # K, tokens per frame after compression
    code_dim: int = 16         # width of each code token
    code_norm: str = "rms"     # "rms": unit root-mean-square per token; "rms_frame": unit RMS over the whole code of
                               # a frame; "layernorm"; "none"
    style: str = "register"    # "register": K learned registers read the patches, only they are kept;
                               # "perceiver": K learned latents cross-attend to [patches; latents] in every block,
                               # the patches are never updated


def normalize_code(z, mode):
    """Fix the scale of every code token. "rms" keeps the mean (one constraint per token);
    "layernorm" also removes it (two constraints per token)."""
    z = z.float()
    if mode == "rms":
        return z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-8)
    if mode == "rms_frame":                                # z [..., K, d]: one scale for the whole code of a frame
        return z * torch.rsqrt(z.pow(2).mean((-2, -1), keepdim=True) + 1e-8)
    if mode == "layernorm":
        return F.layer_norm(z, (z.shape[-1],))
    if mode == "none":
        return z
    raise ValueError(mode)


class Block(nn.Module):
    """Pre-norm transformer block with full self-attention (no mask, no dropout)."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        b, n, c = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        x = x + self.proj(attn.transpose(1, 2).reshape(b, n, c))
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class CrossBlock(nn.Module):
    """Pre-norm Perceiver-resampler block (as in Flamingo): the latents attend to [inputs; latents], then an MLP
    updates the latents; the inputs are never updated. Same width, heads and MLP as Block."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.norm_x = nn.LayerNorm(dim, eps=1e-6)
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, lat, x):
        """lat [B, K, C] latents, x [B, N, C] inputs -> [B, K, C] updated latents."""
        b, k, c = lat.shape
        h = self.heads
        ln = self.norm1(lat)
        src = torch.cat([self.norm_x(x), ln], dim=1)                          # [B, N + K, C]
        q = self.q(ln).reshape(b, k, h, c // h).transpose(1, 2)               # [B, h, K, C/h]
        kv = self.kv(src).reshape(b, src.shape[1], 2, h, c // h).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(q, kv[0], kv[1])               # [B, h, K, C/h]
        lat = lat + self.proj(attn.transpose(1, 2).reshape(b, k, c))
        lat = lat + self.fc2(F.gelu(self.fc1(self.norm2(lat))))
        return lat


class Compressor(nn.Module):
    """[B, N, in_dim] standardized patch features -> [B, K, code_dim] code."""

    def __init__(self, cfg: Stage1Config):
        super().__init__()
        self.k = cfg.num_registers
        self.code_norm = cfg.code_norm
        self.style = cfg.style
        if self.style not in ("register", "perceiver"):
            raise ValueError(f"unknown compressor style {self.style}")
        self.in_proj = nn.Linear(cfg.in_dim, cfg.dim)
        self.pos = nn.Parameter(torch.zeros(1, cfg.num_patches, cfg.dim))
        self.registers = nn.Parameter(torch.zeros(1, cfg.num_registers, cfg.dim))   # perceiver: the latent queries
        block = CrossBlock if self.style == "perceiver" else Block
        self.blocks = nn.ModuleList([block(cfg.dim, cfg.heads, cfg.mlp_ratio) for _ in range(cfg.depth)])
        self.norm = nn.LayerNorm(cfg.dim, eps=1e-6)
        self.out_proj = nn.Linear(cfg.dim, cfg.code_dim)

    def hidden(self, feats):
        """[B, N, in_dim] standardized patch features -> [B, K, dim] token states before the output projection."""
        x = self.in_proj(feats) + self.pos
        if self.style == "perceiver":
            lat = self.registers.expand(x.shape[0], -1, -1)
            for blk in self.blocks:
                lat = blk(lat, x)
            return self.norm(lat)
        x = torch.cat([self.registers.expand(x.shape[0], -1, -1), x], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x[:, : self.k])

    def forward(self, feats):
        return normalize_code(self.out_proj(self.hidden(feats)), self.code_norm)


class Decoder(nn.Module):
    """[B, K, code_dim] code -> [B, N, in_dim] standardized patch features. Sees nothing but the code."""

    def __init__(self, cfg: Stage1Config):
        super().__init__()
        self.k = cfg.num_registers
        self.in_proj = nn.Linear(cfg.code_dim, cfg.dim)
        self.slot = nn.Parameter(torch.zeros(1, cfg.num_registers, cfg.dim))
        self.queries = nn.Parameter(torch.zeros(1, cfg.num_patches, cfg.dim))
        self.blocks = nn.ModuleList([Block(cfg.dim, cfg.heads, cfg.mlp_ratio) for _ in range(cfg.depth)])
        self.norm = nn.LayerNorm(cfg.dim, eps=1e-6)
        self.out_proj = nn.Linear(cfg.dim, cfg.in_dim)

    def forward(self, z):
        x = self.in_proj(z) + self.slot
        x = torch.cat([x, self.queries.expand(x.shape[0], -1, -1)], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.out_proj(self.norm(x[:, self.k:]))


class Stage1AE(nn.Module):
    def __init__(self, cfg: Stage1Config):
        super().__init__()
        self.cfg = cfg
        self.compressor = Compressor(cfg)
        self.decoder = Decoder(cfg)
        # statistics of the frozen features on the training split (set once, saved with the weights)
        self.register_buffer("feat_mean", torch.zeros(cfg.in_dim))
        self.register_buffer("feat_std", torch.ones(cfg.in_dim))
        self.register_buffer("pos_mean", torch.zeros(cfg.num_patches, cfg.in_dim))  # in standardized space
        self.apply(self._init)
        for p in (self.compressor.pos, self.compressor.registers, self.decoder.slot, self.decoder.queries):
            nn.init.trunc_normal_(p, std=0.02)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def set_stats(self, feat_mean, feat_std, pos_mean):
        self.feat_mean.copy_(feat_mean)
        self.feat_std.copy_(feat_std)
        self.pos_mean.copy_(pos_mean)

    def standardize(self, feats):
        return (feats.float() - self.feat_mean) / self.feat_std

    def encode(self, feats):
        """Raw frozen patch features [B, N, in_dim] -> code [B, K, code_dim]."""
        return self.compressor(self.standardize(feats))

    def decode(self, z):
        """Code -> reconstructed patch features in standardized space."""
        return self.decoder(z)

    def forward(self, feats, noise_std: float = 0.0):
        target = self.standardize(feats)
        z = self.compressor(target)
        z_in = z + noise_std * torch.randn_like(z) if (noise_std > 0 and self.training) else z
        return self.decoder(z_in), target, z

    def patch_weights(self, target, floor: float = 0.5):
        """Per-patch loss weights [B, N] with mean 1: larger where a patch differs from the average
        feature at its position (the parts of the scene that change), never below `floor`."""
        dev = (target - self.pos_mean).pow(2).mean(-1)
        return floor + (1.0 - floor) * dev / dev.mean(dim=1, keepdim=True).clamp_min(1e-8)

    def loss(self, recon, target, floor: float = 0.5):
        err = (recon.float() - target).pow(2).mean(-1)          # [B, N]
        w = self.patch_weights(target, floor)
        dev = (target - self.pos_mean).pow(2).mean(-1)
        k = max(1, target.shape[1] // 10)
        top = dev.topk(k, dim=1).indices                         # the 10% most changed patches
        return {
            "loss": (w * err).mean(),
            "mse_all": err.mean().detach(),
            "mse_fg": err.gather(1, top).mean().detach(),
        }


def count_parameters(module):
    return sum(p.numel() for p in module.parameters())


def expected_parameters(cfg: Stage1Config):
    """Analytic parameter counts of the register style, used by the tests."""
    d, h = cfg.dim, int(cfg.dim * cfg.mlp_ratio)
    block = (3 * d * d + 3 * d) + (d * d + d) + (d * h + h) + (h * d + d) + 4 * d
    comp = cfg.depth * block + (cfg.in_dim * d + d) + cfg.num_patches * d + cfg.num_registers * d + 2 * d \
        + (d * cfg.code_dim + cfg.code_dim)
    dec = cfg.depth * block + (cfg.code_dim * d + d) + cfg.num_registers * d + cfg.num_patches * d + 2 * d \
        + (d * cfg.in_dim + cfg.in_dim)
    return {"block": block, "compressor": comp, "decoder": dec}


def save_checkpoint(path, model: Stage1AE, **extra):
    torch.save({"cfg": asdict(model.cfg), "model": model.state_dict(), **extra}, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model = Stage1AE(Stage1Config(**ckpt["cfg"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device), ckpt
