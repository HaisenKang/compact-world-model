"""FSQ (finite scalar quantization) as CompACT uses it: vector_quantize_pytorch.FSQ with default options, wrapped by
the release's FSQWrapper, in plain torch. Quantization runs in float32 outside autocast; forward returns (codes,
indices, zero commitment loss). Levels [8, 8, 8, 5, 5, 5] give the values {-1, -0.75, ..., 0.75} and
{-1, -0.5, 0, 0.5, 1}, 64,000 codes per token.
"""
import torch
import torch.nn as nn


def round_ste(z):
    """Rounding with a straight-through gradient."""
    return z + (z.round() - z).detach()


class FSQ(nn.Module):
    def __init__(self, levels, codebook_size=None):
        super().__init__()
        self.levels = [int(v) for v in levels]
        self.register_buffer("_levels", torch.tensor(self.levels, dtype=torch.int32), persistent=False)
        basis = torch.cumprod(torch.tensor([1] + self.levels[:-1]), dim=0, dtype=torch.int32)
        self.register_buffer("_basis", basis, persistent=False)
        self.codebook_dim = len(self.levels)
        self.codebook_size = int(torch.tensor(self.levels).prod())
        assert codebook_size is None or codebook_size == self.codebook_size, (codebook_size, self.codebook_size)

    def bound(self, z, eps=1e-3):
        """Squash each channel to the range of its L levels, as the upstream bound()."""
        half_l = (self._levels - 1) * (1 + eps) / 2
        offset = torch.where(self._levels % 2 == 0, 0.5, 0.0)
        shift = (offset / half_l).atanh()
        return (z + shift).tanh() * half_l - offset

    def quantize(self, z):
        return round_ste(self.bound(z)) / (self._levels // 2)

    def codes_to_indices(self, codes):
        half_width = self._levels // 2
        return ((codes * half_width + half_width) * self._basis).sum(dim=-1).round().to(torch.int32)

    def indices_to_codes(self, indices):
        level_indices = (indices.unsqueeze(-1) // self._basis) % self._levels
        half_width = self._levels // 2
        return (level_indices - half_width) / half_width

    def forward(self, z):
        assert z.shape[-1] == self.codebook_dim, z.shape
        orig_dtype = z.dtype
        with torch.autocast(device_type=z.device.type, enabled=False):
            zf = z if orig_dtype in (torch.float32, torch.float64) else z.float()
            codes = self.quantize(zf)
            indices = self.codes_to_indices(codes)
            codes = codes.to(orig_dtype)
        return codes, indices, torch.zeros(1, device=z.device)
