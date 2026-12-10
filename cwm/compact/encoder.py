"""CompACT's encoder (QFormer + FSQ) on DINOv2 features, and its loader for the planner, in plain torch: the planner
needs neither the decoder nor the CompACT repository.
"""
import os
from types import SimpleNamespace

import torch
import torch.nn as nn

from cwm.compact.fsq import FSQ

ENCODER_FILE = "encoder.pt"


class FeatureQFormer(nn.Module):
    """DINOv3EncoderQFormer of the release (vit_components.py) with its default settings and the frozen DINOv3 backbone
    replaced by cached DINOv2 ViT-S/14 patch features [B, 256, 384]; the release ties the width to the backbone's.
    Linear layers keep PyTorch's default init, as the release's init_weights() leaves them."""

    def __init__(self, feat_dim=384, num_1d_tokens=16, out_proj_dim=6, num_registers=0, num_qformer_layers=5,
                 num_attention_heads=8, final_norm=True):
        super().__init__()
        self.latent_dim = feat_dim
        self.num_1d_tokens = num_1d_tokens
        self.query_tokens = nn.Parameter(torch.zeros(1, num_1d_tokens + num_registers, feat_dim))
        nn.init.trunc_normal_(self.query_tokens, 0.0, 0.02, a=-2 * 0.02, b=2 * 0.02)
        self.qformer_layers = nn.ModuleList([
            nn.TransformerDecoderLayer(d_model=feat_dim, nhead=num_attention_heads, dim_feedforward=feat_dim * 4,
                                       dropout=0.1, activation="gelu", batch_first=True)
            for _ in range(num_qformer_layers)])
        self.out_proj = nn.Linear(feat_dim, out_proj_dim) if out_proj_dim != feat_dim else nn.Identity()
        self.final_norm_layer = nn.LayerNorm(feat_dim) if final_norm else nn.Identity()

    def latent(self, feats):
        """feats [B, 256, feat_dim] -> pre-quantization latent [B, num_1d_tokens, out_proj_dim]."""
        x = self.query_tokens.expand(feats.shape[0], -1, -1)
        for layer in self.qformer_layers:
            x = layer(tgt=x, memory=feats)
        return self.out_proj(self.final_norm_layer(x))[:, :self.num_1d_tokens]


def build_encoder(cfg):
    enc = FeatureQFormer(feat_dim=cfg["feat_dim"], num_1d_tokens=cfg["num_1d_tokens"], out_proj_dim=cfg["code_dim"],
                         num_registers=cfg["num_registers"], num_qformer_layers=cfg["qformer_layers"],
                         num_attention_heads=cfg["qformer_heads"])
    return enc, FSQ(cfg["levels"])


class PlanningEncoder(nn.Module):
    """Frozen encoder + FSQ for cwm.plan.wm (latent "compact"): encode(feats) -> codes [B, 16, 6]. `cfg` mimics the
    Stage 1 model's (num_registers = tokens, code_dim = channels per token)."""

    def __init__(self, encoder, fsq, cfg):
        super().__init__()
        self.encoder, self.fsq = encoder, fsq
        self.cfg = SimpleNamespace(num_registers=cfg["num_1d_tokens"], code_dim=cfg["code_dim"], compact=dict(cfg))

    @torch.no_grad()
    def encode(self, feats):
        codes, _, _ = self.fsq(self.encoder.latent(feats.float()))
        return codes.float()


def save_encoder(path, encoder, cfg, step):
    torch.save({"cfg": dict(cfg), "step": int(step), "encoder": encoder.state_dict()}, path)


def load_planning_encoder(path, device):
    """path: a CompACT run's encoder.pt (or its folder)."""
    if os.path.isdir(path):
        path = os.path.join(path, ENCODER_FILE)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    enc, fsq = build_encoder(ck["cfg"])
    enc.load_state_dict(ck["encoder"])
    return PlanningEncoder(enc, fsq, ck["cfg"]).to(device).eval()
