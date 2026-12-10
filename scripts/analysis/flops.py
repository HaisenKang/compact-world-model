"""Parameters and forward FLOPs per frame of the planning encoder: frozen DINOv2 ViT-S/14 (224 px) + a Stage 1
compressor. Counted with torch.utils.flop_counter (matmul / conv FLOPs, 2 per multiply-add), batch 1, on cuda:0.

    python scripts/analysis/flops.py STAGE1_CKPT
"""
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode

from cwm.stage1 import data as D
from cwm.stage1.model import load_checkpoint

dev = "cuda:0"


def count(fn, x):
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        fn(x)
    return fc.get_total_flops()


def params(m):
    return sum(p.numel() for p in m.parameters())


vit = D.official_encoder(dev)
s1, _ = load_checkpoint(sys.argv[1], dev)
s1.eval()
x224 = torch.rand(1, 3, 224, 224, device=dev)
f_vit = count(vit, x224)
feats = vit(x224)
f_s1 = count(s1.compressor, s1.standardize(feats))
p_vit = params(vit.model) if hasattr(vit, "model") else params(vit)
print(f"[flops] DINOv2 ViT-S/14 224 px: {p_vit / 1e6:.2f} M params, {f_vit / 1e9:.2f} GFLOP; Stage 1 compressor "
      f"{sys.argv[1].split('/')[-2]}: {params(s1.compressor) / 1e6:.2f} M params, {f_s1 / 1e9:.3f} GFLOP; "
      f"total {(p_vit + params(s1.compressor)) / 1e6:.2f} M, {(f_vit + f_s1) / 1e9:.2f} GFLOP")
