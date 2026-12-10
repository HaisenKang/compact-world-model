"""Feature statistics and reference numbers of a task, once after feature extraction.

Writes stats.pt (feature statistics used by Stage 1, Stage 2 and planning) and reference_k<K>.json (probe and
cost-quality numbers of the model-free references, see cwm.stage1.evaluate).

    python -m cwm.stage1.prepare --task pusht --registers 64
"""
import argparse
import json

import numpy as np
import torch

from cwm.stage1 import data as D
from cwm.stage1.evaluate import reference_evaluation


def compute_stats(cache, n=20000, seed=0):
    """Per-channel mean and std over training features, and the mean standardized feature per position."""
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(len(cache), size=min(n, len(cache)), replace=False))
    s1 = torch.zeros(384, dtype=torch.float64)
    s2 = torch.zeros(384, dtype=torch.float64)
    pos = torch.zeros(256, 384, dtype=torch.float64)
    for i in range(0, len(pick), 2000):
        f = cache.get(pick[i: i + 2000]).double()
        s1 += f.sum((0, 1))
        s2 += (f * f).sum((0, 1))
        pos += f.sum(0)
    count = len(pick)
    mean = s1 / (count * 256)
    std = (s2 / (count * 256) - mean ** 2).clamp_min(1e-12).sqrt()
    return {"mean": mean.float(), "std": std.float(), "pos_mean": ((pos / count - mean) / std).float(),
            "frames": count}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=D.TASKS)
    ap.add_argument("--registers", type=int, default=64, help="token count in the reference file name")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    stats = compute_stats(D.FeatureCache(a.task, "train"))
    torch.save(stats, D.stats_path(a.task))
    print(f"[stats] {a.task}: feature mean {float(stats['mean'].mean()):.3f}, std {float(stats['std'].mean()):.3f} "
          f"(averaged over channels), from {stats['frames']} frames", flush=True)
    ref = reference_evaluation(a.task, a.device, a.registers)
    print("[reference] " + json.dumps(ref), flush=True)
