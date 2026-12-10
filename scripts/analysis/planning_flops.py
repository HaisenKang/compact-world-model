"""Compute per planning decision, counted with torch.utils.flop_counter rather than timed. One candidate = the
planner's 6-step unroll from 1 context frame (official EncPredWM.unroll, context window 2); one decision = 300 samples
x 30 CEM iterations, plus encoding the observation and the goal once. Counted for the JEPA-WM patch-feature model, ours
with the code cost, and ours with the decoded-feature cost (one Stage 1 decode of the last predicted frame per
candidate). Also prints parameter counts and the peak GPU memory of one 300-candidate unroll.

    python scripts/analysis/planning_flops.py STAGE1_CKPT STAGE2_OURS STAGE2_PATCH TASK [--device cuda:0]
"""
import argparse

import numpy as np
import torch
from tensordict import TensorDict
from torch.utils.flop_counter import FlopCounterMode

from cwm.plan.wm import CompressedWM
from cwm.stage1 import data as D
from cwm.stage1.model import load_checkpoint
from cwm.stage2 import data as D2
from cwm.stage2.model import build_world_model, set_attention

ap = argparse.ArgumentParser()
ap.add_argument("stage1")
ap.add_argument("ours")
ap.add_argument("patch")
ap.add_argument("task")
ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()
set_attention("fast")
dev, STEPS, SAMPLES, ITERS = a.device, 6, 300, 30
win = D2.Windows(a.task, "val", num_frames=STEPS + 1)
act, prop = win.get(np.array([0]))
A, Pd = act.shape[2], prop.shape[2]
traj = torch.load(D2.traj_path(a.task, "train"))
pm, ps = traj["proprio_mean"].float(), traj["proprio_std"].float()
s1, _ = load_checkpoint(a.stage1, dev)
s1.eval()
K, d = s1.cfg.num_registers, s1.cfg.code_dim
g = int(round(K ** 0.5))


def make(path, tokens, dim, stage1, cost="code"):
    ck = torch.load(path, map_location="cpu")
    wm = build_world_model(tokens, dim, A, Pd, dev)
    wm.predictor.load_state_dict(ck["predictor"])
    wm.proprio_encoder.load_state_dict(ck["proprio_encoder"])
    wm.eval()
    return CompressedWM(wm, A, None, None, stage1, pm, ps, ctxt_window=2, cost=cost)


def count(fn):
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops()


def unroll_fn(cwm, vis, n):
    pc = prop[:1, :1].to(dev).repeat(n, 1, 1)
    acts = act[:1, :STEPS].to(dev).repeat(n, 1, 1)

    def f():
        with torch.no_grad():
            td = TensorDict({"visual": vis, "proprio": cwm.encode_proprio(pc)}, device=dev)
            return cwm.unroll(td, acts.transpose(0, 1).contiguous())["visual"]
    return f


ours, patch = make(a.ours, K, d, s1), make(a.patch, 256, 384, None)
ours_f = make(a.ours, K, d, s1, cost="features")       # decoded-feature cost, as cwm.plan.wm runs it
n = 1
f_ours = count(unroll_fn(ours, torch.randn(n, 1, 1, g, g, d, device=dev), n))
f_patch = count(unroll_fn(patch, torch.randn(n, 1, 1, 16, 16, 384, device=dev), n))
f_ours_f = count(unroll_fn(ours_f, torch.randn(n, 1, 1, 16, 16, 384, device=dev), n))
with torch.no_grad():
    f_dec = count(lambda: s1.decode(torch.randn(1, K, d, device=dev)))
    f_enc = count(lambda: s1.encode(torch.randn(1, 256, 384, device=dev)))
dino = D.official_encoder(dev)
with torch.no_grad():
    f_dino = count(lambda: dino(torch.randn(1, 3, 224, 224, device=dev)))
per = SAMPLES * ITERS
rows = {
    "JEPA-WM (patch)": (f_patch * per + 2 * f_dino, f_patch),
    "ours, code cost": (f_ours * per + 2 * (f_dino + f_enc), f_ours),
    "ours, decoded cost": (f_ours_f * per + 2 * f_dino, f_ours_f),
    "  (decode only)": ((f_ours + f_dec) * per + 2 * (f_dino + f_enc), f_ours + f_dec),
}
npar = lambda m: sum(p.numel() for p in m.parameters())
print(f"\n{a.task}: one candidate = {STEPS}-step unroll from 1 context frame; one decision = {SAMPLES} x {ITERS} "
      f"candidates + 2 encodings (observation, goal)")
print(f"predictor parameters: ours {npar(ours.model.predictor) / 1e6:.2f} M, patch {npar(patch.model.predictor) / 1e6:.2f} M;"
      f" Stage 1 decoder pass {f_dec / 1e9:.2f} GFLOP, encoder pass {f_enc / 1e9:.2f} GFLOP, DINOv2 frame "
      f"{f_dino / 1e9:.2f} GFLOP")
for name, (tot, cand) in rows.items():
    print(f"{name:20s}: {cand / 1e9:8.2f} GFLOP per candidate, {tot / 1e12:8.1f} TFLOP per decision "
          f"({rows['JEPA-WM (patch)'][0] / tot:.1f}x less than patch)")
for name, cwm, vis in (("ours", ours, (SAMPLES, 1, 1, g, g, d)), ("patch", patch, (SAMPLES, 1, 1, 16, 16, 384))):
    torch.cuda.reset_peak_memory_stats(dev)
    base = torch.cuda.memory_allocated(dev)
    unroll_fn(cwm, torch.randn(*vis, device=dev), SAMPLES)()
    torch.cuda.synchronize(dev)
    print(f"peak extra GPU memory, one {SAMPLES}-candidate unroll, {name}: "
          f"{(torch.cuda.max_memory_allocated(dev) - base) / 2 ** 30:.2f} GiB")
print("FLOPS_DONE")
