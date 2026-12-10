"""Correctness checks for Stage 1. Each prints PASS or FAIL with the numbers it measured.

    python -m cwm.stage1.tests model                 # no data needed
    python -m cwm.stage1.tests data --task pusht     # official transform and split
    python -m cwm.stage1.tests overfit --task pusht  # can it overfit 64 real frames?
    python -m cwm.stage1.tests cache --task pusht    # cached features == recomputed features
"""
import argparse
import sys

import numpy as np
import torch

from cwm.stage1 import data as D
from cwm.stage1.model import Stage1AE, Stage1Config, count_parameters, expected_parameters

FAILED = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        FAILED.append(name)


def test_model(device):
    torch.manual_seed(0)
    for k, d in ((4, 16), (16, 16), (64, 16), (64, 64)):
        cfg = Stage1Config(num_registers=k, code_dim=d)
        m = Stage1AE(cfg).to(device)
        exp = expected_parameters(cfg)
        nc, nd = count_parameters(m.compressor), count_parameters(m.decoder)
        check(f"parameter count K={k} d={d}", nc == exp["compressor"] and nd == exp["decoder"],
              f"compressor {nc:,} (expected {exp['compressor']:,}), decoder {nd:,} (expected {exp['decoder']:,})")
    cfg = Stage1Config()
    m = Stage1AE(cfg).to(device)
    k, d = cfg.num_registers, cfg.code_dim
    x = torch.randn(5, 256, 384, device=device)
    m.eval()
    rec, tgt, z = m(x)
    check("shapes", rec.shape == (5, 256, 384) and tgt.shape == (5, 256, 384) and z.shape == (5, k, d),
          f"recon {tuple(rec.shape)}, code {tuple(z.shape)}")
    rms = z.pow(2).mean(-1).sqrt()
    check("every code token has unit root-mean-square", float((rms - 1).abs().max()) < 1e-3,
          f"max |rms-1| {float((rms - 1).abs().max()):.2e}")
    rec2, _, z2 = m(x)
    check("deterministic in eval mode", torch.equal(rec, rec2) and torch.equal(z, z2))
    m.train()
    r_a, _, _ = m(x, noise_std=0.1)
    r_b, _, _ = m(x, noise_std=0.1)
    check("noise is applied in training mode only", not torch.equal(r_a, r_b))
    # The decoder must see the input only through the code.
    m.eval()
    x2 = x.clone()
    x2[1:] = torch.randn_like(x2[1:])
    rec3, _, _ = m(x2)
    check("no leakage across the batch", torch.allclose(rec[0], rec3[0], atol=1e-5),
          f"max diff {float((rec[0] - rec3[0]).abs().max()):.2e}")
    check("decoder depends on the code alone", torch.allclose(m.decode(z), rec, atol=1e-5))
    xg = x.clone().requires_grad_(True)
    m.decode(m.encode(xg).detach()).sum().backward()
    check("no gradient path around the code", xg.grad is None)
    m.zero_grad()
    xg2 = x.clone().requires_grad_(True)
    m.decode(m.encode(xg2)).sum().backward()
    check("gradient reaches the input through the code", xg2.grad is not None and float(xg2.grad.abs().sum()) > 0)
    m.zero_grad()
    # Loss weights: mean 1 per frame, never below the floor.
    m.set_stats(torch.zeros(384, device=device), torch.ones(384, device=device), torch.randn(256, 384, device=device) * 0.1)
    w = m.patch_weights(x, floor=0.5)
    check("loss weights average to 1 and respect the floor",
          float((w.mean(1) - 1).abs().max()) < 1e-4 and float(w.min()) >= 0.5,
          f"mean {float(w.mean()):.4f}, min {float(w.min()):.3f}, max {float(w.max()):.3f}")
    perm = torch.randperm(256, device=device)
    m.set_stats(torch.zeros(384, device=device), torch.ones(384, device=device), torch.zeros(256, 384, device=device))
    with torch.no_grad():
        m.compressor.pos.normal_(std=1.0)   # make the position embedding matter at initialization
        diff = float((m.encode(x) - m.encode(x[:, perm])).abs().max())
    check("code depends on patch positions", diff > 1e-2, f"max change after shuffling patches {diff:.3f}")


def test_data(task):
    raw = D.build_datasets(task, transform=None)
    tr = D.build_datasets(task, transform=D.official_transform())
    ds_raw, eps = raw["val"]
    ds_tr = tr["val"][0]
    e = eps[0]
    frames = [0, 5, 10]
    a = ds_tr.get_frames(e, frames)[0]["visual"]
    b = ds_tr.get_frames(e, frames)[0]["visual"]
    r = ds_raw.get_frames(e, frames)[0]["visual"].float()
    check(f"{task}: official transform is deterministic", torch.equal(a, b), f"shape {tuple(a.shape)}")
    mean = torch.tensor(D.DATA_AUG["normalize"][0]).view(1, 3, 1, 1)
    std = torch.tensor(D.DATA_AUG["normalize"][1]).view(1, 3, 1, 1)
    manual = (r - mean) / std
    ok = a.shape == manual.shape and float((a - manual).abs().max()) < 1e-4
    check(f"{task}: official transform == ImageNet normalization only", ok,
          f"raw range [{float(r.min()):.3f}, {float(r.max()):.3f}], max diff "
          f"{float((a - manual).abs().max()) if a.shape == manual.shape else 'shape mismatch ' + str(tuple(r.shape))}")
    n_tr, n_val = len(raw["train"][1]), len(raw["val"][1])
    if task == "pusht":
        check("pusht: official folders", (n_tr, n_val) == (18685, 21), f"train {n_tr}, val {n_val}")
    else:
        import logging

        logging.disable(logging.INFO)   # the official split function logs every episode id
        from app.plan_common.datasets.traj_dset import split_traj_datasets

        tr_set, val_set = split_traj_datasets(raw["train"][0], train_fraction=D.SPLIT_RATIO, random_seed=D.DATA_SEED)
        logging.disable(logging.NOTSET)
        ok = sorted(tr_set.indices) == raw["train"][1] and sorted(val_set.indices) == raw["val"][1]
        check(f"{task}: our split == official split_traj_datasets(seed 234, 0.9)", ok, f"train {n_tr}, val {n_val}")
    check(f"{task}: train and validation episodes are disjoint",
          task == "pusht" or not set(raw["train"][1]) & set(raw["val"][1]))


def real_features(task, device, n_frames=64):
    D.strict_float32()
    tr = D.build_datasets(task, transform=D.official_transform())
    ds, eps = tr["train"]
    enc = D.official_encoder(device)
    out = []
    for e in eps[:8]:
        vis = ds.get_frames(e, list(range(0, 40, 5)))[0]["visual"]
        with torch.no_grad():
            out.append(enc(vis.to(device)))
    return torch.cat(out)[:n_frames]


def test_overfit(task, device):
    torch.manual_seed(0)
    f = real_features(task, device)
    m = Stage1AE(Stage1Config()).to(device).train()
    mean, std = f.mean((0, 1)), f.std((0, 1)).clamp_min(1e-6)
    m.set_stats(mean, std, ((f - mean) / std).mean(0))
    opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=0.0)
    first = None
    for step in range(800):
        rec, tgt, _ = m(f, noise_std=0.0)
        out = m.loss(rec, tgt)
        opt.zero_grad()
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        first = first if first is not None else float(out["mse_all"])
    last = float(out["mse_all"])
    check(f"{task}: overfits 64 real frames through the {m.cfg.num_registers} x {m.cfg.code_dim} code",
          last < 0.2 * first,
          f"reconstruction error {first:.4f} -> {last:.4f} in 800 steps (features {tuple(f.shape)})")


def test_cache(task, device):
    D.strict_float32()
    tr = D.build_datasets(task, transform=D.official_transform())
    enc = D.official_encoder(device)
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        cache = D.FeatureCache(task, split)
        ds = tr[split][0]
        rows = np.sort(rng.choice(len(cache), size=8, replace=False))
        worst, scale, states_ok = 0.0, 0.0, True
        for r in rows:
            e, t = int(cache.episode[r]), int(cache.t[r])
            vis = ds.get_frames(e, [t])[0]["visual"]          # one frame alone, not the episode batch
            with torch.no_grad():
                ref = enc(vis.to(device))[0].float().cpu()
            got = cache.get([r])[0].float()
            worst = max(worst, float((ref - got).abs().max()))
            scale = max(scale, float(ref.abs().max()))
            states_ok = states_ok and torch.allclose(cache.stored_state[r], ds.states[e, t].float())
        check(f"{task} {split}: cached features == features recomputed one frame at a time", worst < 0.02,
              f"max abs diff {worst:.4f} (float16 rounding allows 0.008; feature range about {scale:.1f}), "
              f"{len(cache)} rows")
        check(f"{task} {split}: stored state matches the dataset", states_ok)
        # every shard wrote its rows: sample 2000 rows across the file and look for empty ones
        probe = np.linspace(0, len(cache) - 1, 2000).astype(int)
        empty = int((np.abs(cache.feats[probe].astype(np.float32)).mean(axis=(1, 2)) == 0).sum())
        check(f"{task} {split}: no empty rows", empty == 0, f"{empty} empty of {len(probe)} sampled rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["model", "data", "overfit", "cache"])
    ap.add_argument("--task", default="point_maze")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    if a.what == "model":
        test_model(a.device)
    elif a.what == "data":
        test_data(a.task)
    elif a.what == "overfit":
        test_overfit(a.task, a.device)
    else:
        test_cache(a.task, a.device)
    print("ALL PASS" if not FAILED else f"FAILED: {FAILED}", flush=True)
    sys.exit(1 if FAILED else 0)
