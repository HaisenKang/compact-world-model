"""Checks of a Stage 1 model that need no Stage 2: validation reconstruction error, a linear state probe (ridge
regression to the simulator state) and cost quality (rank correlation of representation distance with state distance
over frame pairs from one validation episode). Model-free references: "mean" (the mean patch feature) and, for cost
quality, "patches" (all 256 patches).

    python -m cwm.stage1.evaluate --ckpt RUN/best.pt --task point_maze
"""
import argparse
import json
import math
import os

import numpy as np
import torch

from cwm.stage1 import data as D
from cwm.stage1.model import load_checkpoint

@torch.no_grad()
def recon_error(model, cache, device, floor=0.5, batch=512, limit=8192):
    """Reconstruction loss terms averaged over at most `limit` evenly spaced frames of the cache."""
    was_training = model.training
    model.eval()
    rows = np.arange(len(cache))
    if len(rows) > limit:
        rows = rows[np.linspace(0, len(rows) - 1, limit).astype(int)]
    tot, n = {}, 0
    for i in range(0, len(rows), batch):
        f = cache.get(rows[i: i + batch]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rec, tgt, _ = model(f)
        out = model.loss(rec, tgt, floor)
        for key, v in out.items():
            tot[key] = tot.get(key, 0.0) + float(v) * f.shape[0]
        n += f.shape[0]
    model.train(was_training)
    return {key: v / n for key, v in tot.items()}


def standardized(cache, rows, stats, device):
    return (cache.get(rows).to(device).float() - stats["mean"].to(device)) / stats["std"].to(device)


@torch.no_grad()
def represent(kinds, cache, rows, stats, device, k, model=None, batch=1024):
    """Rows -> {kind: [n, D] float32 on CPU}."""
    out = {kind: [] for kind in kinds}
    for i in range(0, len(rows), batch):
        tgt = standardized(cache, rows[i: i + batch], stats, device)
        for kind in kinds:
            if kind == "code":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    v = model.compressor(tgt).flatten(1).float()
            else:
                v = tgt.mean(1)
            out[kind].append(v.cpu())
    return {kind: torch.cat(v) for kind, v in out.items()}


def ridge_predict(x_fit, y_fit, x_tests, device, lams=(0.1, 1.0, 10.0, 100.0, 1000.0), chunk=4096):
    """Ridge regression solved from Gram matrices; the penalty is chosen on a held-out fifth of
    the fitting set. Returns predictions for every tensor in x_tests and the chosen penalty."""
    mu, sd = x_fit.mean(0), x_fit.std(0).clamp_min(1e-6)
    ym = y_fit.mean(0)
    d, n, n_a = x_fit.shape[1], x_fit.shape[0], int(0.8 * x_fit.shape[0])

    def gram(lo, hi):
        g = torch.zeros(d, d, dtype=torch.float64, device=device)
        r = torch.zeros(d, y_fit.shape[1], dtype=torch.float64, device=device)
        for i in range(lo, hi, chunk):
            a = ((x_fit[i: min(i + chunk, hi)] - mu) / sd).to(device).double()
            g += a.T @ a
            r += a.T @ (y_fit[i: min(i + chunk, hi)] - ym).to(device).double()
        return g, r

    def solve(g, r, lam, count):
        a = g.clone()
        a.diagonal().add_(lam * count / 1000.0)
        return torch.linalg.solve(a, r)

    g1, r1 = gram(0, n_a)
    g2, r2 = gram(n_a, n)
    best_lam, best_err = None, float("inf")
    for lam in lams:
        w = solve(g1, r1, lam, n_a)
        err = float((w * (g2 @ w)).sum() - 2 * (w * r2).sum())   # held-out squared error up to a constant
        if err < best_err:
            best_lam, best_err = lam, err
    g1 += g2
    r1 += r2
    del g2
    w = solve(g1, r1, best_lam, n)
    preds = []
    for x in x_tests:
        p = [(((x[i: i + chunk] - mu) / sd).to(device).double() @ w).float().cpu() for i in range(0, len(x), chunk)]
        preds.append(torch.cat(p) + ym)
    del g1, w
    torch.cuda.empty_cache()
    return preds, best_lam


def probe_targets(task, state):
    if task == "pusht":       # agent x, y; block x, y; block angle; agent vx, vy
        return torch.cat([state[:, :4], torch.sin(state[:, 4:5]), torch.cos(state[:, 4:5])], dim=1)
    if task == "point_maze":  # x, y, vx, vy
        return state[:, :4]
    return state[:, :2]       # wall: x, y


def probe_metrics(task, pred, state):
    if task == "pusht":
        agent = (pred[:, :2] - state[:, :2]).norm(dim=1)
        block = (pred[:, 2:4] - state[:, 2:4]).norm(dim=1)
        joint = (pred[:, :4] - state[:, :4]).norm(dim=1)
        ang = torch.atan2(pred[:, 4], pred[:, 5]) - state[:, 4]
        ang = torch.atan2(torch.sin(ang), torch.cos(ang)).abs()
        return {
            "agent_pos_err_px": float(agent.mean()),
            "block_pos_err_px": float(block.mean()),
            "block_angle_err_deg": float(ang.mean() * 180 / math.pi),
            "within_success_rule": float(((joint < 20) & (ang < math.pi / 9)).float().mean()),
        }
    pos = (pred[:, :2] - state[:, :2]).norm(dim=1)
    if task == "point_maze":
        return {"pos_err": float(pos.mean()), "vel_err": float((pred[:, 2:4] - state[:, 2:4]).norm(dim=1).mean()),
                "within_success_radius": float((pos < 0.5).float().mean())}
    return {"pos_err": float(pos.mean()), "within_success_radius": float((pos < 4.5).float().mean())}


def state_distance(task, s1, s2):
    if task == "pusht":
        return (s1[:, :4] - s2[:, :4]).norm(dim=1)
    return (s1[:, :2] - s2[:, :2]).norm(dim=1)


def state_distances(task, s1, s2):
    """Several definitions of distance in simulator state. For PushT, "success" is the distance in
    units of the success tolerances: sqrt((position / 20 px)^2 + (angle / 20 deg)^2)."""
    if task == "pusht":
        pos = (s1[:, :4] - s2[:, :4]).norm(dim=1)
        ang = s1[:, 4] - s2[:, 4]
        ang = torch.atan2(torch.sin(ang), torch.cos(ang)).abs()
        return {"position": pos, "pusher": (s1[:, :2] - s2[:, :2]).norm(dim=1),
                "block": (s1[:, 2:4] - s2[:, 2:4]).norm(dim=1), "angle": ang,
                "success": ((pos / 20.0) ** 2 + (ang / (math.pi / 9)) ** 2).sqrt()}
    return {"position": (s1[:, :2] - s2[:, :2]).norm(dim=1)}


@torch.no_grad()
def code_cost_quality(model, cache, task, device, r1, r2, batch=512):
    """Rank correlation of code distance with each state distance, over the given pairs of rows."""
    was_training = model.training
    model.eval()
    d = []
    for i in range(0, len(r1), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z1 = model.encode(cache.get(r1[i: i + batch]).to(device))
            z2 = model.encode(cache.get(r2[i: i + batch]).to(device))
        d.append((z1 - z2).flatten(1).float().norm(dim=1).cpu())
    model.train(was_training)
    d = torch.cat(d)
    return {name: spearman(d, sd) for name, sd in state_distances(task, cache.state[r1], cache.state[r2]).items()}


def spearman(a, b):
    """Spearman rank correlation of two 1-D tensors (no tie correction)."""
    ra, rb = a.argsort().argsort().double(), b.argsort().argsort().double()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()).clamp_min(1e-12))


def episode_pairs(cache, n_pairs, max_gap=30, seed=0):
    """Pairs of rows from the same episode, 1 to max_gap steps apart."""
    rng = np.random.default_rng(seed)
    spans = [(s, length) for s, length in zip(cache.index["starts"], cache.index["lens"]) if length > 1]
    r1, r2 = [], []
    while len(r1) < n_pairs:
        s, length = spans[rng.integers(len(spans))]
        t1 = int(rng.integers(length))
        gap = int(rng.integers(1, max_gap + 1))
        t2 = t1 + gap if t1 + gap < length else t1 - gap
        if t2 < 0:
            continue
        r1.append(s + t1)
        r2.append(s + t2)
    return np.array(r1), np.array(r2)


def probe_rows(train, val, n_fit=30000, n_held=20000, n_val=20000, seed=0):
    """Probe rows: fitting and held-out training frames, and at most n_val validation frames."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(train), size=min(n_fit + n_held, len(train)), replace=False)
    fit, held = np.sort(pick[:n_fit]), np.sort(pick[n_fit:])
    val_rows = np.arange(len(val))
    if len(val_rows) > n_val:
        val_rows = np.sort(rng.choice(val_rows, size=n_val, replace=False))
    return fit, held, val_rows


@torch.no_grad()
def evaluate_kinds(kinds, task, stats, device, k, model=None, n_pairs=4000):
    """Probe and cost-quality numbers for the given representation kinds."""
    train, val = D.FeatureCache(task, "train"), D.FeatureCache(task, "val")
    fit, held, val_rows = probe_rows(train, val)
    probe_kinds = [kd for kd in kinds if kd != "patches"]
    x_fit = represent(probe_kinds, train, fit, stats, device, k, model)
    x_held = represent(probe_kinds, train, held, stats, device, k, model)
    x_val = represent(probe_kinds, val, val_rows, stats, device, k, model)
    y_fit = probe_targets(task, train.state[fit])
    res = {"probe_val": {}, "probe_train_frames": {}, "cost_quality_spearman": {}}
    for kind in probe_kinds:
        (p_val, p_held), lam = ridge_predict(x_fit[kind], y_fit, [x_val[kind], x_held[kind]], device)
        res["probe_val"][kind] = dict(dims=int(x_fit[kind].shape[1]), ridge=lam,
                                      **probe_metrics(task, p_val, val.state[val_rows]))
        res["probe_train_frames"][kind] = probe_metrics(task, p_held, train.state[held])
    r1, r2 = episode_pairs(val, n_pairs)
    dist = {kind: [] for kind in kinds}
    for i in range(0, n_pairs, 512):
        t1 = standardized(val, r1[i: i + 512], stats, device)
        t2 = standardized(val, r2[i: i + 512], stats, device)
        for kind in kinds:
            if kind == "code":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    a, b = model.compressor(t1).flatten(1), model.compressor(t2).flatten(1)
            elif kind == "mean":
                a, b = t1.mean(1), t2.mean(1)
            else:
                a, b = t1.flatten(1), t2.flatten(1)
            dist[kind].append((a.float() - b.float()).norm(dim=1).cpu())
    ds = state_distance(task, val.state[r1], val.state[r2])
    for kind in kinds:
        res["cost_quality_spearman"][kind] = spearman(torch.cat(dist[kind]), ds)
    res["frames"] = dict(probe_fit=int(len(fit)), probe_train_frames=int(len(held)), probe_val=int(len(val_rows)),
                         cost_pairs=int(n_pairs))
    return res


def reference_evaluation(task, device, k):
    """Numbers of the model-free references; computed once per task and token count."""
    stats = torch.load(D.stats_path(task))
    res = evaluate_kinds(["mean", "patches"], task, stats, device, k)
    json.dump(res, open(D.reference_path(task, k), "w"), indent=2)
    return res


def full_evaluation(model, task, device):
    """Reconstruction, probes and cost quality of a model, with the reference numbers when they exist."""
    model.eval()
    k = model.cfg.num_registers
    stats = {"mean": model.feat_mean, "std": model.feat_std}
    res = {"task": task, "registers": k, "code_dim": model.cfg.code_dim,
           "recon_val": recon_error(model, D.FeatureCache(task, "val"), device)}
    res.update(evaluate_kinds(["code"], task, stats, device, k, model))
    if os.path.exists(D.reference_path(task, k)):
        ref = json.load(open(D.reference_path(task, k)))
        for key in ("probe_val", "probe_train_frames", "cost_quality_spearman"):
            res[key].update(ref[key])
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    model, _ = load_checkpoint(a.ckpt, a.device)
    res = full_evaluation(model, a.task, a.device)
    print(json.dumps(res, indent=2))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=2)
