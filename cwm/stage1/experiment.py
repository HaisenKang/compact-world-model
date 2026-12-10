"""Stage 1 fine-tuning from a reconstruction-trained compressor.

B0: reconstruction only (ablation). A2: reconstruction + distance matching (ours): log squared distances between
codes match those between DINOv2 features, up to one scale, over the frames of a batch. The matching term is weighted
once, on the first batch, so that it equals --share x the reconstruction loss there.

    python -m cwm.stage1.experiment --task pusht --variant A2 --init RUN/step_10000.pt --name NAME
"""
import argparse
import json
import math
import os
import shutil
import time
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from cwm.stage1 import data as D
from cwm.stage1.evaluate import episode_pairs, evaluate_kinds, ridge_predict, spearman, state_distances
from cwm.stage1.model import load_checkpoint, normalize_code
from cwm.stage2 import data as D2

VARIANTS = ("B0", "A2")
FRAMES = [0, 1]                                    # frames t and t + 5 of each window
HOME = os.environ.get("CWM_HOME", ".")
SMOKE_DIAG = dict(n_win=128, n_fit=1024, n_test=256, probes=False)


# ----------------------------------------------------------------------------- model pieces
class Bottleneck(nn.Module):
    """Register states -> unit-RMS code; while training, the decoder reads it with fixed Gaussian noise added."""

    def __init__(self, noise, norm="rms"):
        super().__init__()
        self.noise = noise
        self.norm = norm                                   # the checkpoint's code_norm ("rms" or "rms_frame")

    def forward(self, model, h, sample):
        """h [B, K, dim] -> (code [B, K, d], code fed to the decoder)."""
        z = normalize_code(model.compressor.out_proj(h).float(), self.norm)
        return z, (z + self.noise * torch.randn_like(z) if sample and self.noise > 0 else z)


def sq_dists(x):
    """Pairwise mean squared distances [n, n] (no square root, so gradients are safe at zero)."""
    n2 = x.pow(2).sum(1)
    return (n2[:, None] + n2[None, :] - 2.0 * x @ x.T).clamp_min(0.0) / x.shape[1]


def distance_matching(zf, xf, within, cross):
    """Log squared distances between codes zf [n, D] match those between features xf [n, D'], up to one scale.
    within / cross: [n, n] masks of the frame pairs from the same window / from different windows."""
    dz = sq_dists(zf)
    with torch.no_grad():
        dx = sq_dists(xf)
    off = within | cross
    r = torch.log(dz + 1e-3 * dz[off].mean().detach()) - torch.log(dx + 1e-3 * dx[off].mean())
    r = r - r[off].mean()                                  # the free scale
    return 0.5 * r[within].pow(2).mean() + 0.5 * r[cross].pow(2).mean()


# ----------------------------------------------------------------------------- data
class Batches(torch.utils.data.Dataset):
    """Item = one batch of windows: float16 features [B, F, N, C] of the given frames of each window.
    The windows are visited in a random order fixed by the seed."""

    def __init__(self, win, feats, batch, frames, seed, n_batches):
        self.win, self.feats, self.batch, self.frames = win, feats, batch, list(frames)
        rng = np.random.default_rng(seed)
        reps = -(-n_batches * batch // len(win))
        self.order = np.concatenate([rng.permutation(len(win)) for _ in range(reps)])
        self.nb = n_batches

    def __len__(self):
        return self.nb

    def __getitem__(self, b):
        w = np.sort(self.order[b * self.batch: (b + 1) * self.batch])
        rows = self.win.rows(w)[:, self.frames]
        flat = rows.reshape(-1)
        srt = np.argsort(flat, kind="stable")
        x = np.empty((len(flat),) + self.feats.shape[1:], dtype=self.feats.dtype)
        x[srt] = self.feats[flat[srt]]
        return torch.from_numpy(x).view(len(w), len(self.frames), *self.feats.shape[1:])


# ----------------------------------------------------------------------------- diagnostics
def recon_stats(rec, tgt, pos_mean):
    """Mean reconstruction error over all patches and over the 10% most changed patches."""
    err = (rec - tgt).pow(2).mean(-1)
    dev = (tgt - pos_mean).pow(2).mean(-1)
    top = dev.topk(max(1, tgt.shape[1] // 10), dim=1).indices
    return float(err.mean()), float(err.gather(1, top).mean())


@torch.no_grad()
def diagnose(task, device, code_fn, recon_fn, stats, n_win=1024, n_fit=16384, n_test=4096, probes=True, seed=0):
    """Diagnostics of a code (diag.json). code_fn / recon_fn: standardized patches [n, 256, 384] float32 ->
    code [n, K, d] / reconstructed patches."""
    mean, std = stats["mean"].to(device).float(), stats["std"].to(device).float()
    pos_mean = stats["pos_mean"].to(device).float()

    def st(arr):
        return (torch.from_numpy(np.ascontiguousarray(arr)).to(device).float() - mean) / std

    fv, ft = D2.open_latents("patch", task, "val"), D2.open_latents("patch", task, "train")
    val_cache = D.FeatureCache(task, "val")
    res, rng = {}, np.random.default_rng(seed)

    # reconstruction on evenly spaced validation frames
    rows = np.linspace(0, len(val_cache) - 1, min(4096, len(val_cache))).astype(int)
    a_all, a_fg, n = 0.0, 0.0, 0
    for i in range(0, len(rows), 256):
        t = st(fv[rows[i: i + 256]])
        m_all, m_fg = recon_stats(recon_fn(t), t, pos_mean)
        a_all, a_fg, n = a_all + m_all * len(t), a_fg + m_fg * len(t), n + len(t)
    res["recon_mse_all"], res["recon_mse_changed"] = a_all / n, a_fg / n

    # change over 5 env steps relative to unrelated frames, in the code and in the features
    win = D2.Windows(task, "val", num_frames=2)
    w = np.sort(rng.choice(len(win), size=min(n_win, len(win)), replace=False))
    r = win.rows(w)
    ru = r[rng.permutation(len(r)), 0]
    jz, uz, jx, ux, codes0 = [], [], [], [], []
    for i in range(0, len(r), 256):
        t0, t1, tu = st(fv[r[i: i + 256, 0]]), st(fv[r[i: i + 256, 1]]), st(fv[ru[i: i + 256]])
        z0, z1, zu = (code_fn(t).flatten(1) for t in (t0, t1, tu))
        jz.append((z1 - z0).pow(2).mean(1).cpu()); uz.append((zu - z0).pow(2).mean(1).cpu())
        jx.append((t1 - t0).pow(2).mean((1, 2)).cpu()); ux.append((tu - t0).pow(2).mean((1, 2)).cpu())
        codes0.append(z0.cpu())
    jz, uz, jx, ux = (torch.cat(v) for v in (jz, uz, jx, ux))
    res["jump_code"], res["unrelated_code"] = float(jz.mean()), float(uz.mean())
    res["jump_code_rel"] = res["jump_code"] / res["unrelated_code"]
    res["jump_feat_rel"] = float(jx.mean() / ux.mean())
    res["jump_ratio_code_to_feat"] = res["jump_code_rel"] / res["jump_feat_rel"]
    res["jump_rank_corr_with_features"] = spearman(jz, jx)
    c0 = torch.cat(codes0)
    sd = c0.std(0)
    res["code_dim_std_min_median"] = [float(sd.min()), float(sd.median())]
    res["code_dims_nearly_constant"] = int((sd < 0.01 * sd.median()).sum())

    # rank correlation of code distance with state distance (the frame pairs of cwm.stage1.train)
    p1, p2 = episode_pairs(val_cache, 3000, seed=0)
    dz, dx = [], []
    for i in range(0, len(p1), 256):
        t1, t2 = st(fv[p1[i: i + 256]]), st(fv[p2[i: i + 256]])
        dz.append((code_fn(t1) - code_fn(t2)).flatten(1).norm(dim=1).cpu())
        dx.append((t1 - t2).flatten(1).norm(dim=1).cpu())
    dz, dx = torch.cat(dz), torch.cat(dx)
    sdist = state_distances(task, val_cache.state[p1], val_cache.state[p2])
    res["spearman_code"] = {k: spearman(dz, v) for k, v in sdist.items()}
    res["spearman_patches"] = {k: spearman(dx, v) for k, v in sdist.items()}

    # ridge regression of the code 5 env steps later from (code, actions, proprio)
    def windows_xy(split, feats, count):
        wn = D2.Windows(task, split, num_frames=2)
        ww = np.sort(rng.choice(len(wn), size=min(count, len(wn)), replace=False))
        rr = wn.rows(ww)
        act, pro = wn.get(ww)
        xs, ys, cs = [], [], []
        for i in range(0, len(ww), 512):
            z0 = code_fn(st(feats[rr[i: i + 512, 0]])).flatten(1).cpu()
            z1 = code_fn(st(feats[rr[i: i + 512, 1]])).flatten(1).cpu()
            xs.append(torch.cat([z0, act[i: i + 512, 0].float(), pro[i: i + 512, 0].float()], 1))
            ys.append(z1)
            cs.append(z0)
        return torch.cat(xs), torch.cat(ys), torch.cat(cs)

    x_fit, y_fit, _ = windows_xy("train", ft, n_fit)
    x_te, y_te, c_te = windows_xy("val", fv, n_test)
    (pred,), lam = ridge_predict(x_fit, y_fit, [x_te], device)
    mse = float((pred - y_te).pow(2).mean())
    res["predict_r2"] = 1.0 - mse / float((y_te - y_te.mean(0)).pow(2).mean())
    res["predict_err_over_copy"] = mse / float((c_te - y_te).pow(2).mean())
    res["predict_ridge"] = lam

    if probes:
        ev = evaluate_kinds(["code"], task, {"mean": stats["mean"], "std": stats["std"]}, device, 64,
                            SimpleNamespace(compressor=code_fn))
        res["probe_val"] = ev["probe_val"]["code"]
        res["probe_train_frames"] = ev["probe_train_frames"]["code"]
        res["cost_quality_4000_pairs"] = ev["cost_quality_spearman"]["code"]
    return res


# ----------------------------------------------------------------------------- training
def lr_at(step, base, warmup, total):
    """Linear warmup, then cosine decay to zero at `total`."""
    if step < warmup:
        return base * (step + 1) / warmup
    return base * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=D.TASKS)
    ap.add_argument("--variant", required=True, choices=VARIANTS,
                    help="B0: reconstruction only; A2: reconstruction + distance matching")
    ap.add_argument("--init", default=None, help="Stage 1 checkpoint to start from")
    ap.add_argument("--name", required=True, help="run name")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=128, help="windows per batch (two frames each)")
    ap.add_argument("--lr", type=float, default=3e-4, help="learning rate")
    ap.add_argument("--warmup", type=int, default=250, help="warmup steps")
    ap.add_argument("--wd", type=float, default=0.05, help="weight decay")
    ap.add_argument("--noise", type=float, default=0.1, help="std of the Gaussian noise on the code while training")
    ap.add_argument("--floor", type=float, default=0.5, help="smallest per-patch loss weight")
    ap.add_argument("--share", type=float, default=0.3,
                    help="weight of distance matching, as a share of the reconstruction loss on the first batch")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true", help="30 steps and a small diagnosis")
    a = ap.parse_args()
    if a.smoke:
        a.steps = 30
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run_dir = os.path.join(D.WORK, "runs", a.name)
    keep = os.path.join(HOME, "runs", a.name)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(keep, exist_ok=True)
    json.dump(vars(a), open(os.path.join(run_dir, "args.json"), "w"), indent=2)
    t_start = time.time()

    v, dev = a.variant, a.device
    model, ck = load_checkpoint(a.init, dev)
    model.train()
    k, d = model.cfg.num_registers, model.cfg.code_dim
    bn = Bottleneck(a.noise, norm=model.cfg.code_norm if model.cfg.code_norm in ("rms", "rms_frame") else "rms")
    nf = len(FRAMES)
    # the 4-frame windows of Stage 2 (frames 5 env steps apart), of which frames 0 and 1 are used
    win = D2.Windows(a.task, "train", num_frames=4)
    print(f"[run] {a.name}: task {a.task}, variant {v}, init {a.init} (step {ck.get('step')}), "
          f"{len(win)} windows, frames {FRAMES}", flush=True)

    decay = [p for n_, p in model.named_parameters() if p.ndim == 2 and n_.endswith("weight")]
    rest = [p for n_, p in model.named_parameters() if not (p.ndim == 2 and n_.endswith("weight"))]
    groups = [{"params": decay, "weight_decay": a.wd, "base": a.lr}, {"params": rest, "weight_decay": 0.0, "base": a.lr}]
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95))
    loader = torch.utils.data.DataLoader(
        Batches(win, D2.open_latents("patch", a.task, "train"), a.batch, FRAMES, a.seed, a.steps),
        batch_size=None, shuffle=False, num_workers=a.workers, pin_memory=True, prefetch_factor=4)
    # frame pairs of a batch: frame j of window i is row nf * i + j
    idx = torch.arange(nf * a.batch, device=dev)
    same = (idx[:, None] // nf) == (idx[None, :] // nf)
    within, cross = same & ~torch.eye(nf * a.batch, dtype=torch.bool, device=dev), ~same

    def terms(x):
        """Loss terms of one batch; x [B, F, N, C] float16 on the device."""
        b = x.shape[0]
        t = model.standardize(x.flatten(0, 1))                 # [B * F, N, C]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, zs = bn(model, model.compressor.hidden(t), sample=True)
            rec = model.decoder(zs)
        out = {"rec": model.loss(rec, t, a.floor)["loss"]}
        if v == "A2":
            out["aux"] = distance_matching(z.flatten(1), t.flatten(1), within[:nf * b, :nf * b],
                                           cross[:nf * b, :nf * b])
        return out

    lam, log = 0.0, open(os.path.join(run_dir, "log.jsonl"), "a")
    t0, last, acc = time.time(), time.time(), {}
    for step, x in enumerate(loader):
        x = x.to(dev, non_blocking=True)
        if step == 0:                                          # weight rule; B0 runs it too, so both see the same noise
            with torch.no_grad():
                out0 = terms(x)
                ref = float(out0["aux"]) if "aux" in out0 else None
                lam = a.share * float(out0["rec"]) / ref if ref else 0.0
            print(f"[weight] reconstruction {float(out0['rec']):.5g}; reference {ref}; weight {lam:.5g} "
                  f"(share {a.share})", flush=True)
        lr_scale = lr_at(step, 1.0, a.warmup, a.steps)
        for g in opt.param_groups:
            g["lr"] = g["base"] * lr_scale
        out = terms(x)
        loss = out["rec"] + lam * out.get("aux", 0.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        opt.step()
        for key, val in [("loss", loss), ("grad", grad)] + list(out.items()):
            acc[key] = acc.get(key, 0.0) + float(val)
        if (step + 1) % 100 == 0 or step + 1 == a.steps:
            cnt = 100 if (step + 1) % 100 == 0 else (step + 1) % 100
            rec_ = {key: val / cnt for key, val in acc.items()}
            rec_.update(step=step + 1, lr=a.lr * lr_scale, it_s=cnt / (time.time() - last),
                        minutes=(time.time() - t0) / 60)
            acc = {}
            if not math.isfinite(rec_["loss"]):
                raise RuntimeError(f"loss is not finite at step {step + 1}")
            log.write(json.dumps(rec_) + "\n")
            log.flush()
            if (step + 1) % 500 == 0 or step + 1 == a.steps:
                print(" ".join(f"{kk}={vv:.4g}" if isinstance(vv, float) else f"{kk}={vv}" for kk, vv in rec_.items()),
                      flush=True)
            last = time.time()
    train_min = (time.time() - t0) / 60
    del loader
    torch.save({"cfg": asdict(model.cfg), "model": model.state_dict(), "variant": v, "weight": lam,
                "share": a.share, "step": a.steps, "init": a.init}, os.path.join(run_dir, "last.pt"))

    model.eval()

    @torch.no_grad()
    def code_fn(t):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, _ = bn(model, model.compressor.hidden(t.float()), sample=False)
        return z.float()

    @torch.no_grad()
    def recon_fn(t):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model.decoder(code_fn(t)).float()

    stats = {"mean": model.feat_mean, "std": model.feat_std, "pos_mean": model.pos_mean}
    res = diagnose(a.task, dev, code_fn, recon_fn, stats, **(SMOKE_DIAG if a.smoke else {}))
    res.update(variant=v, task=a.task, name=a.name, init=a.init, steps=a.steps, weight=lam, share=a.share,
               code_shape=[k, d], train_minutes=train_min, total_minutes=(time.time() - t_start) / 60)
    shutil.copy(os.path.join(run_dir, "last.pt"), keep)
    finish(res, run_dir, keep)


def finish(res, run_dir, keep):
    json.dump(res, open(os.path.join(run_dir, "diag.json"), "w"), indent=1)
    for name in ("diag.json", "log.jsonl", "args.json"):
        if os.path.exists(os.path.join(run_dir, name)):
            shutil.copy(os.path.join(run_dir, name), keep)
    print("[diag] " + json.dumps(res), flush=True)
    print("[saved] " + keep, flush=True)


if __name__ == "__main__":
    main()
