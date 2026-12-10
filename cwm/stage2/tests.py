"""Checks of Stage 2 on one GPU.

    python -m cwm.stage2.tests windows --task wall     windows equal those of the official slicer
    python -m cwm.stage2.tests model                   both layouts: shapes, causality, loss = written-out formula
    python -m cwm.stage2.tests fast                    fast attention and compile against the official computation
    python -m cwm.stage2.tests overfit --task wall     a few hundred steps on one batch
    python -m cwm.stage2.tests bench --tokens 64 --dim 16 --batch 256    speed of each attention variant
"""
import argparse
import time

import numpy as np
import torch

from cwm.stage1 import data as D
from cwm.stage2 import data as D2
from cwm.stage2.model import (build_world_model, count_parameters, open_loop_error, set_attention, to_grid,
                              training_loss)


def test_windows(task):
    """Our windows against the official TrajSlicerDataset on the official split."""
    from app.plan_common.datasets.traj_dset import TrajSlicerDataset, TrajSubset

    splits = D.build_datasets(task, transform=None)
    for split, (ds, eps) in splits.items():
        win = D2.Windows(task, split)
        index = torch.load(D.index_path(task, split))
        sub = ds if task == "pusht" else TrajSubset(ds, list(eps))
        official = TrajSlicerDataset(sub, D2.NUM_FRAMES, D2.FRAMESKIP, 1, generator=torch.Generator().manual_seed(0))
        assert len(official) == len(win), (len(official), len(win))
        assert official.action_dim == win.action_dim and official.proprio_dim == win.proprio_dim
        # map every official slice (episode position i, start) to our window id
        offset = np.concatenate([[0], np.cumsum([max(0, n - D2.NUM_FRAMES * D2.FRAMESKIP + 1) for n in index["lens"]])])
        wall_fixed = task == "wall" and win.meta["proprio_source"] != "dataset"
        worst_a, worst_p, worst_s = 0.0, 0.0, 0.0
        for j in np.random.default_rng(0).choice(len(official), size=6, replace=False):
            i, start, end = official.slices[j]
            obs, act, state, _ = official[j]
            w = offset[i] + start
            a, p = win.get([w])
            rows = win.rows([w])[0]
            assert index["episode"][rows[0]] == eps[i] and index["t"][rows[0]] == start
            worst_a = max(worst_a, float((a[0] - act).abs().max()))
            worst_s = max(worst_s, float((win.state[rows] - state).abs().max()))
            if not wall_fixed:
                worst_p = max(worst_p, float((p[0] - obs["proprio"]).abs().max()))
        print(f"[windows] {task} {split}: {len(win)} windows = official; action dim {win.action_dim}, "
              f"proprio dim {win.proprio_dim}; largest difference on 6 windows: actions {worst_a:.2e}, "
              f"states {worst_s:.2e}, proprio {'(Wall: measured positions, not compared)' if wall_fixed else f'{worst_p:.2e}'}")
        assert worst_a < 1e-6 and worst_s < 1e-6 and worst_p < 1e-6
    print("[windows] ok")


def test_model(device):
    for kind in ("official", "fast"):
        set_attention(kind)
        print(f"[model] attention: {kind}")
        _test_model(device)
    print("[model] ok")


def _test_model(device):
    torch.manual_seed(0)
    for tokens, dim in ((64, 16), (256, 384)):
        wm = build_world_model(tokens, dim, action_dim=10, proprio_dim=4, device=device)
        grid = int(tokens ** 0.5)
        n_pred, n_prop = count_parameters(wm)
        b, f = 3, 4
        video = to_grid(torch.randn(b, f, tokens, dim, device=device), grid)
        act, prop = torch.randn(b, f, 10, device=device), torch.randn(b, f, 4, device=device)
        pe, ae = wm.encode_proprio(prop), wm.encode_act(act)
        pv, _, pp = wm.forward_pred(video, ae, pe)
        assert pv.shape == video.shape and pp.shape == (b, f, tokens, 16), (pv.shape, pp.shape)
        # causality: changing frame 3 (and its action) must not change the outputs at frames 0..2
        video2, act2 = video.clone(), act.clone()
        video2[:, 3] += 1.0
        act2[:, 3] += 1.0
        pv2, _, _ = wm.forward_pred(video2, wm.encode_act(act2), pe)
        leak = float((pv2[:, :3] - pv[:, :3]).abs().max())
        moved = float((pv2[:, 3] - pv[:, 3]).abs().max())
        # the action at frame t must change the prediction made at frame t
        act3 = act.clone()
        act3[:, 1] += 1.0
        pv3, _, _ = wm.forward_pred(video, wm.encode_act(act3), pe)
        act_effect = float((pv3[:, 1] - pv[:, 1]).abs().max())
        before = float((pv3[:, 0] - pv[:, 0]).abs().max())
        # loss: official value against the formula written by hand
        out = training_loss(wm, video, act, prop, prefix=0)
        hand_v = ((pv[:, :-1] - video[:, 1:]) ** 2).mean()
        hand_p = ((pp[:, :-1] - pe[:, 1:]) ** 2).mean()
        assert abs(float(out["tf_visual"]) - float(hand_v)) < 1e-5 * max(1.0, float(hand_v))
        assert abs(float(out["tf_proprio"]) - float(hand_p)) < 1e-5 * max(1.0, float(hand_p))
        hand_total = (hand_v + hand_p) / 3 + (out["roll_visual"] + out["roll_proprio"]) / 2
        assert abs(float(out["loss"]) - float(hand_total)) < 1e-4 * max(1.0, float(hand_total)), (out["loss"], hand_total)
        e, c = open_loop_error(wm, to_grid(torch.randn(b, 8, tokens, dim, device=device), grid),
                               torch.randn(b, 8, 10, device=device), torch.randn(b, 8, 4, device=device))
        assert e.shape == (6,) and c.shape == (6,)
        print(f"[model] {tokens} x {dim}: predictor {n_pred:,} params, proprio encoder {n_prop:,}; "
              f"future leak {leak:.1e} (frame 3 itself moved {moved:.2f}); action at frame 1 changes its "
              f"prediction by {act_effect:.3f}, earlier frame by {before:.1e}; loss matches the formula")
        assert leak < 1e-4 and moved > 1e-3 and act_effect > 1e-4 and before < 1e-4


def _run(wm, video, act, prop, bf16):
    """Prediction, training loss, and the gradient of the loss for every parameter."""
    params = [p for p in wm.parameters() if p.requires_grad]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        pv, _, _ = wm.forward_pred(video, wm.encode_act(act), wm.encode_proprio(prop))
        loss = training_loss(wm, video, act, prop, prefix=0)["loss"]
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    g = torch.cat([(torch.zeros_like(p) if x is None else x).float().flatten() for p, x in zip(params, grads)])
    return pv.float().detach(), float(loss), g


def test_fast(device):
    """Fast attention, with and without torch.compile, against the official computation in float32 (same weights and
    input). In bfloat16 they must stay as close to that reference as the official computation in bfloat16."""
    def rel(a, b):
        return float((a - b).norm() / b.norm())

    for tokens, dim in ((64, 16), (256, 384)):
        torch.manual_seed(0)
        set_attention("official")
        wm = build_world_model(tokens, dim, 10, 4, device)
        g = torch.Generator(device=device).manual_seed(1)
        video = to_grid(torch.randn(4, 4, tokens, dim, device=device, generator=g), int(tokens ** 0.5))
        act = torch.randn(4, 4, 10, device=device, generator=g)
        prop = torch.randn(4, 4, 4, device=device, generator=g)
        res = {"official fp32": _run(wm, video, act, prop, False), "official bf16": _run(wm, video, act, prop, True)}
        set_attention("fast")
        res["fast fp32"] = _run(wm, video, act, prop, False)
        res["fast bf16"] = _run(wm, video, act, prop, True)
        wm.predictor.compile()
        res["fast+compile fp32"] = _run(wm, video, act, prop, False)
        res["fast+compile bf16"] = _run(wm, video, act, prop, True)
        ref = res["official fp32"]
        err = {k: (rel(o, ref[0]), rel(gr, ref[2])) for k, (o, _, gr) in res.items() if k != "official fp32"}
        for k, (eo, eg) in err.items():
            print(f"[fast] {tokens:3d} x {dim:3d}  {k:18s} output error {eo:.1e}  gradient error {eg:.1e}  "
                  f"loss {res[k][1]:.6f} (float32 official {ref[1]:.6f})", flush=True)
        assert err["fast fp32"][0] < 1e-5 and err["fast fp32"][1] < 1e-4
        assert err["fast+compile fp32"][0] < 1e-4 and err["fast+compile fp32"][1] < 1e-3
        for k in ("fast bf16", "fast+compile bf16"):
            assert err[k][0] < 1.5 * err["official bf16"][0] and err[k][1] < 1.5 * err["official bf16"][1], k
        del wm
        torch._dynamo.reset()
    set_attention("official")
    print("[fast] ok")


def test_overfit(task, device, latent, codes, batch, steps=300):
    """One fixed batch: the loss must fall far below its start."""
    torch.manual_seed(0)
    win = D2.Windows(task, "train")
    lat_src = D2.open_latents(latent, task, "train", codes)
    ds = D2.WindowBatches(win, lat_src, batch, shuffle=True, seed=0)
    lat, a, p = ds[0]
    grid = int(lat.shape[2] ** 0.5)
    video = to_grid(lat.to(device).float(), grid)
    a, p = a.to(device), p.to(device)
    wm = build_world_model(lat.shape[2], lat.shape[3], win.action_dim, win.proprio_dim, device)
    opt = torch.optim.AdamW(wm.parameters(), lr=5e-4)
    first = None
    for s in range(steps):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = training_loss(wm, video, a, p)
        opt.zero_grad()
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        opt.step()
        first = float(out["loss"]) if first is None else first
        if s % 100 == 0 or s == steps - 1:
            print(f"[overfit] {task} {latent} step {s}: loss {float(out['loss']):.5f} "
                  f"(one-step visual {float(out['tf_visual']):.5f}, proprio {float(out['tf_proprio']):.5f})", flush=True)
    assert float(out["loss"]) < 0.2 * first, (first, float(out["loss"]))
    print("[overfit] ok")


def bench(device, tokens, dim, batch, steps=12):
    """Time and peak memory of one training step on random latents, for each attention variant."""
    torch.zeros(1, device=device)          # initialize CUDA before reset_peak_memory_stats
    for kind, comp in (("official", False), ("fast", False), ("fast", True)):
        set_attention(kind)
        torch._dynamo.reset()
        torch.manual_seed(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        wm = opt = video = out = None
        try:
            wm = build_world_model(tokens, dim, action_dim=10, proprio_dim=4, device=device)
            if comp:
                wm.predictor.compile()
            opt = torch.optim.AdamW(wm.parameters(), lr=1e-4)
            video = to_grid(torch.randn(batch, 4, tokens, dim, device=device), int(tokens ** 0.5))
            act, prop = torch.randn(batch, 4, 10, device=device), torch.randn(batch, 4, 4, device=device)
            for s in range(steps + 3):
                if s == 3:
                    torch.cuda.synchronize(device)
                    t0 = time.time()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = training_loss(wm, video, act, prop, prefix=s % 2)
                opt.zero_grad()
                out["loss"].backward()
                opt.step()
            torch.cuda.synchronize(device)
            dt = (time.time() - t0) / steps
            msg = (f"{dt * 1000:.0f} ms per step, {batch / dt:.0f} windows/s, "
                   f"peak memory {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GB")
        except torch.OutOfMemoryError:
            msg = "out of memory"
        label = kind + (" + compile" if comp else "")
        print(f"[bench] {tokens} x {dim}, batch {batch}, {label}: {msg}", flush=True)
        wm = opt = video = out = None
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("windows", "model", "fast", "overfit", "bench"))
    ap.add_argument("--task", default="wall", choices=D.TASKS)
    ap.add_argument("--latent", default="patch", choices=("code", "patch"))
    ap.add_argument("--codes", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--dim", type=int, default=16)
    ap.add_argument("--attention", default="fast", choices=("fast", "official"), help="for overfit")
    a = ap.parse_args()
    if a.what == "windows":
        test_windows(a.task)
    elif a.what == "model":
        test_model(a.device)
    elif a.what == "fast":
        test_fast(a.device)
    elif a.what == "bench":
        bench(a.device, a.tokens, a.dim, a.batch)
    else:
        set_attention(a.attention)
        test_overfit(a.task, a.device, a.latent, a.codes, a.batch)
