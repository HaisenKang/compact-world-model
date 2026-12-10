"""Train the one-stage model (cwm.stage2.onestage) on the cached DINOv2 patch features.

Data, optimizer (init_opt, with the compressor, lift and output head as its 'encoder'), clipping, autocast, logging
and resume are those of cwm.stage2.train. Validation reports the loss and the open-loop error in raw feature units,
re-encoding every predicted frame. Writes to $CWM_WORK/runs/NAME and copies the final weights and logs to
$CWM_HOME/runs/NAME.

    python -m cwm.stage2.train_onestage --task point_maze --k 16 --d 4 --name NAME --epochs 10 --lr 1e-3
"""
import argparse
import json
import math
import os
import shutil
import time

import torch

from cwm.stage1 import data as D
from cwm.stage2 import data as D2
from cwm.stage2.model import set_attention
from cwm.stage2.onestage import WIDTH, OneStage, load_state, onestage_loss, open_loop_error, state

OPEN_LOOP_CONTEXT, OPEN_LOOP_STEPS = 2, 6


@torch.no_grad()
def validate(m, val_w, long_w, val_lat, device, batch, workers, rollout_steps, limit=4096):
    """Loss over every rollout start frame, and open-loop error per step relative to repeating the last true frame."""
    m.eval()
    acc, n = {}, 0
    for lat, a, p in D2.loader(val_w, val_lat, batch, shuffle=True, seed=12345, workers=workers, drop_last=False,
                               limit=limit):
        feats = lat.to(device).float()
        a, p = a.to(device), p.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for prefix in range(feats.shape[1] - rollout_steps):
                out = onestage_loss(m, feats, a, p, rollout_steps=rollout_steps, prefix=prefix)
                for k, v in out.items():
                    acc[k] = acc.get(k, 0.0) + float(v) * len(lat)
                n += len(lat)
    res = {f"val_{k}": v / n for k, v in acc.items()}
    err, copy, cnt = 0.0, 0.0, 0
    for lat, a, p in D2.loader(long_w, val_lat, batch, shuffle=True, seed=12345, workers=workers, drop_last=False,
                               limit=None if limit is None else limit // 2):
        feats = lat.to(device).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e, c = open_loop_error(m, feats, a.to(device), p.to(device), context=OPEN_LOOP_CONTEXT)
        err, copy, cnt = err + e.double().cpu() * len(lat), copy + c.double().cpu() * len(lat), cnt + len(lat)
    if cnt:
        ratio = (err / copy).tolist()
        res.update({f"open_loop_{i + 1}": r for i, r in enumerate(ratio)})
        res["open_loop_mean"] = sum(ratio) / len(ratio)
    m.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=D.TASKS)
    ap.add_argument("--name", required=True)
    ap.add_argument("--k", type=int, required=True, help="code tokens per frame (a square number)")
    ap.add_argument("--d", type=int, required=True, help="numbers per code token")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many steps")
    ap.add_argument("--batch", type=int, default=256, help="windows per optimizer step")
    ap.add_argument("--accum", type=int, default=8, help="micro-batches per step, gradients averaged")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=2000, help="steps between evaluations")
    ap.add_argument("--val-windows", type=int, default=4096, help="validation windows per evaluation")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rollout-steps", type=int, default=2, help="teacher forcing + N - 1 rollout steps (official 2)")
    ap.add_argument("--init", default=None, help="start every part from this one-stage checkpoint (continuation)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resume", action="store_true", help="continue this run from its last saved state")
    ap.add_argument("--attention", default="fast", choices=("fast", "official"),
                    help="fast: the official computation with a fused attention kernel")
    ap.add_argument("--compile", type=int, default=1,
                    help="1: torch.compile the predictor; 2: also the compressor and the output head")
    a = ap.parse_args()
    assert a.batch % a.accum == 0
    micro = a.batch // a.accum

    set_attention(a.attention)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run_dir = os.path.join(D.WORK, "runs", a.name)
    os.makedirs(run_dir, exist_ok=True)

    train_w, val_w = D2.Windows(a.task, "train"), D2.Windows(a.task, "val")
    long_w = D2.Windows(a.task, "val", num_frames=OPEN_LOOP_CONTEXT + OPEN_LOOP_STEPS)
    train_lat = D2.open_latents("patch", a.task, "train")
    val_lat = D2.open_latents("patch", a.task, "val")
    ipe = len(train_w) // a.batch
    total = a.epochs * ipe if a.max_steps is None else min(a.epochs * ipe, a.max_steps)
    print(f"[data] {a.task}: train windows {len(train_w)}, validation windows {len(val_w)} (long {len(long_w)}); "
          f"patch features {tuple(train_lat.shape[1:])}; action dim {train_w.action_dim}, proprio dim "
          f"{train_w.proprio_dim} ({train_w.meta['proprio_source']}); {ipe} steps per epoch, {total} steps", flush=True)

    m = OneStage(a.k, a.d, train_w.action_dim, train_w.proprio_dim, a.device)
    stats = torch.load(D.stats_path(a.task))
    m.feat_mean.copy_(stats["mean"].to(m.feat_mean))
    m.feat_std.copy_(stats["std"].to(m.feat_std))
    json.dump(vars(a), open(os.path.join(run_dir, "args.json"), "w"), indent=2)
    if a.init:
        assert not a.resume or not os.path.exists(os.path.join(run_dir, "resume.pt")), "--init with a resumable run"
        load_state(m, torch.load(a.init, map_location="cpu"))
        print(f"[init] every part from {a.init}", flush=True)
    m.train()
    n = lambda mod: sum(p.numel() for p in mod.parameters())
    print(f"[model] one-stage, code {a.k} x {a.d} ({a.k * a.d} numbers per frame) on a {m.grid} x {m.grid} grid; "
          f"compressor {n(m.compressor):,}, lift {n(m.lift):,}, predictor {n(m.wm.predictor):,} (width {WIDTH}), "
          f"proprio encoder {n(m.wm.proprio_encoder):,}, output head {n(m.head):,} params; loss: teacher forcing + "
          f"{a.rollout_steps - 1} re-encoded rollout step(s) on raw DINOv2 features", flush=True)

    from app.vjepa_wm.utils import init_opt

    opt, scaler, sched, wd_sched = init_opt(
        m.wm.predictor, m.wm.action_encoder, proprio_encoder=m.wm.proprio_encoder, encoder=m.new_parts(),
        iterations_per_epoch=ipe, start_lr=a.lr, ref_lr=a.lr, final_lr=a.lr, warmup=0, num_epochs=a.epochs,
        freeze_encoder=False, use_radamw=False, weight_decay=1e-7, final_weight_decay=1e-6, mixed_precision=True,
        ipe_scale=1.0, betas=(0.9, 0.999), eps=1e-8,
    )
    n_opt = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert n_opt == sum(p.numel() for p in m.parameters() if p.requires_grad), (n_opt, n(m))
    if a.compile:
        cfg = torch._dynamo.config
        for name in ("recompile_limit", "cache_size_limit"):
            if hasattr(cfg, name):
                setattr(cfg, name, 64)
        m.wm.predictor.compile()
        if a.compile >= 2:                 # in place: parameter names and saved weights are unchanged
            m.compressor.compile()
            m.head.compile()
    print(f"[speed] attention {a.attention}, compile {a.compile}, micro-batch {micro}", flush=True)

    step, start_epoch, start_part = 0, 0, 0
    resume_path = os.path.join(run_dir, "resume.pt")
    if a.resume and os.path.exists(resume_path):
        ck = torch.load(resume_path, map_location=a.device)
        load_state(m, ck)
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step, start_epoch, start_part = ck["step"], ck["epoch"], ck.get("part", 0)
        for _ in range(step):
            sched.step(), wd_sched.step()
        print(f"[resume] from epoch {start_epoch}, part {start_part}, step {step}", flush=True)

    def weights(**extra):
        w = state(m)
        w.update(dims=dict(tokens=a.k, token_dim=a.d, depth=4, width=WIDTH, action_dim=train_w.action_dim,
                           proprio_dim=train_w.proprio_dim),
                 data=train_w.meta, args=vars(a), kind="onestage", step=step, **extra)
        return w

    log = open(os.path.join(run_dir, "log.jsonl"), "a")
    t0, last, acc, done = time.time(), time.time(), {}, False
    for epoch in range(start_epoch, a.epochs):
        skip = start_part if epoch == start_epoch else 0       # parts of this epoch done before a restart
        parts = D2.loader(train_w, train_lat, micro, shuffle=True, seed=a.seed, epoch=epoch, workers=a.workers,
                          start=skip)
        for i, (lat, act, prop) in enumerate(parts, start=skip):
            if i >= ipe * a.accum:          # leftover parts that do not fill a whole step
                break
            if i % a.accum == 0:
                lr, wd = sched.step(), wd_sched.step()
            feats = lat.to(a.device, non_blocking=True).float()
            act, prop = act.to(a.device, non_blocking=True), prop.to(a.device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = onestage_loss(m, feats, act, prop, rollout_steps=a.rollout_steps)
            scaler.scale(out["loss"] / a.accum).backward()
            for k, v in out.items():
                acc[k] = acc.get(k, 0.0) + float(v) / a.accum
            if (i + 1) % a.accum:
                continue
            scaler.unscale_(opt)
            grad = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            step += 1
            acc["grad"] = acc.get("grad", 0.0) + float(grad)

            if step % 100 == 0 or step == total:
                cnt = 100 if step % 100 == 0 else step % 100
                rec = {k: v / cnt for k, v in acc.items()}
                rec.update(step=step, epoch=epoch, lr=lr, wd=wd, it_s=cnt / (time.time() - last),
                           minutes=(time.time() - t0) / 60,
                           max_mem_gb=torch.cuda.max_memory_allocated(a.device) / 2 ** 30)
                acc = {}
                if not math.isfinite(rec["loss"]):
                    raise RuntimeError(f"loss is not finite at step {step}")
                if step % a.eval_every == 0 or step == total:
                    rec.update(validate(m, val_w, long_w, val_lat, a.device, micro, min(2, a.workers),
                                        a.rollout_steps, limit=a.val_windows))
                    torch.save(weights(epoch=epoch), os.path.join(run_dir, "last.pt"))
                    torch.save(weights(epoch=epoch, part=i + 1, opt=opt.state_dict(), scaler=scaler.state_dict()),
                               resume_path + ".tmp")
                    os.replace(resume_path + ".tmp", resume_path)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if step % 500 == 0 or "val_loss" in rec or step == total:
                    print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()),
                          flush=True)
                last = time.time()
            if step >= total:
                done = True
                break
        if done:
            break
        torch.save(weights(epoch=epoch + 1, part=0, opt=opt.state_dict(), scaler=scaler.state_dict()),
                   resume_path + ".tmp")
        os.replace(resume_path + ".tmp", resume_path)

    res = validate(m, val_w, long_w, val_lat, a.device, micro, min(2, a.workers), a.rollout_steps,
                   limit=2 * a.val_windows)
    res.update(step=step, minutes=(time.time() - t0) / 60, name=a.name, lr=a.lr, latent="onestage", tokens=a.k,
               token_dim=a.d)
    torch.save(weights(epoch=a.epochs, final=res), os.path.join(run_dir, "last.pt"))
    json.dump(res, open(os.path.join(run_dir, "results.json"), "w"), indent=2)
    print("[results] " + json.dumps(res), flush=True)
    keep = os.path.join(os.environ.get("CWM_HOME", "."), "runs", a.name)
    os.makedirs(keep, exist_ok=True)
    for name in ("last.pt", "log.jsonl", "args.json", "results.json"):
        shutil.copy(os.path.join(run_dir, name), keep)
    print("[saved] " + keep, flush=True)


if __name__ == "__main__":
    main()
