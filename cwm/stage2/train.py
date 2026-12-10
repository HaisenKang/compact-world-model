"""Train Stage 2 on cached latents with the official training step.

Official loss (model.training_loss) and optimizer (init_opt: AdamW, weight decay 1e-7 -> 1e-6, constant learning
rate, no warmup), gradient clipping at 1, bfloat16 autocast. Validation reports the loss and the open-loop error over
6 steps from 2 true frames, relative to repeating the last true frame. Writes to $CWM_WORK/runs/NAME and copies the
final weights and logs to $CWM_HOME/runs/NAME.

    python -m cwm.stage2.train --task pusht --latent code --codes TAG --name NAME --epochs 1 --lr 1e-3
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
from cwm.stage2.model import (OFFICIAL_CFG, OFFICIAL_ENV, build_official_world_model, build_world_model,
                              count_parameters, load_weights, open_loop_error, set_attention, to_grid, training_loss)

OPEN_LOOP_CONTEXT, OPEN_LOOP_STEPS = 2, 6


def decoded_loss(wm, stage1_path, device, tokens, token_dim, grid, code_anchor=0.0):
    """Make wm.compute_loss (teacher forcing and rollout) score predictions after the frozen Stage 1 decoder, in raw
    DINOv2 feature units. code_anchor > 0 adds code_anchor x the code-space L2 of the same predictions."""
    from cwm.stage1.model import load_checkpoint
    s1, _ = load_checkpoint(stage1_path, device)
    s1.eval()
    s1.requires_grad_(False)
    assert (s1.cfg.num_registers, s1.cfg.code_dim) == (tokens, token_dim), "Stage 1 does not match the codes"
    n_feat = s1.cfg.num_patches * s1.cfg.in_dim
    assert n_feat % (grid * grid) == 0
    width = n_feat // (grid * grid)
    orig = wm.compute_loss

    def decode(v):
        """[B, T, 1, g, g, d] codes -> [B, T, 1, g, g, 256 * 384 / g^2] features. The official loss keeps the g x g
        layout of the codes and its L2 terms are element means, so this grouping does not change them."""
        b, t = v.shape[:2]
        rec = s1.decoder(v.reshape(b * t, tokens, token_dim))
        rec = rec.float() * s1.feat_std + s1.feat_mean                  # standardized -> raw feature units
        return rec.reshape(b, t, 1, grid, grid, width)

    def compute_loss(pred_video_features, pred_proprio_features, video_features, proprio_features, visual_loss=True,
                     shift=1, num_views=1, reduce_mean=True):
        if shift:                                                       # decode only the frames that are scored
            pred_video_features, video_features = pred_video_features[:, :-shift], video_features[:, shift:]
            if pred_proprio_features is not None:
                pred_proprio_features = pred_proprio_features[:, :-shift]
            if proprio_features is not None:
                proprio_features = proprio_features[:, shift:]
        p = decode(pred_video_features)
        with torch.no_grad():
            v = decode(video_features)
        out = orig(p, pred_proprio_features, v, proprio_features, visual_loss=visual_loss, shift=0,
                   num_views=num_views, reduce_mean=reduce_mean)
        if code_anchor > 0:
            c = (pred_video_features.float() - video_features.float()).pow(2).mean()
            out["loss"] = out["loss"] + code_anchor * c
            out["code_l2"] = c.detach()
        return out

    wm.compute_loss = compute_loss
    print(f"[loss] visual L2 on decoded features (Stage 1 decoder of {stage1_path}, frozen)"
          + (f" + {code_anchor} x code-space L2" if code_anchor > 0 else ""), flush=True)


@torch.no_grad()
def validate(wm, val_w, long_w, val_lat, device, grid, batch, workers, limit=4096):
    """Loss over every rollout start frame, and open-loop error per step relative to repeating the last true frame."""
    wm.eval()
    acc, n = {}, 0
    for lat, a, p in D2.loader(val_w, val_lat, batch, shuffle=True, seed=12345, workers=workers,
                               drop_last=False, limit=limit):
        video = to_grid(lat.to(device).float(), grid)
        a, p = a.to(device), p.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for prefix in range(video.shape[1] - 2):
                out = training_loss(wm, video, a, p, prefix=prefix)
                for k, v in out.items():
                    acc[k] = acc.get(k, 0.0) + float(v) * len(lat)
                n += len(lat)
    res = {f"val_{k}": v / n for k, v in acc.items()}
    err, copy, m = 0.0, 0.0, 0
    for lat, a, p in D2.loader(long_w, val_lat, batch, shuffle=True, seed=12345, workers=workers,
                               drop_last=False, limit=None if limit is None else limit // 2):
        video = to_grid(lat.to(device).float(), grid)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e, c = open_loop_error(wm, video, a.to(device), p.to(device), context=OPEN_LOOP_CONTEXT)
        err, copy, m = err + e.double().cpu() * len(lat), copy + c.double().cpu() * len(lat), m + len(lat)
    if m:
        ratio = (err / copy).tolist()
        res.update({f"open_loop_{i + 1}": r for i, r in enumerate(ratio)})
        res["open_loop_mean"] = sum(ratio) / len(ratio)
    wm.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=D.TASKS)
    ap.add_argument("--name", required=True)
    ap.add_argument("--latent", required=True, choices=("code", "patch"))
    ap.add_argument("--codes", default=None, help="tag of the code cache (latent code)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many steps")
    ap.add_argument("--batch", type=int, default=256, help="windows per optimizer step")
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per step, gradients averaged")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--eval-every", type=int, default=2000, help="steps between evaluations")
    ap.add_argument("--val-windows", type=int, default=4096, help="validation windows per evaluation")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="start from the weights of this Stage 2 checkpoint (continuation)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resume", action="store_true", help="continue this run from its last saved state")
    ap.add_argument("--attention", default="fast", choices=("fast", "official"),
                    help="fast: the official computation with a fused attention kernel (see model.py)")
    ap.add_argument("--compile", type=int, default=1, help="1: torch.compile the predictor")
    ap.add_argument("--loss-space", default="latent", choices=("latent", "decoded"),
                    help="decoded: visual L2 on Stage 1-decoded features (raw DINOv2 units); needs --stage1")
    ap.add_argument("--stage1", default=None, help="Stage 1 checkpoint whose decoder --loss-space decoded uses")
    ap.add_argument("--rollout-steps", type=int, default=None,
                    help="teacher forcing + N - 1 rollout steps (default: 2; with --pred dino_wm: from the config)")
    ap.add_argument("--pred", default="adaln", choices=("adaln", "dino_wm"),
                    help="adaln: the JEPA-WM predictor; dino_wm: the DINO-WM model of --official-cfg (latent patch)")
    ap.add_argument("--official-cfg", default=None,
                    help="with --pred dino_wm: planning config whose model_kwargs define the architecture "
                         "(default: the released DINO-WM config of the task)")
    ap.add_argument("--context-noise", type=float, default=0.0,
                    help="std of a Gaussian random walk added to the teacher-forced inputs (0: off)")
    ap.add_argument("--code-anchor", type=float, default=0.0,
                    help="with --loss-space decoded: weight of an added code-space L2 (0: off)")
    ap.add_argument("--drop-path", type=float, default=0.0,
                    help="stochastic depth of the predictor blocks, linear from 0 to this value (official: 0)")
    ap.add_argument("--weight-decay", type=float, default=None,
                    help="constant AdamW weight decay (default: the official schedule, 1e-7 to 1e-6)")
    a = ap.parse_args()
    assert a.latent == "patch" or a.codes, "--codes TAG is required with --latent code"
    assert a.loss_space == "latent" or (a.latent == "code" and a.stage1), "--loss-space decoded needs codes + --stage1"
    assert a.batch % a.accum == 0
    micro = a.batch // a.accum
    if a.pred == "dino_wm":
        assert a.latent == "patch", "--pred dino_wm is the released DINO-WM: patch features only"
        assert a.loss_space == "latent" and a.drop_path == 0.0 and a.context_noise == 0.0, \
            "--pred dino_wm trains the released recipe only"
        a.official_cfg = a.official_cfg or OFFICIAL_CFG.format(**OFFICIAL_ENV[a.task])
    elif a.rollout_steps is None:
        a.rollout_steps = 2

    set_attention(a.attention)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True      # trained model only; the latents are cached
    torch.backends.cudnn.allow_tf32 = True
    run_dir = os.path.join(D.WORK, "runs", a.name)
    os.makedirs(run_dir, exist_ok=True)

    train_w, val_w = D2.Windows(a.task, "train"), D2.Windows(a.task, "val")
    long_w = D2.Windows(a.task, "val", num_frames=OPEN_LOOP_CONTEXT + OPEN_LOOP_STEPS)
    train_lat = D2.open_latents(a.latent, a.task, "train", a.codes)
    val_lat = D2.open_latents(a.latent, a.task, "val", a.codes)
    tokens, token_dim = train_lat.shape[1], train_lat.shape[2]
    grid = int(round(math.sqrt(tokens)))
    ipe = len(train_w) // a.batch
    total = a.epochs * ipe if a.max_steps is None else min(a.epochs * ipe, a.max_steps)
    print(f"[data] {a.task}: train windows {len(train_w)}, validation windows {len(val_w)} "
          f"(long {len(long_w)}); latent {a.latent} {tokens} x {token_dim}; action dim {train_w.action_dim}, "
          f"proprio dim {train_w.proprio_dim} ({train_w.meta['proprio_source']}); "
          f"{ipe} steps per epoch, {total} steps", flush=True)

    if a.pred == "dino_wm":
        wm, rollout_cfg = build_official_world_model(a.official_cfg, train_w.action_dim, train_w.proprio_dim, a.device,
                                                     train=True)
        assert (tokens, token_dim) == (wm.grid_size ** 2, 384), (tokens, token_dim, wm.grid_size)
        if a.rollout_steps is None:
            a.rollout_steps = int(rollout_cfg.get("rollout_steps", 1))
        print(f"[model] released DINO-WM architecture from {a.official_cfg}; loss: teacher forcing"
              f"{f' + {a.rollout_steps - 1} rollout steps' if a.rollout_steps > 1 else ' only'}", flush=True)
    else:
        wm = build_world_model(tokens, token_dim, train_w.action_dim, train_w.proprio_dim, a.device,
                               drop_path=a.drop_path)
    json.dump(vars(a), open(os.path.join(run_dir, "args.json"), "w"), indent=2)
    if a.init:
        assert not a.resume or not os.path.exists(os.path.join(run_dir, "resume.pt")), "--init with a resumable run"
        ck = torch.load(a.init, map_location="cpu")
        assert ck.get("args", {}).get("pred", "adaln") == a.pred, "--init from a checkpoint of another architecture"
        load_weights(wm, ck)
        print(f"[init] predictor{', action encoder' if wm.action_encoder is not None else ''} and proprio encoder "
              f"from {a.init}", flush=True)
    wm.train()
    n_pred, n_prop = count_parameters(wm)
    print(f"[model] predictor {n_pred:,} params, proprio encoder {n_prop:,} params; grid {grid} x {grid}", flush=True)
    if a.loss_space == "decoded":
        decoded_loss(wm, a.stage1, a.device, tokens, token_dim, grid, a.code_anchor)

    from app.vjepa_wm.utils import init_opt

    wd0, wd1 = (1e-7, 1e-6) if a.weight_decay is None else (a.weight_decay, a.weight_decay)
    opt, scaler, sched, wd_sched = init_opt(
        wm.predictor, wm.action_encoder, proprio_encoder=wm.proprio_encoder, encoder=None, iterations_per_epoch=ipe,
        start_lr=a.lr, ref_lr=a.lr, final_lr=a.lr, warmup=0, num_epochs=a.epochs, freeze_encoder=True,
        use_radamw=False, weight_decay=wd0, final_weight_decay=wd1, mixed_precision=True, ipe_scale=1.0,
        betas=(0.9, 0.999), eps=1e-8,
    )

    if a.compile:
        cfg = torch._dynamo.config
        for name in ("recompile_limit", "cache_size_limit"):     # a few shapes: 2-4 frames, train / eval
            if hasattr(cfg, name):
                setattr(cfg, name, 64)
        wm.predictor.compile()           # in place: parameter names and saved weights are unchanged
    print(f"[speed] attention {a.attention}, compile {bool(a.compile)}", flush=True)

    step, start_epoch, start_part = 0, 0, 0
    resume_path = os.path.join(run_dir, "resume.pt")
    if a.resume and os.path.exists(resume_path):
        ck = torch.load(resume_path, map_location=a.device)
        load_weights(wm, ck)
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step, start_epoch, start_part = ck["step"], ck["epoch"], ck.get("part", 0)
        for _ in range(step):
            sched.step(), wd_sched.step()
        print(f"[resume] from epoch {start_epoch}, part {start_part}, step {step}", flush=True)

    def weights(**extra):
        w = dict(predictor=wm.predictor.state_dict(), proprio_encoder=wm.proprio_encoder.state_dict(),
                 dims=dict(tokens=tokens, token_dim=token_dim, action_dim=train_w.action_dim,
                           proprio_dim=train_w.proprio_dim),
                 data=train_w.meta, args=vars(a), step=step, **extra)
        if wm.action_encoder is not None:                  # DINO-WM: the action encoder sits outside the predictor
            w["action_encoder"] = wm.action_encoder.state_dict()
        return w

    log = open(os.path.join(run_dir, "log.jsonl"), "a")
    t0, last, acc, done = time.time(), time.time(), {}, False
    for epoch in range(start_epoch, a.epochs):
        skip = start_part if epoch == start_epoch else 0       # parts of this epoch done before a restart
        parts = D2.loader(train_w, train_lat, micro, shuffle=True, seed=a.seed, epoch=epoch,
                          workers=a.workers, start=skip)
        for i, (lat, act, prop) in enumerate(parts, start=skip):
            if i >= ipe * a.accum:          # leftover parts that do not fill a whole step
                break
            if i % a.accum == 0:
                lr, wd = sched.step(), wd_sched.step()
            video = to_grid(lat.to(a.device, non_blocking=True).float(), grid)
            act, prop = act.to(a.device, non_blocking=True), prop.to(a.device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = training_loss(wm, video, act, prop, rollout_steps=a.rollout_steps,
                                    context_noise=a.context_noise)
            scaler.scale(out["loss"] / a.accum).backward()
            for k, v in out.items():
                acc[k] = acc.get(k, 0.0) + float(v) / a.accum
            if (i + 1) % a.accum:
                continue
            scaler.unscale_(opt)
            grad = torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            step += 1
            acc["grad"] = acc.get("grad", 0.0) + float(grad)

            if step % 100 == 0:
                rec = {k: v / 100 for k, v in acc.items()}
                rec.update(step=step, epoch=epoch, lr=lr, wd=wd, it_s=100 / (time.time() - last),
                           minutes=(time.time() - t0) / 60)
                acc = {}
                if not math.isfinite(rec["loss"]):
                    raise RuntimeError(f"loss is not finite at step {step}")
                if step % a.eval_every == 0 or step == total:
                    rec.update(validate(wm, val_w, long_w, val_lat, a.device, grid, micro, min(2, a.workers),
                                        limit=a.val_windows))
                    torch.save(weights(epoch=epoch), os.path.join(run_dir, "last.pt"))
                    torch.save(weights(epoch=epoch, part=i + 1, opt=opt.state_dict(), scaler=scaler.state_dict()),
                               resume_path + ".tmp")
                    os.replace(resume_path + ".tmp", resume_path)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if step % 500 == 0 or "val_loss" in rec:
                    print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()),
                          flush=True)
                last = time.time()
            if step >= total:
                done = True
                break
        if done:
            break
        torch.save(weights(epoch=epoch + 1), os.path.join(run_dir, f"epoch_{epoch + 1}.pt"))
        torch.save(weights(epoch=epoch + 1, part=0, opt=opt.state_dict(), scaler=scaler.state_dict()),
                   resume_path + ".tmp")
        os.replace(resume_path + ".tmp", resume_path)

    res = validate(wm, val_w, long_w, val_lat, a.device, grid, micro, min(2, a.workers), limit=2 * a.val_windows)
    res.update(step=step, minutes=(time.time() - t0) / 60, name=a.name, lr=a.lr, latent=a.latent,
               tokens=tokens, token_dim=token_dim)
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
