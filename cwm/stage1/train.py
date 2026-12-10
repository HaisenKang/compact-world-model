"""Stage 1 reconstruction training on cached frozen features.

Every --eval-every steps the validation reconstruction error is measured and the best checkpoint is kept; at the end
the best checkpoint is evaluated (probes, cost quality). Writes $CWM_WORK/runs/<name>/ and copies best.pt, the log and
the results to $CWM_HOME/runs/<name>/.

    python -m cwm.stage1.train --task pusht --name NAME --registers 64 --code-dim 16 --lr 1e-3 --steps 100000
"""
import argparse
import json
import math
import os
import shutil
import time

import torch

from cwm.stage1 import data as D
from cwm.stage1.evaluate import code_cost_quality, episode_pairs, full_evaluation, recon_error
from cwm.stage1.model import Stage1AE, Stage1Config, count_parameters, save_checkpoint


def lr_at(step, base, warmup, total):
    """Linear warmup, then cosine decay to zero at `total`."""
    if step < warmup:
        return base * (step + 1) / warmup
    return base * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=D.TASKS)
    ap.add_argument("--name", required=True, help="run name")
    ap.add_argument("--registers", type=int, default=64, help="number of code tokens K")
    ap.add_argument("--code-dim", type=int, default=16, help="width of each code token")
    ap.add_argument("--code-norm", default="rms", help="normalization of the code (see Stage1Config)")
    ap.add_argument("--style", default="register", choices=("register", "perceiver"), help="compressor style")
    ap.add_argument("--depth", type=int, default=4, help="blocks in the compressor and in the decoder")
    ap.add_argument("--steps", type=int, default=100000, help="length of the learning-rate schedule")
    ap.add_argument("--batch", type=int, default=256, help="frames per batch")
    ap.add_argument("--lr", type=float, default=3e-4, help="learning rate")
    ap.add_argument("--wd", type=float, default=0.05, help="weight decay")
    ap.add_argument("--warmup", type=int, default=2000, help="warmup steps")
    ap.add_argument("--noise", type=float, default=0.1, help="std of the Gaussian noise on the code while training")
    ap.add_argument("--floor", type=float, default=0.5, help="smallest per-patch loss weight")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--ckpt-every", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-final-eval", action="store_true", help="skip the evaluation of best.pt at the end")
    ap.add_argument("--stop-at", type=int, default=None,
                    help="stop after this many steps, keeping the learning-rate schedule of --steps")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True     # for the trained model only; features are cached
    torch.backends.cudnn.allow_tf32 = True
    run_dir = os.path.join(D.WORK, "runs", a.name)
    os.makedirs(run_dir, exist_ok=True)
    json.dump(vars(a), open(os.path.join(run_dir, "args.json"), "w"), indent=2)

    train, val = D.FeatureCache(a.task, "train"), D.FeatureCache(a.task, "val")
    print(f"[data] {a.task}: train frames {len(train)}, validation frames {len(val)}", flush=True)

    model = Stage1AE(Stage1Config(num_registers=a.registers, code_dim=a.code_dim, depth=a.depth,
                                  code_norm=a.code_norm, style=a.style))
    stats = torch.load(D.stats_path(a.task))
    model.set_stats(stats["mean"], stats["std"], stats["pos_mean"])
    model.to(a.device).train()
    print(f"[model] compressor {count_parameters(model.compressor):,} params, "
          f"decoder {count_parameters(model.decoder):,} params; code {a.registers} x {a.code_dim} ({a.style})",
          flush=True)

    decay = [p for n, p in model.named_parameters() if p.ndim == 2 and n.endswith("weight")]
    no_decay = [p for n, p in model.named_parameters() if not (p.ndim == 2 and n.endswith("weight"))]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    loader = torch.utils.data.DataLoader(
        D.RandomBatches(train.path, len(train), a.batch, a.seed), batch_size=None, num_workers=a.workers,
        pin_memory=True, prefetch_factor=4, persistent_workers=True,
    )

    log = open(os.path.join(run_dir, "log.jsonl"), "a")
    pair_a, pair_b = episode_pairs(val, 3000, seed=0)       # fixed validation pairs for cost quality
    t0, last, acc, best = time.time(), time.time(), {}, float("inf")
    for step, feats in enumerate(loader):
        if step >= a.steps or (a.stop_at is not None and step >= a.stop_at):
            break
        lr = lr_at(step, a.lr, a.warmup, a.steps)
        for g in opt.param_groups:
            g["lr"] = lr
        feats = feats.to(a.device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            recon, target, _ = model(feats, noise_std=a.noise)
        out = model.loss(recon, target, a.floor)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        for k, v in out.items():
            acc[k] = acc.get(k, 0.0) + float(v)
        acc["grad"] = acc.get("grad", 0.0) + float(grad)

        if (step + 1) % 100 == 0:
            rec = {k: v / 100 for k, v in acc.items()}
            rec.update(step=step + 1, lr=lr, it_s=100 / (time.time() - last), minutes=(time.time() - t0) / 60)
            acc = {}
            if not math.isfinite(rec["loss"]):
                raise RuntimeError(f"loss is not finite at step {step + 1}")
            if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
                v = recon_error(model, val, a.device, a.floor)
                rec.update({f"val_{k}": x for k, x in v.items()})
                cq = code_cost_quality(model, val, a.task, a.device, pair_a, pair_b)
                rec.update({f"cq_{k}": x for k, x in cq.items()})
                save_checkpoint(os.path.join(run_dir, "last.pt"), model, step=step + 1, args=vars(a))
                if (step + 1) % a.ckpt_every == 0:
                    save_checkpoint(os.path.join(run_dir, f"step_{step + 1}.pt"), model, step=step + 1,
                                    args=vars(a), val=v, cost_quality=cq)
                if v["loss"] < best:
                    best = v["loss"]
                    save_checkpoint(os.path.join(run_dir, "best.pt"), model, step=step + 1, args=vars(a),
                                    val=v)
                rec["best_val_loss"] = best
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if (step + 1) % 500 == 0 or "val_loss" in rec:
                print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()),
                      flush=True)
            last = time.time()

    print(f"[done] trained {a.steps} steps in {(time.time() - t0) / 60:.1f} min; best validation loss {best:.5f}",
          flush=True)
    del loader
    keep = os.path.join(os.environ.get("CWM_HOME", "."), "runs", a.name)
    os.makedirs(keep, exist_ok=True)
    if not a.no_final_eval:
        ckpt = torch.load(os.path.join(run_dir, "best.pt"), map_location=a.device)
        model.load_state_dict(ckpt["model"])
        del opt
        torch.cuda.empty_cache()
        res = full_evaluation(model, a.task, a.device)
        res.update(train_steps=a.steps, best_step=ckpt["step"], lr=a.lr, name=a.name)
        json.dump(res, open(os.path.join(run_dir, "results.json"), "w"), indent=2)
        print("[results] " + json.dumps(res), flush=True)
        shutil.copy(os.path.join(run_dir, "results.json"), keep)
    for name in ("best.pt", "log.jsonl", "args.json"):
        shutil.copy(os.path.join(run_dir, name), keep)
    print("[saved] " + keep, flush=True)


if __name__ == "__main__":
    main()
