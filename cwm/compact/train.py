"""Train the CompACT tokenizer on one task: input = cached DINOv2 features, target = MAGE ids (cwm.compact.mage_ids).

The release's recipe (AdamW, warmup then cosine to 1e-6, bf16 autocast, batch 64) with --steps in place of its 500k
steps on 8 GPUs; frames are drawn uniformly with replacement, without augmentation. Writes $CWM_WORK/runs/<name>/
(resume.pt, last.pt) and $CWM_HOME/runs/<name>/ (encoder.pt for encoding and planning, results.json).

    python -m cwm.compact.train --task pusht --name ct_pusht --steps 100000 [--device cuda:0]
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from cwm.compact.encoder import ENCODER_FILE, save_encoder
from cwm.compact.mage_ids import ids_path
from cwm.compact.model import CFG, CompactModel, count
from cwm.stage1 import data as D
from schedulers import CosineAnnealingWithPlateau             # the release's scheduler (its schedulers.py)

HOME_RUNS = os.path.join(os.environ.get("CWM_HOME", "."), "runs")


class Frames(torch.utils.data.Dataset):
    def __init__(self, task, split):
        self.task, self.split = task, split
        self.feats = self.ids = None
        self.n = np.load(D.feats_path(task, split), mmap_mode="r").shape[0]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.feats is None:                                 # open the memmaps in each worker
            self.feats = np.load(D.feats_path(self.task, self.split), mmap_mode="r")
            self.ids = np.load(ids_path(self.task, self.split), mmap_mode="r")
        return torch.from_numpy(np.ascontiguousarray(self.feats[i])), torch.from_numpy(self.ids[i].astype(np.int64))


def validate(model, vf, vi, device, sample_n=64):
    """Validation inside torch.random.fork_rng, so its fixed seeds leave the training random stream untouched."""
    with torch.random.fork_rng(devices=[torch.device(device)]):
        return _validate(model, vf, vi, device, sample_n)


@torch.no_grad()
def _validate(model, vf, vi, device, sample_n=64):
    """vf [N, 256, 384] float16, vi [N, 256] int64 (fixed validation frames) -> masked cross-entropy and accuracy
    at four mask ratios, REPA cosine, and the id accuracy of the released sampler on sample_n frames."""
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(0)
    tk = model.tokenizer
    out = {}
    for ratio in (0.25, 0.5, 0.75, 1.0):
        ce = acc = 0.0
        for i in range(0, len(vf), 64):
            f, ids = vf[i: i + 64].to(device).float(), vi[i: i + 64].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, _, _, _ = tk.encode(f)
                n_mask = max(1, int(math.floor(256 * ratio)))
                order = torch.rand(len(f), 256, generator=g).argsort(-1).to(device)
                mask = order < n_mask
                x = torch.where(mask, tk.mask_token_id, ids)
                logits = tk.decoder(x, z).decoder_2d_logits.float()
            lp = torch.nn.functional.cross_entropy(logits.transpose(1, 2), ids, reduction="none")
            ce += float((lp * mask).sum() / mask.sum()) * len(f)
            acc += float(((logits.argmax(-1) == ids) & mask).sum() / mask.sum()) * len(f)
        out[f"ce_mask{ratio}"] = ce / len(vf)
        out[f"acc_mask{ratio}"] = acc / len(vf)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        f = vf[:64].to(device).float()
        z, _, _, _ = tk.encode(f)
        dec = tk.decoder(torch.full_like(vi[:64].to(device), tk.mask_token_id), z)
        out["repa_cos"] = float(torch.nn.functional.cosine_similarity(model.repa(dec.repa_feat).float(), f, dim=-1).mean())
        torch.manual_seed(0)
        rec = model.reconstruct_ids(vf[:sample_n].to(device).float())
    out["sampled_id_acc"] = float((rec.to(vi.device) == vi[:sample_n]).float().mean())
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=D.TASKS)
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--warmup", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.001)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--val-every", type=int, default=10000)
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--stop-at", type=int, default=None, help="stop at this step, leaving a resume.pt")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True               # the release: torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    run = os.path.join(D.WORK, "runs", a.name)
    home = os.path.join(HOME_RUNS, a.name)
    os.makedirs(run, exist_ok=True)
    os.makedirs(home, exist_ok=True)
    model = CompactModel(CFG).to(a.device)
    print(f"[compact] {a.task} {a.name}: encoder {count(model.qformer) / 1e6:.2f} M, decoder "
          f"{count(model.tokenizer.decoder) / 1e6:.1f} M, REPA head {count(model.repa) / 1e6:.2f} M parameters; "
          f"cfg {json.dumps(CFG)}", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd,
                            betas=(0.9, 0.999))
    sched = CosineAnnealingWithPlateau(opt, T_max=a.steps, eta_min=1e-6, warmup_steps=a.warmup)
    step, history, minutes_before = 0, [], 0.0
    rp = os.path.join(run, "resume.pt")
    if os.path.exists(rp):
        ck = torch.load(rp, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, history, minutes_before = ck["step"], ck.get("history", []), ck.get("minutes", 0.0)
        torch.set_rng_state(ck["rng"])
        if ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        print(f"[compact] resumed at step {step}", flush=True)
    train = Frames(a.task, "train")
    nval = np.load(D.feats_path(a.task, "val"), mmap_mode="r").shape[0]
    vsel = np.linspace(0, nval - 1, 512).astype(np.int64)      # fixed validation frames
    vfm = np.load(D.feats_path(a.task, "val"), mmap_mode="r")
    vim = np.load(ids_path(a.task, "val"), mmap_mode="r")
    vf = torch.from_numpy(np.stack([vfm[i] for i in vsel]))
    vi = torch.from_numpy(np.stack([vim[i] for i in vsel]).astype(np.int64))
    sampler = torch.utils.data.RandomSampler(train, replacement=True, num_samples=(a.steps - step + 1) * a.batch,
                                             generator=torch.Generator().manual_seed(a.seed + step))
    loader = torch.utils.data.DataLoader(train, batch_size=a.batch, sampler=sampler, num_workers=a.workers,
                                         pin_memory=True, drop_last=True, persistent_workers=a.workers > 0)
    print(f"[data] {a.task}: train frames {len(train)}, validation frames {nval} (512 fixed for validation); "
          f"{a.steps} steps x batch {a.batch} = {a.steps * a.batch / len(train):.1f} epochs", flush=True)
    model.train()
    t0, last_t, acc_n, acc = time.time(), time.time(), 0, {}
    for f, ids in loader:
        if step >= a.steps or (a.stop_at is not None and step >= a.stop_at):
            break
        f = f.to(a.device, non_blocking=True).float()
        ids = ids.to(a.device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, parts = model.losses(f, ids)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        sched.step()
        step += 1
        for k, v in parts.items():
            acc[k] = acc.get(k, 0.0) + v
        acc["grad"] = acc.get("grad", 0.0) + float(gn)
        acc_n += 1
        if step % a.log_every == 0:
            now = time.time()
            msg = " ".join(f"{k}={v / acc_n:.4g}" for k, v in acc.items())
            print(f"{msg} step={step} lr={sched.get_last_lr()[0]:.3g} it_s={a.log_every / (now - last_t):.3f} "
                  f"minutes={(now - t0) / 60:.1f}", flush=True)
            acc, acc_n, last_t = {}, 0, now
        if step % a.val_every == 0 or step == a.steps:
            v = validate(model, vf, vi, a.device)
            v["step"] = step
            history.append(v)
            print(f"[val] {json.dumps(v)}", flush=True)
        if step % a.ckpt_every == 0 or step == a.steps or (a.stop_at is not None and step >= a.stop_at):
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step, "history": history, "rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all(), "cfg": CFG,
                        "minutes": minutes_before + (time.time() - t0) / 60}, rp + ".tmp")
            os.replace(rp + ".tmp", rp)
            save_encoder(os.path.join(home, ENCODER_FILE + ".tmp"), model.qformer, CFG, step)
            os.replace(os.path.join(home, ENCODER_FILE + ".tmp"), os.path.join(home, ENCODER_FILE))
    if step >= a.steps:
        torch.save({"model": model.state_dict(), "step": step, "cfg": CFG, "history": history},
                   os.path.join(run, "last.pt"))
        res = dict(task=a.task, name=a.name, steps=step, batch=a.batch, lr=a.lr, warmup=a.warmup,
                   train_minutes=minutes_before + (time.time() - t0) / 60, final_val=history[-1] if history else None,
                   cfg=CFG)
        json.dump(res, open(os.path.join(home, "results.json"), "w"), indent=2)
        json.dump(res, open(os.path.join(run, "results.json"), "w"), indent=2)
        print(f"[saved] {run} and {home}", flush=True)
    print("COMPACT_TRAIN_DONE" if step >= a.steps else f"COMPACT_TRAIN_STOPPED step {step}", flush=True)


if __name__ == "__main__":
    main()
