"""Cache the Stage 1 code of every frame, row-aligned with the feature cache.

The frozen compressor runs in float32 on the cached features. Codes are stored as float16 in
$CWM_WORK/codes/TAG/codes_{train,val}.npy, with meta.json.

    python -m cwm.stage2.encode --task pusht --ckpt RUN/last.pt --tag TAG
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from cwm.stage1 import data as D
from cwm.stage1.model import load_checkpoint
from cwm.stage2 import data as D2


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=D.TASKS)
    ap.add_argument("--ckpt", required=True, help="Stage 1 checkpoint")
    ap.add_argument("--tag", required=True, help="name of the code cache")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=2048, help="frames per forward pass")
    a = ap.parse_args()

    model, ck = load_checkpoint(a.ckpt, a.device)
    model = model.to(a.device).eval()
    k, d = model.cfg.num_registers, model.cfg.code_dim
    os.makedirs(D2.codes_dir(a.tag), exist_ok=True)
    meta = dict(task=a.task, tag=a.tag, ckpt=os.path.abspath(a.ckpt), stage1_step=ck.get("step"),
                stage1_cfg=ck["cfg"], tokens=k, token_dim=d, precision="float32 compute, float16 stored")
    for split in ("train", "val"):
        feats = np.load(D.feats_path(a.task, split), mmap_mode="r")
        n = feats.shape[0]
        out = np.lib.format.open_memmap(D2.codes_path(a.tag, split), mode="w+", dtype=np.float16, shape=(n, k, d))
        t0, sq = time.time(), 0.0
        for i in range(0, n, a.batch):
            x = torch.from_numpy(np.ascontiguousarray(feats[i: i + a.batch])).to(a.device)
            z = model.encode(x)
            sq += float(z.pow(2).mean(dim=(1, 2)).sum())
            out[i: i + a.batch] = z.to(torch.float16).cpu().numpy()
            if (i // a.batch) % 100 == 0:
                print(f"[{a.task} {split}] {i}/{n} frames, {(i + len(x)) / max(1e-6, time.time() - t0):.0f} fps", flush=True)
        out.flush()
        del out
        meta[f"frames_{split}"] = n
        meta[f"mean_square_{split}"] = sq / n          # 1.0 for unit-RMS codes
        print(f"[{a.task} {split}] done: {n} frames in {time.time() - t0:.0f} s, mean square {sq / n:.4f}", flush=True)
    json.dump(meta, open(os.path.join(D2.codes_dir(a.tag), "meta.json"), "w"), indent=2)
    print("[saved] " + D2.codes_dir(a.tag), flush=True)


if __name__ == "__main__":
    main()
