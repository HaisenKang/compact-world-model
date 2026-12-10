"""Cache the CompACT code (16 tokens x 6 FSQ channels) of every frame for Stage 2, in the layout of cwm.stage2.encode:
$CWM_WORK/codes/<tag>/codes_{train,val}.npy (float16, exact for FSQ values) and meta.json. The encoder runs in float32
on the cached DINOv2 features, as in the planner (cwm.plan.wm, latent "compact").

    python -m cwm.compact.encode --task pusht --encoder $CWM_HOME/runs/ct_pusht/encoder.pt --tag ct_pusht
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from cwm.compact.encoder import load_planning_encoder
from cwm.stage1 import data as D
from cwm.stage2 import data as D2


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=D.TASKS)
    ap.add_argument("--encoder", required=True, help="encoder.pt of a cwm.compact.train run")
    ap.add_argument("--tag", required=True, help="name of the code cache")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=512)
    a = ap.parse_args()
    D.strict_float32()
    enc = load_planning_encoder(a.encoder, a.device)
    ck = torch.load(a.encoder, map_location="cpu", weights_only=True)
    k, d = enc.cfg.num_registers, enc.cfg.code_dim
    os.makedirs(D2.codes_dir(a.tag), exist_ok=True)
    meta = dict(task=a.task, tag=a.tag, ckpt=os.path.abspath(a.encoder), stage1_step=ck["step"], stage1_cfg=ck["cfg"],
                tokens=k, token_dim=d, compressor="compact (CompACT tokenizer, FSQ)",
                precision="float32 compute, float16 stored")
    for split in ("train", "val"):
        feats = np.load(D.feats_path(a.task, split), mmap_mode="r")
        n = feats.shape[0]
        out = np.lib.format.open_memmap(D2.codes_path(a.tag, split), mode="w+", dtype=np.float16, shape=(n, k, d))
        t0, sq, used = time.time(), 0.0, set()
        for i in range(0, n, a.batch):
            x = torch.from_numpy(np.ascontiguousarray(feats[i: i + a.batch])).to(a.device)
            z = enc.encode(x)
            sq += float(z.pow(2).mean(dim=(1, 2)).sum())
            if len(used) < 2_000_000:
                used.update(enc.fsq.codes_to_indices(z).flatten().tolist())
            out[i: i + a.batch] = z.to(torch.float16).cpu().numpy()
            if (i // a.batch) % 200 == 0:
                print(f"[{a.task} {split}] {i}/{n} frames, {(i + len(x)) / max(1e-6, time.time() - t0):.0f} fps", flush=True)
        out.flush()
        del out
        meta[f"frames_{split}"] = n
        meta[f"mean_square_{split}"] = sq / n
        meta[f"fsq_codes_used_{split}"] = len(used)
        print(f"[{a.task} {split}] done: {n} frames in {time.time() - t0:.0f} s, mean square {sq / n:.4f}, "
              f"{len(used)} of 64000 FSQ codes used", flush=True)
    json.dump(meta, open(os.path.join(D2.codes_dir(a.tag), "meta.json"), "w"), indent=2)
    print("[saved] " + D2.codes_dir(a.tag), flush=True)


if __name__ == "__main__":
    main()
