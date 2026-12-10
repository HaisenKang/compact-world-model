"""Cache DINOv2's CLS token of every frame as a one-token code (the CLS baseline).

Same frames, transform, encoder wrapper (feature key x_norm_clstoken) and precision as cwm.stage1.extract, row-aligned
with the feature cache. Stored as float16 [n, 1, 384] in $CWM_WORK/codes/<tag>/ in the layout of cwm.stage2.encode, so
`cwm.stage2.train --latent code --codes <tag>` trains on it; the planner's latent "cls" computes the same token.

    python -m cwm.stage1.extract_cls --task wall --tag cls_wall --init
    python -m cwm.stage1.extract_cls --task wall --tag cls_wall --shard 0 --nshards 2 --device cuda:0
    python -m cwm.stage1.extract_cls --task wall --tag cls_wall --finalize --nshards 2
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from cwm.stage1 import data as D
from cwm.stage1.extract import EpisodeFrames
from cwm.stage2 import data as D2

KEY = "x_norm_clstoken"


def marker(tag, shard, nshards):
    return os.path.join(D2.codes_dir(tag), f"done_{shard}of{nshards}")


def init(task, tag):
    os.makedirs(D2.codes_dir(tag), exist_ok=True)
    for split in ("train", "val"):
        index = torch.load(D.index_path(task, split))
        n = int(sum(index["lens"]))
        assert n == len(index["episode"]), (n, len(index["episode"]))
        mm = np.lib.format.open_memmap(D2.codes_path(tag, split), mode="w+", dtype=np.float16, shape=(n, 1, 384))
        del mm
        print(f"[init] {task} {split}: {n} frames -> {D2.codes_path(tag, split)}", flush=True)


def run_shard(task, tag, shard, nshards, device, workers):
    splits = D.build_datasets(task, transform=D.official_transform())
    enc = D.official_encoder(device, feature_key=KEY)
    for split, (ds, eps) in splits.items():
        index = torch.load(D.index_path(task, split))
        assert index["eps"] == list(eps), "episode order differs from the cache layout"
        mm = np.load(D2.codes_path(tag, split), mmap_mode="r+")
        loader = torch.utils.data.DataLoader(
            EpisodeFrames(ds, eps, index["starts"], shard, nshards), batch_size=None, shuffle=False,
            num_workers=workers,
        )
        frames, t0 = 0, time.time()
        for k, (s, vis) in enumerate(loader):
            out = []
            with torch.no_grad():
                for chunk in vis.split(256):
                    out.append(enc(chunk.to(device, non_blocking=True)).to(torch.float16).cpu())
            f = torch.cat(out).numpy()
            assert f.shape[1:] == (1, 384), f.shape
            mm[int(s): int(s) + f.shape[0]] = f
            frames += f.shape[0]
            if k % 500 == 0:
                print(f"[{task} {split} shard {shard}/{nshards}] episode {k}/{len(loader)} "
                      f"frames {frames} {frames / max(1e-6, time.time() - t0):.0f} fps", flush=True)
        mm.flush()
        del mm
        print(f"[{task} {split} shard {shard}/{nshards}] done: {frames} frames in {time.time() - t0:.0f} s", flush=True)
    open(marker(tag, shard, nshards), "w").write("ok\n")


def finalize(task, tag, nshards):
    """Check that every shard finished and no row is empty, then write meta.json."""
    missing = [s for s in range(nshards) if not os.path.exists(marker(tag, s, nshards))]
    assert not missing, f"shards not finished: {missing}"
    meta = dict(task=task, tag=tag, ckpt=None, stage1_step=None, stage1_cfg=None, tokens=1, token_dim=384,
                source=f"DINOv2 {D.ENCODER} {KEY} (official wrapper, strict float32)",
                precision="float32 compute, float16 stored")
    for split in ("train", "val"):
        codes = np.load(D2.codes_path(tag, split), mmap_mode="r")
        n, sq, zero = codes.shape[0], 0.0, 0
        for i in range(0, n, 65536):
            x = torch.from_numpy(np.asarray(codes[i: i + 65536]).astype(np.float32))
            sq += float(x.pow(2).mean(dim=(1, 2)).sum())
            zero += int((x.abs().amax(dim=(1, 2)) == 0).sum())
        assert zero == 0, f"{split}: {zero} rows were never written"
        meta[f"frames_{split}"] = n
        meta[f"mean_square_{split}"] = sq / n
        print(f"[finalize] {task} {split}: {n} frames, mean square {sq / n:.4f}, no empty rows", flush=True)
    json.dump(meta, open(os.path.join(D2.codes_dir(tag), "meta.json"), "w"), indent=2)
    print("[saved] " + D2.codes_dir(tag), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=D.TASKS)
    ap.add_argument("--tag", required=True, help="name of the code cache")
    ap.add_argument("--init", action="store_true", help="create the empty cache files")
    ap.add_argument("--finalize", action="store_true", help="check the shards and write meta.json")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    D.strict_float32()
    if a.init:
        init(a.task, a.tag)
    elif a.finalize:
        finalize(a.task, a.tag, a.nshards)
    else:
        run_shard(a.task, a.tag, a.shard, a.nshards, a.device, a.workers)
