"""Cache the frozen DINOv2 patch features of every frame of a task.

Frames go through the official dataset class, transform and encoder wrapper in strict float32. One float16 row per
frame in feats_{train,val}.npy; index_{split}.pt holds the episode id, time step and simulator state of every row.

    python -m cwm.stage1.extract --task point_maze --init          # lay out the cache files
    python -m cwm.stage1.extract --task point_maze --shard 0 --nshards 4 --device cuda:0
"""
import argparse
import os
import time

import numpy as np
import torch

from cwm.stage1 import data as D


def init(task):
    splits = D.build_datasets(task, transform=None)
    os.makedirs(D.cache_dir(task), exist_ok=True)
    for split, (ds, eps) in splits.items():
        lens = [int(ds.get_seq_length(e)) for e in eps]
        n = int(sum(lens))
        episode = torch.cat([torch.full((length,), e, dtype=torch.long) for e, length in zip(eps, lens)])
        t = torch.cat([torch.arange(length) for length in lens])
        state = torch.cat([ds.states[e, :length].float() for e, length in zip(eps, lens)])
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(int).tolist()
        mm = np.lib.format.open_memmap(D.feats_path(task, split), mode="w+", dtype=np.float16, shape=(n, 256, 384))
        del mm
        torch.save(
            dict(task=task, split=split, episode=episode, t=t, state=state, eps=list(eps), lens=lens,
                 starts=starts, encoder=D.ENCODER, feature_key=D.FEATURE_KEY, data_aug=D.DATA_AUG,
                 data_seed=D.DATA_SEED, split_ratio=D.SPLIT_RATIO, precision="float32, TF32 off"),
            D.index_path(task, split),
        )
        print(f"[init] {task} {split}: episodes {len(eps)}, frames {n}, state dim {state.shape[-1]}, "
              f"cache {n * 256 * 384 * 2 / 2**30:.1f} GB", flush=True)


class EpisodeFrames(torch.utils.data.Dataset):
    """One item = all frames of one episode, already transformed: (first row, [T, 3, 224, 224])."""

    def __init__(self, ds, eps, starts, shard, nshards):
        self.ds = ds
        self.items = [(e, s) for i, (e, s) in enumerate(zip(eps, starts)) if i % nshards == shard]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        e, s = self.items[i]
        return s, self.ds[e][0]["visual"]


def run_shard(task, shard, nshards, device, workers):
    splits = D.build_datasets(task, transform=D.official_transform())
    enc = D.official_encoder(device)
    for split, (ds, eps) in splits.items():
        index = torch.load(D.index_path(task, split))
        assert index["eps"] == list(eps), "episode order differs from the cache layout"
        mm = np.load(D.feats_path(task, split), mmap_mode="r+")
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
            assert f.shape[1:] == (256, 384), f.shape
            mm[int(s): int(s) + f.shape[0]] = f
            frames += f.shape[0]
            if k % 500 == 0:
                print(f"[{task} {split} shard {shard}/{nshards}] episode {k}/{len(loader)} "
                      f"frames {frames} {frames / max(1e-6, time.time() - t0):.0f} fps", flush=True)
        mm.flush()
        del mm
        print(f"[{task} {split} shard {shard}/{nshards}] done: {frames} frames in {time.time() - t0:.0f} s", flush=True)
    open(os.path.join(D.cache_dir(task), f"done_{shard}of{nshards}"), "w").write("ok\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=D.TASKS)
    ap.add_argument("--init", action="store_true", help="create the empty cache files and the index")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    D.strict_float32()
    if a.init:
        init(a.task)
    else:
        run_shard(a.task, a.shard, a.nshards, a.device, a.workers)
