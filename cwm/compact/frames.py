"""Frames of a task in the row order of the feature cache, and a cache of them as RES x RES uint8 RGB (default 128).

EpisodeFrames reads the frames of the official dataset class without the ViT transform (float 0..1, 224 x 224), one
episode at a time with its first cache row (cwm.compact.mage_ids uses it). The cache holds the frames resized by
resize() (antialiased bilinear) in $CWM_WORK/cache/<task>/frames<RES>_{train,val}.npy, row r being feature row r.

    python -m cwm.compact.frames --task point_maze [--res 128] [--device cuda:0]
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from cwm.stage1 import data as D

RES = 128


def frames_path(task, split, res=RES):
    return os.path.join(D.cache_dir(task), f"frames{res}_{split}.npy")


def resize(x, res=RES):
    """Float frames [N, 3, H, W] in 0..1 -> [N, 3, res, res] (antialiased bilinear)."""
    if tuple(x.shape[-2:]) == (res, res):
        return x
    return F.interpolate(x, size=(res, res), mode="bilinear", antialias=True, align_corners=False)


class EpisodeFrames(torch.utils.data.Dataset):
    """One item = all frames of one episode: (first cache row, float [T, 3, 224, 224] in 0..1)."""

    def __init__(self, ds, eps, starts):
        self.ds, self.items = ds, list(zip(eps, starts))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        e, s = self.items[i]
        return s, self.ds[e][0]["visual"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=D.TASKS)
    ap.add_argument("--res", type=int, default=RES, help="side of the stored frames")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    splits = D.build_datasets(a.task, transform=None)
    for split, (ds, eps) in splits.items():
        index = torch.load(D.index_path(a.task, split))
        assert index["eps"] == list(eps), "episode order differs from the cache layout"
        n = int(sum(index["lens"]))
        path = frames_path(a.task, split, a.res)
        if os.path.exists(path):
            print(f"[frames] {path} exists", flush=True)
            continue
        tmp = path + ".part.npy"
        mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(n, 3, a.res, a.res))
        loader = torch.utils.data.DataLoader(EpisodeFrames(ds, eps, index["starts"]), batch_size=None,
                                             shuffle=False, num_workers=a.workers)
        done, t0 = 0, time.time()
        for k, (s, vis) in enumerate(loader):
            x = resize(vis.to(a.device, dtype=torch.float32).clamp(0, 1), a.res)
            mm[int(s): int(s) + x.shape[0]] = (x * 255.0).round().to(torch.uint8).cpu().numpy()
            done += x.shape[0]
            if k % 200 == 0:
                print(f"[frames {a.task} {split}] episode {k}/{len(loader)}, {done} frames, "
                      f"{done / max(1e-6, time.time() - t0):.0f} fps", flush=True)
        assert done == n, (done, n)
        mm.flush()
        del mm
        os.replace(tmp, path)
        print(f"[frames {a.task} {split}] {n} frames -> {path} ({n * 3 * a.res * a.res / 2**30:.1f} GB)", flush=True)
    print("FRAMES_DONE", flush=True)


if __name__ == "__main__":
    main()
