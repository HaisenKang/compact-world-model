"""Stage 2 training windows, sliced as the official TrajSlicerDataset slices them.

A window is NUM_FRAMES frames, FRAMESKIP apart, from one episode. Each frame carries the FRAMESKIP actions that follow
it, concatenated, and its proprioception, both normalized as in the official dataset classes. Windows index rows of
the feature cache, so patch features and codes are read with the same indices.

    python -m cwm.stage2.data --task pusht        # writes traj_{train,val}.pt next to the feature cache
"""
import argparse
import os

import numpy as np
import torch

from cwm.stage1 import data as D

NUM_FRAMES = 4       # num_hist 3 + num_pred 1 in the released configs
FRAMESKIP = 5        # frameskip in the released configs


def traj_path(task, split):
    return os.path.join(D.cache_dir(task), f"traj_{split}.pt")


def codes_dir(tag):
    return os.path.join(D.WORK, "codes", tag)


def codes_path(tag, split):
    return os.path.join(codes_dir(tag), f"codes_{split}.npy")


def export_traj(task):
    """Write the normalized actions and proprioception of every cached frame, row-aligned with the cache."""
    splits = D.build_datasets(task, transform=None)
    fix = os.path.join(D.cache_dir(task), "true_positions.pt")
    for split, (ds, eps) in splits.items():
        index = torch.load(D.index_path(task, split))
        assert index["eps"] == list(eps), "episode order differs from the cache layout"
        lens = index["lens"]
        actions = torch.cat([ds.actions[e, :n].float() for e, n in zip(eps, lens)])
        proprio = torch.cat([ds.proprios[e, :n].float() for e, n in zip(eps, lens)])
        proprio_mean, proprio_std = ds.proprio_mean.float(), ds.proprio_std.float()
        source = "dataset"
        if task == "wall" and os.path.exists(fix):
            # Wall: the stored positions drift from the images, so use the positions measured from the images
            # (stage1/wall_fix.py), normalized like the official class: mean and std over all episodes and steps
            pos = torch.load(fix)["positions"].float()            # [episodes, 50, 2]
            assert ds.proprios.shape[-1] == 2 and pos.shape[0] == ds.proprios.shape[0]
            proprio_mean, proprio_std = pos.mean(dim=(0, 1)), pos.std(dim=(0, 1))
            proprio = torch.cat([(pos[e, :n] - proprio_mean) / proprio_std for e, n in zip(eps, lens)])
            source = "measured from the images"
        assert actions.shape[0] == proprio.shape[0] == int(sum(lens))
        torch.save(
            dict(task=task, split=split, actions=actions, proprio=proprio,
                 action_mean=ds.action_mean.float(), action_std=ds.action_std.float(),
                 proprio_mean=proprio_mean, proprio_std=proprio_std, proprio_source=source,
                 state_mean=ds.state_mean.float(), state_std=ds.state_std.float()),
            traj_path(task, split),
        )
        print(f"[traj] {task} {split}: frames {actions.shape[0]}, action dim {actions.shape[1]}, "
              f"proprio dim {proprio.shape[1]} ({source}); action mean {ds.action_mean.tolist()} "
              f"std {ds.action_std.tolist()}; proprio mean {proprio_mean.tolist()} std {proprio_std.tolist()}",
              flush=True)


class Windows:
    """All windows of one split. `first[w]` is the cache row of the first frame of window w."""

    def __init__(self, task, split, num_frames=NUM_FRAMES, frameskip=FRAMESKIP):
        index = torch.load(D.index_path(task, split))
        traj = torch.load(traj_path(task, split))
        self.task, self.split = task, split
        self.num_frames, self.frameskip = num_frames, frameskip
        span = num_frames * frameskip
        # official TrajSlicerDataset: starts 0 .. T - num_frames * frameskip, for every episode
        first = [s + np.arange(max(0, n - span + 1)) for s, n in zip(index["starts"], index["lens"])]
        self.first = np.concatenate(first).astype(np.int64)
        self.frame_offsets = np.arange(num_frames) * frameskip
        self.action_offsets = np.arange(span)
        self.actions, self.proprio = traj["actions"], traj["proprio"]
        self.action_dim = self.actions.shape[1] * frameskip      # per frame, concatenated
        self.proprio_dim = self.proprio.shape[1]
        self.state = index["state"]
        self.meta = {k: v for k, v in traj.items() if k not in ("actions", "proprio")}

    def __len__(self):
        return len(self.first)

    def rows(self, w):
        """Cache rows of the frames of windows w: [n, num_frames]."""
        return self.first[np.asarray(w)][:, None] + self.frame_offsets[None]

    def get(self, w):
        """Actions [n, num_frames, frameskip * action_dim] and proprioception [n, num_frames, P]."""
        w = np.asarray(w)
        a = self.actions[torch.from_numpy(self.first[w][:, None] + self.action_offsets[None])]
        a = a.reshape(len(w), self.num_frames, -1)
        p = self.proprio[torch.from_numpy(self.rows(w))]
        return a, p


def open_latents(kind, task, split, tag=None):
    """Per-frame latents, row-aligned with the cache: patch features [N, 256, 384] as a memory map, or the codes
    [N, K, d] of cache `tag` as an array."""
    if kind == "patch":
        return np.load(D.feats_path(task, split), mmap_mode="r")
    return np.load(codes_path(tag, split))


class WindowBatches(torch.utils.data.Dataset):
    """One item is one batch: latents [B, F, K, d] float16, actions [B, F, A], proprio [B, F, P].
    With shuffle, the window order depends on (seed, epoch)."""

    def __init__(self, windows, latents, batch, shuffle, seed=0, epoch=0, drop_last=True, limit=None, start=0):
        self.windows, self.latents, self.batch, self.start = windows, latents, batch, start
        n = len(windows)
        if shuffle:
            order = np.random.default_rng([seed, epoch]).permutation(n)
        else:
            order = np.arange(n)
        if limit is not None:
            order = order[:limit]
        nb = len(order) // batch if drop_last else -(-len(order) // batch)
        self.order, self.nb = order, nb

    def __len__(self):
        return self.nb - self.start

    def __getitem__(self, b):
        b = b + self.start                 # skip the batches of this epoch done before a restart
        w = np.sort(self.order[b * self.batch: (b + 1) * self.batch])
        rows = self.windows.rows(w)
        flat = rows.reshape(-1)
        srt = np.argsort(flat, kind="stable")          # read rows in increasing order (fast on a memory map)
        lat = np.empty((len(flat),) + self.latents.shape[1:], dtype=self.latents.dtype)
        lat[srt] = self.latents[flat[srt]]
        lat = torch.from_numpy(lat).view(len(w), rows.shape[1], *self.latents.shape[1:])
        a, p = self.windows.get(w)
        return lat, a, p


def loader(windows, latents, batch, shuffle, seed=0, epoch=0, workers=4, drop_last=True, limit=None, start=0):
    ds = WindowBatches(windows, latents, batch, shuffle, seed, epoch, drop_last, limit, start)
    return torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=workers,
                                       pin_memory=True, prefetch_factor=4 if workers else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=D.TASKS)
    export_traj(ap.parse_args().task)
