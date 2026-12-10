"""MAGE VQGAN token ids of every frame (the CompACT decoder's targets), row-aligned with the feature cache.

Frames of the official dataset class (0..1, 224 x 224) are resized to 256 x 256 as in the release (bicubic with
antialias), clamped to 0..1 and encoded by the release's frozen MAGE VQGAN under bf16 autocast, as the release encodes
its targets: 256 ids from 1,024 codes, stored as uint16 [N, 256] in $CWM_WORK/cache/<task>/mage_ids_{train,val}.npy.
--check N decodes N validation frames and writes their PSNR to mage_check.json.

    python -m cwm.compact.mage_ids --task pusht [--device cuda:0] [--check 64]
"""
import contextlib
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import cwm.compact.model  # noqa: F401  (puts the CompACT repository on sys.path)
from cwm.compact.frames import EpisodeFrames
from cwm.stage1 import data as D
from token_distill.mage_vqgan.model import Decoder, Encoder
from token_distill.mage_vqgan.vqgan import VQModel

CKPT = os.environ.get("MAGE_CKPT", "./vqgan_jax_strongaug.ckpt")    # the MAGE VQGAN checkpoint used by the release
ARCH = dict(ch=128, out_ch=3, ch_mult=[1, 1, 2, 2, 4], num_res_blocks=2, attn_resolutions=[16], dropout=0.0,
            in_channels=3, resolution=256, z_channels=256, double_z=False)


def ids_path(task, split):
    return os.path.join(D.cache_dir(task), f"mage_ids_{split}.npy")


def load_mage(device):
    vq = VQModel(Encoder(**ARCH), Decoder(**ARCH), n_embed=1024, embed_dim=256, ckpt_path=CKPT)
    for p in vq.parameters():
        p.requires_grad = False
    return vq.to(device).eval()


PRECISION = "bf16"


def to256(x):
    return F.interpolate(x, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)


@torch.no_grad()
def encode_ids(vq, x):
    """x [B, 3, 256, 256] in 0..1 -> ids [B, 256] (int64)."""
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if PRECISION == "bf16" else contextlib.nullcontext()
    with ctx:
        _, _, _, info = vq.encode(x)
    return info[2].reshape(x.shape[0], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=D.TASKS)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=128, help="frames per VQGAN call")
    ap.add_argument("--check", type=int, default=64, help="validation frames to decode for the PSNR check (0: none)")
    ap.add_argument("--precision", default="bf16", choices=["bf16", "tf32", "fp32"],
                    help="bf16 autocast (as the release, default), tf32, or strict float32")
    ap.add_argument("--shard", type=int, default=0, help="this process encodes episodes k with k %% nshards == shard")
    ap.add_argument("--nshards", type=int, default=1, help="processes sharing a task; shard 0 merges and checks")
    a = ap.parse_args()
    if a.nshards > 1:
        return sharded(a)
    global PRECISION
    PRECISION = a.precision
    if a.precision == "fp32":
        D.strict_float32()
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    vq = load_mage(a.device)
    splits = D.build_datasets(a.task, transform=None)
    for split, (ds, eps) in splits.items():
        index = torch.load(D.index_path(a.task, split))
        assert index["eps"] == list(eps), "episode order differs from the cache layout"
        n = int(sum(index["lens"]))
        nf = np.load(D.feats_path(a.task, split), mmap_mode="r").shape[0]
        assert n == nf, (n, nf)
        path = ids_path(a.task, split)
        if os.path.exists(path):
            print(f"[mage_ids] {path} exists", flush=True)
            continue
        tmp = path + ".part.npy"
        mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint16, shape=(n, 256))
        loader = torch.utils.data.DataLoader(EpisodeFrames(ds, eps, index["starts"]), batch_size=None,
                                             shuffle=False, num_workers=a.workers)
        done, t0 = 0, time.time()
        for k, (s, vis) in enumerate(loader):
            s = int(s)
            for i in range(0, vis.shape[0], a.chunk):
                x = to256(vis[i: i + a.chunk].to(a.device, dtype=torch.float32))
                mm[s + i: s + i + x.shape[0]] = encode_ids(vq, x).to(torch.int32).cpu().numpy().astype(np.uint16)
            done += vis.shape[0]
            if k % 200 == 0:
                print(f"[mage_ids {a.task} {split}] episode {k}/{len(loader)}, {done} frames, "
                      f"{done / max(1e-6, time.time() - t0):.0f} fps", flush=True)
        assert done == n, (done, n)
        mm.flush()
        del mm
        os.replace(tmp, path)
        print(f"[mage_ids {a.task} {split}] {n} frames -> {path}", flush=True)
    if a.check:                                                # decode a few validation frames back to images
        ds, eps = splits["val"]
        index = torch.load(D.index_path(a.task, "val"))
        ids = np.load(ids_path(a.task, "val"), mmap_mode="r")
        x = to256(ds[eps[0]][0]["visual"][: a.check].to(a.device, dtype=torch.float32))
        s = int(index["starts"][0])
        stored = torch.from_numpy(ids[s: s + x.shape[0]].astype(np.int64)).to(a.device)
        same = float((stored == encode_ids(vq, x)).float().mean())
        rec = vq.decode_indices(stored).clamp(0, 1)
        mse = float((rec - x).pow(2).mean())
        out = dict(task=a.task, precision=a.precision, resize="bicubic antialias (release)", frames=int(x.shape[0]),
                   ids_match_recompute=same, psnr_db=10 * math.log10(1 / mse),
                   ids_used_val=int(len(np.unique(ids[:: max(1, len(ids) // 20000)]))))
        json.dump(out, open(os.path.join(D.cache_dir(a.task), "mage_check.json"), "w"), indent=2)
        print(f"[mage_ids check] {out}", flush=True)
    print("MAGE_IDS_DONE", flush=True)


def set_precision(p):
    global PRECISION
    PRECISION = p
    if p == "fp32":
        D.strict_float32()
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def sharded(a):
    """--nshards N: shard s encodes the episodes s, s + N, ... of each split into a full-size file of its own
    (<ids>.shard{s}of{N}.npy) and writes a .done marker; shard 0 waits for all markers, merges the episodes into the
    final file and runs the check of main()."""
    set_precision(a.precision)
    vq = load_mage(a.device)
    splits = D.build_datasets(a.task, transform=None)
    tag = f"shard{a.shard}of{a.nshards}"
    for split, (ds, eps) in splits.items():
        index = torch.load(D.index_path(a.task, split))
        assert index["eps"] == list(eps), "episode order differs from the cache layout"
        n = int(sum(index["lens"]))
        assert n == np.load(D.feats_path(a.task, split), mmap_mode="r").shape[0]
        path = ids_path(a.task, split)
        if os.path.exists(path):
            print(f"[mage_ids] {path} exists", flush=True)
            continue
        part, done = f"{path}.{tag}.npy", f"{path}.{tag}.done"
        if not os.path.exists(done):
            mm = np.lib.format.open_memmap(part, mode="w+", dtype=np.uint16, shape=(n, 256))
            mine = [k for k in range(len(eps)) if k % a.nshards == a.shard]
            sub = EpisodeFrames(ds, [eps[k] for k in mine], [index["starts"][k] for k in mine])
            loader = torch.utils.data.DataLoader(sub, batch_size=None, shuffle=False, num_workers=a.workers)
            cnt, t0 = 0, time.time()
            for j, (s, vis) in enumerate(loader):
                s = int(s)
                for i in range(0, vis.shape[0], a.chunk):
                    x = to256(vis[i: i + a.chunk].to(a.device, dtype=torch.float32))
                    mm[s + i: s + i + x.shape[0]] = encode_ids(vq, x).to(torch.int32).cpu().numpy().astype(np.uint16)
                cnt += vis.shape[0]
                if j % 200 == 0:
                    print(f"[mage_ids {a.task} {split} {tag}] episode {j}/{len(sub)}, {cnt} frames, "
                          f"{cnt / max(1e-6, time.time() - t0):.0f} fps", flush=True)
            mm.flush()
            del mm
            open(done, "w").write(f"{cnt}\n")
            print(f"[mage_ids {a.task} {split} {tag}] {cnt} frames done", flush=True)
        if a.shard != 0:
            continue
        marks = [f"{path}.shard{s}of{a.nshards}.done" for s in range(a.nshards)]
        while not all(os.path.exists(m) for m in marks):
            time.sleep(30)
        parts = [np.load(f"{path}.shard{s}of{a.nshards}.npy", mmap_mode="r") for s in range(a.nshards)]
        tmp = path + ".part.npy"
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint16, shape=(n, 256))
        total = 0
        for k, (st, ln) in enumerate(zip(index["starts"], index["lens"])):
            st, ln = int(st), int(ln)
            out[st: st + ln] = parts[k % a.nshards][st: st + ln]
            total += ln
        assert total == n, (total, n)
        out.flush()
        del out
        os.replace(tmp, path)
        print(f"[mage_ids {a.task} {split}] merged {a.nshards} shards: {n} frames -> {path}", flush=True)
    if a.shard == 0 and a.check:                             # check the first two validation episodes
        ds, eps = splits["val"]
        index = torch.load(D.index_path(a.task, "val"))
        ids = np.load(ids_path(a.task, "val"), mmap_mode="r")
        same, mse, frames = [], [], 0
        for k in range(min(2, len(eps))):
            x = to256(ds[eps[k]][0]["visual"][: a.check].to(a.device, dtype=torch.float32))
            s = int(index["starts"][k])
            stored = torch.from_numpy(ids[s: s + x.shape[0]].astype(np.int64)).to(a.device)
            same.append(float((stored == encode_ids(vq, x)).float().mean()))
            mse.append(float((vq.decode_indices(stored).clamp(0, 1) - x).pow(2).mean()))
            frames += int(x.shape[0])
        out = dict(task=a.task, precision=a.precision, resize="bicubic antialias (release)", shards=a.nshards,
                   frames=frames, ids_match_recompute_per_episode=same, psnr_db=10 * math.log10(1 / np.mean(mse)),
                   ids_used_val=int(len(np.unique(ids[:: max(1, len(ids) // 20000)]))))
        json.dump(out, open(os.path.join(D.cache_dir(a.task), "mage_check.json"), "w"), indent=2)
        print(f"[mage_ids check] {out}", flush=True)
    if a.shard == 0:
        print("MAGE_IDS_DONE", flush=True)


if __name__ == "__main__":
    main()
