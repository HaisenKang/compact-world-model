"""Checks of the CompACT port: FSQ values, indices and gradients; finite losses and gradients of the model; the
planner's encoder (encoder.pt) gives the training model's codes; the sampler returns valid ids; the MAGE VQGAN encodes
and decodes. --speed N times N training steps at batch 64 and reports the peak memory.

    python -m cwm.compact.tests [--device cuda:0] [--speed 50] [--no-mage]
"""
import argparse
import os
import tempfile
import time

import numpy as np
import torch

from cwm.compact.encoder import load_planning_encoder, save_encoder
from cwm.compact.fsq import FSQ
from cwm.compact.model import CFG, CompactModel, count


def check(name, ok, info=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}", flush=True)
    return ok


def test_fsq(device):
    q = FSQ([8, 8, 8, 5, 5, 5]).to(device)
    z = torch.randn(4096, 6, device=device) * 3
    codes, idx, commit = q(z)
    ok = True
    for c, L in enumerate(q.levels):
        vals = sorted(set(codes[:, c].tolist()))
        want = [(v - L // 2) / (L // 2) for v in range(L)]
        ok &= check(f"fsq level {L} values", all(abs(a - b) < 1e-6 for a, b in zip(vals, want)) and len(vals) == L,
                    str(vals))
    allidx = torch.arange(q.codebook_size, device=device)
    rt = q.codes_to_indices(q.indices_to_codes(allidx))
    ok &= check("fsq index round trip (64000 codes)", bool((rt == allidx).all()))
    ok &= check("fsq indices match codes", bool((q.indices_to_codes(idx) - codes).abs().max() < 1e-6))
    zz = torch.randn(8, 6, device=device, requires_grad=True)
    q(zz)[0].sum().backward()
    ok &= check("fsq straight-through gradient nonzero", bool(zz.grad.abs().sum() > 0))
    with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16):
        cb, _, _ = q(torch.randn(16, 6, device=device, dtype=torch.bfloat16))
    ok &= check("fsq keeps input dtype under autocast", cb.dtype == torch.bfloat16)
    ok &= check("fsq commit loss zero", float(commit.sum()) == 0.0)
    return ok


def test_model(device):
    torch.manual_seed(0)
    m = CompactModel(CFG).to(device)
    print(f"[params] encoder {count(m.qformer) / 1e6:.3f} M, decoder {count(m.tokenizer.decoder) / 1e6:.1f} M, "
          f"REPA head {count(m.repa) / 1e6:.2f} M", flush=True)
    f = torch.randn(2, 256, 384, device=device)
    ids = torch.randint(0, 1024, (2, 256), device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, parts = m.losses(f, ids)
    loss.backward()
    ok = check("losses finite", all(np.isfinite(v) for v in parts.values()), str(parts))
    ok &= check("gradients reach the encoder", m.qformer.query_tokens.grad is not None
                and float(m.qformer.query_tokens.grad.abs().sum()) > 0)
    m.eval()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "encoder.pt")
        save_encoder(p, m.qformer, CFG, 0)
        pe = load_planning_encoder(p, device)
        a, b = m.encode(f), pe.encode(f)
        ok &= check("planning encoder = training encoder", bool((a.float() - b).abs().max() < 1e-6),
                    f"shape {tuple(b.shape)}, cfg {pe.cfg.num_registers} x {pe.cfg.code_dim}")
    with torch.no_grad():
        out = m.reconstruct_ids(f)
    ok &= check("released sampler returns 256 ids", tuple(out.shape) == (2, 256) and int(out.min()) >= 0
                and int(out.max()) < 1024, f"{tuple(out.shape)} {out.dtype}")
    return ok


def test_mage(device):
    from cwm.compact.mage_ids import encode_ids, load_mage
    vq = load_mage(device)
    x = torch.rand(2, 3, 256, 256, device=device)
    ids = encode_ids(vq, x)
    rec = vq.decode_indices(ids)
    return check("mage ids and decode", tuple(ids.shape) == (2, 256) and tuple(rec.shape) == (2, 3, 256, 256)
                 and int(ids.max()) < 1024, f"{tuple(ids.shape)} {tuple(rec.shape)}")


def speed(device, n, task="point_maze"):
    from cwm.compact.mage_ids import ids_path
    from cwm.stage1 import data as D
    torch.backends.cuda.matmul.allow_tf32 = True
    m = CompactModel(CFG).to(device).train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.001)
    if os.path.exists(ids_path(task, "val")):
        f0 = torch.from_numpy(np.load(D.feats_path(task, "val"), mmap_mode="r")[:64].astype(np.float32))
        i0 = torch.from_numpy(np.load(ids_path(task, "val"), mmap_mode="r")[:64].astype(np.int64))
    else:
        f0, i0 = torch.randn(64, 256, 384), torch.randint(0, 1024, (64, 256))
    f0, i0 = f0.to(device), i0.to(device)
    torch.cuda.reset_peak_memory_stats(device)
    for k in range(n + 5):
        if k == 5:
            torch.cuda.synchronize(device)
            t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = m.losses(f0, i0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize(device)
    dt = (time.time() - t0) / n
    print(f"[speed] {1 / dt:.2f} it/s at batch 64 ({dt:.3f} s/step); 100k steps = {100000 * dt / 3600:.1f} h; "
          f"peak memory {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GiB; loss {float(loss):.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--speed", type=int, default=0, help="time this many training steps (0: skip)")
    ap.add_argument("--no-mage", action="store_true", help="skip the MAGE VQGAN check")
    a = ap.parse_args()
    ok = test_fsq(a.device)
    ok &= test_model(a.device)
    if not a.no_mage:
        ok &= test_mage(a.device)
    if a.speed:
        speed(a.device, a.speed)
    print("COMPACT_TESTS_" + ("PASS" if ok else "FAIL"), flush=True)


if __name__ == "__main__":
    main()
