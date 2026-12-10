"""Checks of the one-stage model on validation windows of a task (one GPU): the loss equals a written-out computation,
gradients reach every part, the first open-loop step equals the teacher-forced prediction, init_opt holds every
parameter once, save and load keep the loss, the planner's unroll (cwm.plan.wm_onestage) equals a written-out
re-encoding rollout, and 60 steps on one batch lower the loss.

    python -B -m cwm.stage2.tests_onestage TASK K D
"""
import os
import sys
import tempfile

import torch
from tensordict import TensorDict

from cwm.stage1 import data as D
from cwm.stage2 import data as D2
from cwm.stage2.model import set_attention
from cwm.stage2.onestage import OneStage, load_onestage, onestage_loss, open_loop_error, state


def check(name, ok, info=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name} {info}", flush=True)
    if not ok:
        sys.exit(1)


def new_model():
    m = OneStage(k, d, val_w.action_dim, val_w.proprio_dim, dev)
    m.feat_mean.copy_(stats["mean"].to(m.feat_mean))
    m.feat_std.copy_(stats["std"].to(m.feat_std))
    return m


def optimizer(m, lr=1e-3):
    from app.vjepa_wm.utils import init_opt
    return init_opt(m.wm.predictor, m.wm.action_encoder, proprio_encoder=m.wm.proprio_encoder, encoder=m.new_parts(),
                    iterations_per_epoch=100, start_lr=lr, ref_lr=lr, final_lr=lr, warmup=0, num_epochs=1,
                    freeze_encoder=False, use_radamw=False, weight_decay=1e-7, final_weight_decay=1e-6,
                    mixed_precision=True, ipe_scale=1.0, betas=(0.9, 0.999), eps=1e-8)


task, k, d = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
dev = "cuda:0"
set_attention("fast")
torch.manual_seed(0)
stats = torch.load(D.stats_path(task))
val_w = D2.Windows(task, "val")
long_w = D2.Windows(task, "val", num_frames=8)
lat = D2.open_latents("patch", task, "val")
feats, act, prop = next(iter(D2.loader(val_w, lat, 8, shuffle=True, seed=1, workers=0, drop_last=False, limit=8)))
feats, act, prop = feats.to(dev).float(), act.to(dev), prop.to(dev)
m = new_model().eval()
print(f"[check] {task}: code {k} x {d}, windows {tuple(feats.shape)}, actions {tuple(act.shape)}, proprio "
      f"{tuple(prop.shape)}", flush=True)


def hand(prefix):
    wm = m.wm
    z = m.encode(feats)
    pe, ae = wm.encode_proprio(prop), wm.encode_act(act)
    hv, _, pp = wm.forward_pred(m.lift_grid(z), ae, pe)
    pred = m.head_features(hv[:, :-1])
    tf_v = (pred - feats[:, 1:]).pow(2).mean()
    tf_p = (pp[:, :-1].float() - pe[:, 1:].float()).pow(2).mean()
    t = prefix
    zc = torch.cat([z[:, :t + 1], m.encode(pred[:, t:t + 1])], 1)[:, -3:]
    pc = torch.cat([pe[:, :t + 1], pp[:, t:t + 1]], 1)[:, -3:]
    hv2, _, pp2 = wm.forward_pred(m.lift_grid(zc), ae[:, :t + 2][:, -3:], pc)
    f2 = m.head_features(hv2[:, -1:])
    r_v = (f2 - feats[:, t + 2:t + 3]).pow(2).mean()
    r_p = (pp2[:, -1:].float() - pe[:, t + 2:t + 3].float()).pow(2).mean()
    return (tf_v + tf_p) / 3 + (r_v + r_p) / 2, tf_v, r_v


with torch.no_grad():
    for prefix in (0, 1):
        out = onestage_loss(m, feats, act, prop, prefix=prefix)
        h, h_tf, h_ro = hand(prefix)
        rel = abs(float(out["loss"]) - float(h)) / max(1e-8, abs(float(h)))
        check(f"1. loss = hand computation, prefix {prefix}", rel < 1e-5,
              f"(loss {float(out['loss']):.6f}, hand {float(h):.6f}; tf_visual {float(out['tf_visual']):.5f} vs "
              f"{float(h_tf):.5f}; roll_visual {float(out['roll_visual']):.5f} vs {float(h_ro):.5f})")

m.train()
m.zero_grad()
onestage_loss(m, feats, act, prop, prefix=1)["loss"].backward()
for name, mod in [("compressor", m.compressor), ("lift", m.lift), ("predictor", m.wm.predictor),
                  ("proprio encoder", m.wm.proprio_encoder), ("output head", m.head)]:
    g = sum(float(p.grad.abs().sum()) for p in mod.parameters() if p.grad is not None)
    check(f"2. gradient reaches the {name}", g > 0, f"(sum |grad| {g:.3g})")
m.zero_grad()
m.eval()

with torch.no_grad():
    lf, la, lp = next(iter(D2.loader(long_w, lat, 4, shuffle=True, seed=2, workers=0, drop_last=False, limit=4)))
    lf, la, lp = lf.to(dev).float(), la.to(dev), lp.to(dev)
    e, c = open_loop_error(m, lf, la, lp, context=2)
    wm = m.wm
    hv, _, _ = wm.forward_pred(m.lift_grid(m.encode(lf[:, :4])), wm.encode_act(la[:, :4]), wm.encode_proprio(lp[:, :4]))
    first = (m.head_features(hv[:, 1:2]) - lf[:, 2:3]).pow(2).mean()
    rel = abs(float(first) - float(e[0])) / float(e[0])
    check("3. first open-loop step = teacher-forced prediction of that frame", rel < 1e-3,
          f"({float(e[0]):.6f} vs {float(first):.6f}; untrained 6-step error / copy: "
          f"{[round(float(x), 2) for x in (e / c)]})")

opt = optimizer(m)[0]
ids = [id(p) for g in opt.param_groups for p in g["params"]]
allp = {id(p) for p in m.parameters() if p.requires_grad}
check("4. the optimizer holds every parameter exactly once", len(ids) == len(set(ids)) and set(ids) == allp,
      f"({len(ids)} tensors, {sum(p.numel() for g in opt.param_groups for p in g['params']):,} numbers; model "
      f"{len(allp)} tensors)")

path = os.path.join(tempfile.mkdtemp(), "onestage_test.pt")
w = state(m)
w.update(dims=dict(tokens=k, token_dim=d, depth=4, width=384, action_dim=val_w.action_dim,
                   proprio_dim=val_w.proprio_dim))
torch.save(w, path)
m2, _ = load_onestage(path, dev)
with torch.no_grad():
    l1 = float(onestage_loss(m, feats, act, prop, prefix=0)["loss"])
    l2 = float(onestage_loss(m2, feats, act, prop, prefix=0)["loss"])
check("5. save -> load_onestage gives the identical loss", l1 == l2, f"({l1:.6f} vs {l2:.6f})")

from cwm.plan.wm_onestage import OneStageWM  # noqa: E402

pw = OneStageWM(m2, val_w.action_dim, None, None, torch.zeros(val_w.proprio_dim), torch.ones(val_w.proprio_dim),
                cost="features", ctxt_window=2)
with torch.no_grad():
    T, B = 5, lf.shape[0]
    ctx_f = lf[0:1, :1]                                        # one observation, B candidate action sequences
    pe1 = m.wm.encode_proprio(lp[0:1, :1])
    cand = la[:, :T]                                           # [B, T, A]
    ae = m.wm.encode_act(cand)
    zc = m.encode(ctx_f).expand(B, -1, -1, -1)
    pc = pe1.expand(B, *pe1.shape[1:])
    for h in range(T):
        hv, _, pp = m.wm.forward_pred(m.lift_grid(zc[:, -2:]), ae[:, :h + 1][:, -2:], pc[:, -2:])
        f = m.head_features(hv[:, -1:])
        zc = torch.cat([zc, m.encode(f)], 1)
        pc = torch.cat([pc, pp[:, -1:]], 1)
    hand_last = f[:, 0]
    ctxt = TensorDict({"visual": ctx_f.reshape(1, 1, 1, 16, 16, 384), "proprio": pe1}, device=ctx_f.device)
    out = pw.unroll(ctxt, cand.permute(1, 0, 2))
    got = out["visual"][0, :, 0].reshape(B, 256, 384)
    err = float((got - hand_last).abs().max())
    scale = float(hand_last.abs().mean())
    check("6. planner unroll = hand re-encoding rollout", err < 1e-4 * max(1.0, scale) and
          tuple(out["visual"].shape) == (1, B, 1, 16, 16, 384) and out["proprio"].shape[0] == T + 1,
          f"(max |diff| {err:.3g}, mean |value| {scale:.3g}; visual {tuple(out['visual'].shape)}, proprio "
          f"{tuple(out['proprio'].shape)})")

m3 = new_model().train()
opt, scaler, _, _ = optimizer(m3)
losses = []
for i in range(60):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = onestage_loss(m3, feats, act, prop)
    scaler.scale(out["loss"]).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(m3.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    opt.zero_grad()
    losses.append(float(out["loss"]))
check("7. 60 steps on one batch lower the loss", losses[-1] < 0.8 * losses[0],
      f"({losses[0]:.4f} -> {losses[-1]:.4f}; max memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB)")
print(f"[check] {task}: ALL CHECKS PASSED", flush=True)
