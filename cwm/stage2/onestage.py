"""One-stage world model: a compressor trained end to end through the JEPA-WM predictor.

Features [256, 384] -> compressor -> code [K, d] -> linear lift to width 384 -> JEPA-WM predictor (K tokens, laid out
as sqrt(K) x sqrt(K)) -> output head -> next-frame features [256, 384]. The loss is the official Stage 2 loss on the
predicted features in raw DINOv2 units; a rollout step re-encodes the predicted frame as its next context frame.
"""
import math

import torch
import torch.nn as nn

from cwm.stage1.model import Compressor, Decoder, Stage1Config
from cwm.stage2.model import build_world_model, to_grid

WIDTH = 384            # token width of the predictor's input and output (that of the patch model)
N_PATCH, FEAT = 256, 384


def _init(m):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


class OneStage(nn.Module):
    """Compressor (Stage 1 architecture, unit-RMS codes), lift, JEPA-WM predictor, output head (Stage 1 decoder)."""

    def __init__(self, k, d, action_dim, proprio_dim, device, depth=4):
        super().__init__()
        self.k, self.d, self.grid = k, d, int(round(math.sqrt(k)))
        assert self.grid ** 2 == k, "the predictor lays tokens out on a square grid"
        self.compressor = Compressor(Stage1Config(num_registers=k, code_dim=d, depth=depth, code_norm="rms"))
        self.lift = nn.Linear(d, WIDTH)
        self.head = Decoder(Stage1Config(num_registers=k, code_dim=WIDTH, depth=depth))
        for mod in (self.compressor, self.lift, self.head):           # as Stage1AE; the predictor keeps its own init
            mod.apply(_init)
        for p in (self.compressor.pos, self.compressor.registers, self.head.slot, self.head.queries):
            nn.init.trunc_normal_(p, std=0.02)
        self.register_buffer("feat_mean", torch.zeros(FEAT))           # feature statistics of the training split
        self.register_buffer("feat_std", torch.ones(FEAT))
        self.wm = build_world_model(k, WIDTH, action_dim, proprio_dim, device)
        self.to(device)

    def new_parts(self):
        """The modules besides the official predictor and proprio encoder (given to init_opt as its 'encoder')."""
        return nn.ModuleDict({"compressor": self.compressor, "lift": self.lift, "head": self.head})

    # ---- frames <-> codes <-> predictions ------------------------------------------------------------------------
    def encode_flat(self, f):
        """[N, 256, 384] raw features -> [N, K, d] codes."""
        return self.compressor((f.float() - self.feat_mean) / self.feat_std)

    def encode(self, feats):
        """[B, T, 256, 384] raw features -> [B, T, K, d] codes."""
        b, t = feats.shape[:2]
        return self.encode_flat(feats.reshape(b * t, N_PATCH, FEAT)).reshape(b, t, self.k, self.d)

    def lift_grid(self, z):
        """[B, T, K, d] codes -> [B, T, 1, g, g, 384] predictor input."""
        return to_grid(self.lift(z), self.grid)

    def head_flat(self, h):
        """[N, K, 384] predictor outputs -> [N, 256, 384] predicted raw features."""
        return self.head(h).float() * self.feat_std + self.feat_mean

    def head_features(self, hv):
        """[B, T, 1, g, g, 384] predictor outputs -> [B, T, 256, 384] predicted raw features."""
        b, t = hv.shape[:2]
        return self.head_flat(hv.reshape(b * t, self.k, WIDTH)).reshape(b, t, N_PATCH, FEAT)

    def feat_grid(self, f):
        """[B, T, 256, 384] -> [B, T, 1, g, g, 256 * 384 / g^2]. The official compute_loss keeps the g x g layout of
        the codes and its L2 terms are element means, so this grouping does not change them."""
        return f.reshape(f.shape[0], f.shape[1], 1, self.grid, self.grid, -1)


def onestage_loss(m, feats, actions, proprio, rollout_steps=2, ctxt_window=3, prefix=None):
    """The official training loss (cwm.stage2.model.training_loss) with predicted features scored against the true
    ones. feats [B, F, 256, 384] raw; actions [B, F, A]; proprio [B, F, P] normalized."""
    wm = m.wm
    z = m.encode(feats)
    prop = wm.encode_proprio(proprio)
    act = wm.encode_act(actions)
    hv, _, pp = wm.forward_pred(m.lift_grid(z), act, prop)
    pred = m.head_features(hv[:, :-1])                                 # predictions of frames 1 .. F-1
    tf = wm.compute_loss(m.feat_grid(pred), pp[:, :-1], m.feat_grid(feats[:, 1:]), prop[:, 1:], shift=0)
    loss = tf["loss"] / (rollout_steps + 1)
    out = {"tf_visual": tf["visual_l2_loss"].detach(), "tf_proprio": tf["proprio_l2_loss"].detach()}
    if rollout_steps > 1:
        t = int(torch.randint(feats.shape[1] - rollout_steps, size=(1,))) if prefix is None else prefix
        z_ctx = torch.cat([z[:, :t + 1], m.encode(pred[:, t:t + 1])], 1)      # true codes 0..t, re-encoded F^_{t+1}
        p_ctx = torch.cat([prop[:, :t + 1], pp[:, t:t + 1]], 1)               # proprio_rollout_mode predict_proprio
        a_ctx = act[:, :t + 2]
        rv, rp = [], []
        for h in range(rollout_steps - 1):
            hv_r, _, pp_r = wm.forward_pred(m.lift_grid(z_ctx[:, -ctxt_window:].detach()), a_ctx[:, -ctxt_window:],
                                            p_ctx[:, -ctxt_window:].detach())
            f_r = m.head_features(hv_r[:, -1:])                               # prediction of frame t + 2 + h
            j = t + 2 + h
            ro = wm.compute_loss(m.feat_grid(f_r), pp_r[:, -1:], m.feat_grid(feats[:, j:j + 1]), prop[:, j:j + 1],
                                 shift=0)
            loss = loss + ro["loss"] / rollout_steps                          # official weight 1 / (steps - 1 + 1)
            rv.append(ro["visual_l2_loss"].detach())
            rp.append(ro["proprio_l2_loss"].detach())
            if h + 1 < rollout_steps - 1:
                z_ctx = torch.cat([z_ctx.detach(), m.encode(f_r).detach()], 1)
                p_ctx = torch.cat([p_ctx.detach(), pp_r[:, -1:]], 1)
                a_ctx = torch.cat([a_ctx, act[:, j:j + 1]], 1)
        out["roll_visual"] = torch.stack(rv).mean()
        out["roll_proprio"] = torch.stack(rp).mean()
    out["loss"] = loss
    return out


@torch.no_grad()
def open_loop_error(m, feats, actions, proprio, context=2, ctxt_window=3):
    """Roll out from `context` true frames on actions only, re-encoding every predicted frame as the planner does.
    Returns per-step mean squared errors (raw feature units) of the predictions and of repeating the last true frame."""
    wm = m.wm
    prop = wm.encode_proprio(proprio)
    act = wm.encode_act(actions)
    z = m.encode(feats[:, :context])
    p_ctx = prop[:, :context]
    preds = []
    for s in range(feats.shape[1] - context):
        a_ctx = act[:, :context + s]
        hv, _, pp = wm.forward_pred(m.lift_grid(z[:, -ctxt_window:]), a_ctx[:, -ctxt_window:], p_ctx[:, -ctxt_window:])
        f_next = m.head_features(hv[:, -1:])
        preds.append(f_next.float())
        z = torch.cat([z, m.encode(f_next)], 1)
        p_ctx = torch.cat([p_ctx, pp[:, -1:]], 1)
    pred = torch.cat(preds, 1)
    true = feats[:, context:].float()
    last = feats[:, context - 1:context].float()
    dims = (0, 2, 3)
    return ((pred - true) ** 2).mean(dim=dims), ((last - true) ** 2).mean(dim=dims)


def state(m):
    """Every weight of the model, by part (predictor and proprio encoder under the keys Stage 2 uses)."""
    return dict(predictor=m.wm.predictor.state_dict(), proprio_encoder=m.wm.proprio_encoder.state_dict(),
                compressor=m.compressor.state_dict(), lift=m.lift.state_dict(), head=m.head.state_dict(),
                feat_mean=m.feat_mean.cpu(), feat_std=m.feat_std.cpu())


def load_state(m, ck):
    from cwm.stage2.model import clean_state_dict, load_weights
    load_weights(m.wm, ck)                                                 # predictor (strict) + proprio encoder
    for name in ("compressor", "lift", "head"):
        getattr(m, name).load_state_dict(clean_state_dict(ck[name]))
    m.feat_mean.copy_(ck["feat_mean"])
    m.feat_std.copy_(ck["feat_std"])


def load_onestage(path, device, action_dim=None, proprio_dim=None):
    """A saved one-stage model (last.pt of cwm.stage2.train_onestage), in eval mode."""
    ck = torch.load(path, map_location="cpu")
    dims = ck["dims"]
    assert action_dim in (None, dims["action_dim"]) and proprio_dim in (None, dims["proprio_dim"]), (dims, action_dim,
                                                                                                    proprio_dim)
    m = OneStage(dims["tokens"], dims["token_dim"], dims["action_dim"], dims["proprio_dim"], device,
                 depth=dims.get("depth", 4))
    load_state(m, ck)
    return m.eval(), ck
