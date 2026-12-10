"""Plug-in that lets the official JEPA-WMs evaluator plan with the one-stage model (cwm.stage2.onestage).

Loaded as model_kwargs.module_name = cwm.plan.wm_onestage (scripts/eval_onestage.sh). pretrain_kwargs: task, latent
onestage, stage2 (a cwm.stage2.train_onestage checkpoint), cost features (+fixcam on PointMaze). As in training, every
predicted frame is re-encoded as the next context code; the cost compares the last predicted features with the goal's.
"""
import types

import torch
from einops import rearrange
from tensordict import TensorDict

from app.vjepa_wm.modelcustom.simu_env_planning.vit_enc_preds import EncPredWM
from cwm.plan import wm as W
from cwm.stage1 import data as D
from cwm.stage2 import data as D2
from cwm.stage2.model import set_attention
from cwm.stage2.onestage import N_PATCH, WIDTH, load_onestage


class _Codec(torch.nn.Module):
    """The Stage 1 interface CompressedWM reads (the features cost never decodes a code)."""

    def __init__(self, m):
        super().__init__()
        self.m = m
        self.cfg = types.SimpleNamespace(num_registers=m.k, code_dim=m.d)
        self.feat_mean, self.feat_std = m.feat_mean, m.feat_std

    def encode(self, f):
        return self.m.encode_flat(f)


class OneStageWM(W.CompressedWM):
    def __init__(self, m, action_dim, preprocessor, dino, prop_mean, prop_std, cost="features", **kwargs):
        super().__init__(m.wm, action_dim, preprocessor, dino, _Codec(m), prop_mean, prop_std, cost=cost, **kwargs)
        assert self.cost == "features", "the one-stage model plans with the features cost only"
        self.os = m
        self._feat = None
        self.model.forward_pred = self._reencoding(self.model.forward_pred)

    def _reencoding(self, forward_pred):
        """forward_pred on codes: the predictor and output head give the newest frame's features (kept for the cost),
        and the compressor turns them into the code that EncPredWM.unroll appends as context."""
        g = self.grid_size

        @torch.no_grad()
        def fwd(vid, act, prop, debug=False):
            hv, rest, pp = forward_pred(self.os.lift(vid.float()), act, prop, debug=debug)
            last = rearrange(hv[:, -1:], "b t v h w d -> (b t v) (h w) d")
            feats = self.os.head_flat(last.float())                            # [B, 256, 384] raw features
            self._feat = feats
            z = self.os.encode_flat(feats)                                     # [B, K, d]
            return rearrange(z, "b (h w) d -> b 1 1 h w d", h=g, w=g).to(vid.dtype), rest, pp
        return fwd

    def unroll(self, z_ctxt, act_suffix=None, debug=False):
        vis = z_ctxt["visual"]                                                 # [b, tau, 1, 16, 16, 384] features
        b, tau = vis.shape[:2]
        g = self.grid_size
        with torch.no_grad():
            z = self.os.encode_flat(rearrange(vis, "b t v h w d -> (b t v) (h w) d").float())
        ctxt = TensorDict({"visual": rearrange(z, "(b t) (h w) d -> b t 1 h w d", b=b, t=tau, h=g, w=g),
                           "proprio": z_ctxt["proprio"]}, device=z.device)
        self._feat = None
        out = EncPredWM.unroll(self, ctxt, act_suffix, debug)
        feats = self._feat                                                     # predicted features, last step
        p = int(round(N_PATCH ** 0.5))
        return TensorDict({"visual": rearrange(feats, "(b v) (h w) d -> 1 b v h w d", v=1, h=p, w=p),
                           "proprio": out["proprio"]})


def init_module(folder, checkpoint, model_kwargs, device, action_dim, proprio_dim, preprocessor, cfgs_data=None,
                wrapper_kwargs=None, **kwargs):
    pk = model_kwargs
    cost = pk.get("cost") or "features"
    flags = cost.split("+")[1:]
    assert pk["latent"] == "onestage" and set(flags) <= {"fixcam"}, (pk["latent"], cost)
    if "fixcam" in flags:
        W.install_fixed_camera()
    D.strict_float32()
    set_attention("fast")                                                      # checked equal to the official one
    model_action_dim = action_dim * 5                                          # frameskip 5, tubelet 1, action skip 1
    m, ck = load_onestage(pk["stage2"], device, model_action_dim, proprio_dim)
    traj = torch.load(D2.traj_path(pk["task"], "train"))
    print(f"[cwm.plan.wm_onestage] task {pk['task']}, one-stage model {pk['stage2']} (code {m.k} x {m.d}, predictor "
          f"width {WIDTH}, step {ck.get('step')}), action dim {model_action_dim}, proprio dim {proprio_dim} "
          f"(normalized with {traj.get('proprio_source', 'dataset')} statistics), planning cost on {cost}, rollout "
          f"re-encodes every predicted frame", flush=True)
    return OneStageWM(m, model_action_dim, preprocessor, D.official_encoder(device), traj["proprio_mean"].float(),
                      traj["proprio_std"].float(), cost=cost, **(wrapper_kwargs or {}))
