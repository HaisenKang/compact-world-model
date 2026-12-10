"""Plug-in that lets the official JEPA-WMs evaluator (evals.simu_env_planning) plan with our world models.

The evaluator imports it as model_kwargs.module_name = cwm.plan.wm and calls init_module(); the planner then uses
encode() and unroll() as for the official models. Prediction is the official EncPredWM.unroll on our predictor.
"""
import torch
from einops import rearrange
from tensordict import TensorDict

from app.vjepa_wm.modelcustom.simu_env_planning.vit_enc_preds import EncPredWM
from cwm.stage1 import data as D
from cwm.stage1.model import load_checkpoint
from cwm.stage2 import data as D2
from cwm.stage2.model import build_official_world_model, build_world_model, load_weights, set_attention

PM_LOOKAT = (3.0, 3.0, 0.0)                                    # camera target of the PointMaze dataset renders


class CompressedWM(EncPredWM):
    """EncPredWM on our latents. Cost code: L2 between predicted and goal latents. Cost features: L2 between the
    Stage 1 decoding of the last predicted code and the goal's DINOv2 patch features."""

    def __init__(self, model, action_dim, preprocessor, dino, stage1, prop_mean, prop_std, ctxt_window=2,
                 proprio_mode="predict_proprio", cost="code"):
        super().__init__(model, action_dim, preprocessor, ctxt_window=ctxt_window, proprio_mode=proprio_mode)
        self.dino, self.stage1 = dino, stage1
        self.prop_mean, self.prop_std = prop_mean, prop_std
        cost, *flags = cost.split("+")
        assert set(flags) <= {"fixcam"}, f"unknown cost flags {flags}"
        assert cost in ("code", "features"), f"unknown cost {cost}"
        assert cost == "code" or stage1 is not None, "the features cost needs a Stage 1 decoder"
        self.cost = cost

    @torch.no_grad()
    def features(self, visual):
        """[B, T, C, H, W] frames in 0..255 -> [B*T, N, 384] DINOv2 tokens, rounded to float16 as in the cache."""
        x = visual.to(self.device, dtype=torch.float32) / 255.0
        x = self.preprocessor.transform(x)                     # the data_aug of the feature cache (make_eval_cfg.py)
        x = rearrange(x, "b t ... -> (b t) ...")
        return torch.cat([self.dino(x[i: i + 64]) for i in range(0, x.shape[0], 64)]).half().float()

    @torch.no_grad()
    def encode(self, obs, act=True):
        """Frames [B, T, C, H, W], or a dict of frames and proprio -> latents [B, T, 1, h, w, d] (and the proprio
        embedding). Codes for a Stage 1 model with the code cost, DINOv2 tokens otherwise."""
        if isinstance(obs, (TensorDict, dict)):
            visual = obs["visual"]
            prop = (obs["proprio"].float().cpu() - self.prop_mean) / self.prop_std   # Stage 2 training statistics
            proprio_emb = self.encode_proprio(prop.to(self.device, dtype=torch.float32))
        else:
            visual = obs
        b, t = visual.shape[:2]
        f = self.features(visual)
        if self.stage1 is not None and self.cost == "code":
            f = self.stage1.encode(f).float()                  # [B*T, K, d]
        g = int(round(f.shape[1] ** 0.5))                      # tokens laid out g x g
        emb = rearrange(f, "(b t) (h w) d -> b t 1 h w d", b=b, t=t, h=g, w=g)
        if isinstance(obs, (TensorDict, dict)):
            return TensorDict({"visual": emb, "proprio": proprio_emb}, device=emb.device)
        return emb

    def unroll(self, z_ctxt, act_suffix=None, debug=False):
        if self.cost == "code":
            return super().unroll(z_ctxt, act_suffix, debug)
        # features cost: compress the context, predict codes, decode only the last predicted frame (the objective
        # scores the last frame only); its time length 1 broadcasts against the proprio sequence
        vis = z_ctxt["visual"]                                 # [b, tau, 1, 16, 16, 384] patch features
        b, tau = vis.shape[:2]
        with torch.no_grad():
            z = self.stage1.encode(rearrange(vis, "b t v h w d -> (b t v) (h w) d")).float()
        g = self.grid_size
        ctxt = TensorDict({"visual": rearrange(z, "(b t) (h w) d -> b t 1 h w d", b=b, t=tau, h=g, w=g),
                           "proprio": z_ctxt["proprio"]}, device=z.device)
        out = super().unroll(ctxt, act_suffix, debug)
        last = out["visual"][-1]                               # [B, 1, g, g, d] predicted code of the last frame
        n = last.shape[0]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            rec = self.stage1.decode(rearrange(last, "b v h w d -> (b v) (h w) d"))
        rec = rec.float() * self.stage1.feat_std + self.stage1.feat_mean       # standardized -> raw features
        p = int(round(rec.shape[1] ** 0.5))
        return TensorDict({"visual": rearrange(rec, "(b v) (h w) d -> 1 b v h w d", b=n, h=p, w=p),
                           "proprio": out["proprio"]})


def install_fixed_camera():
    """Cost flag +fixcam (PointMaze, every model): align the evaluation camera with the dataset renders."""
    # mujoco_py aims the free camera at the current geom positions when the render context is created, which
    # happens at a seed-dependent state; reset the target to the dataset's before every render
    from evals.simu_env_planning.envs.pointmaze_env.maze_model import MazeEnv
    if getattr(MazeEnv, "_cwm_fixcam", False):
        return
    orig = MazeEnv.prepare_for_render

    def prepare_for_render(self):
        out = orig(self)
        for c in list(getattr(self.sim, "render_contexts", [])):
            for i, v in enumerate(PM_LOOKAT):
                c.cam.lookat[i] = v
        return out

    MazeEnv.prepare_for_render = prepare_for_render
    MazeEnv._cwm_fixcam = True
    print(f"[cwm.plan] +fixcam: PointMaze camera target pinned to {PM_LOOKAT} at every prepare()", flush=True)


def init_module(folder, checkpoint, model_kwargs, device, action_dim, proprio_dim, preprocessor, cfgs_data=None,
                wrapper_kwargs=None, **kwargs):
    """Entry point of the evaluator. model_kwargs: task, latent (code | patch | cls | compact), stage2, stage1
    (code: Stage 1 checkpoint; compact: CompACT encoder.pt), official_cfg (latent patch), cost."""
    pk = model_kwargs
    cost = pk.get("cost") or "code"
    if "fixcam" in cost.split("+")[1:]:
        install_fixed_camera()
    D.strict_float32()
    set_attention("fast")                                      # checked equal to the official attention
    model_action_dim = action_dim * 5                          # frameskip 5, tubelet 1, action skip 1
    if pk["latent"] == "code":                                 # Stage 1 codes (register or Perceiver compressor)
        stage1, _ = load_checkpoint(pk["stage1"], device)
        stage1.eval()
        tokens, token_dim = stage1.cfg.num_registers, stage1.cfg.code_dim
    elif pk["latent"] == "cls":                                # the DINOv2 CLS token: one 384-wide token
        assert cost.split("+")[0] == "code", "latent cls has no decoder: code cost only"
        stage1, tokens, token_dim = None, 1, 384
    elif pk["latent"] == "compact":                            # CompACT encoder and FSQ on DINOv2 patch features
        from cwm.compact.encoder import load_planning_encoder
        assert cost.split("+")[0] == "code", "latent compact has no feature decoder: code cost only"
        stage1 = load_planning_encoder(pk["stage1"], device)
        tokens, token_dim = stage1.cfg.num_registers, stage1.cfg.code_dim
    else:
        assert pk["latent"] == "patch", f"unknown latent {pk['latent']}"
        stage1, tokens, token_dim = None, 256, 384             # DINOv2 patch features
    if pk.get("official_cfg"):                                 # a released predictor architecture (DINO-WM)
        assert pk["latent"] == "patch", "released architectures read patch features"
        wm, _ = build_official_world_model(pk["official_cfg"], model_action_dim, proprio_dim, device)
    else:
        wm = build_world_model(tokens, token_dim, model_action_dim, proprio_dim, device)
    ck = torch.load(pk["stage2"], map_location="cpu")
    load_weights(wm, ck)                                       # our Stage 2 checkpoint or an official one
    wm.eval()
    traj = torch.load(D2.traj_path(pk["task"], "train"))
    print(f"[cwm.plan] task {pk['task']}, latent {pk['latent']} ({tokens} x {token_dim}), stage2 {pk['stage2']}, "
          f"architecture {pk.get('official_cfg') or 'JEPA-WM predictor (cwm.stage2.model)'}, "
          f"stage1 {pk.get('stage1')}, action dim {model_action_dim}, proprio dim {proprio_dim} "
          f"(normalized with {traj.get('proprio_source', 'dataset')} statistics), planning cost on {cost}",
          flush=True)
    if pk["latent"] == "cls":                                  # [B, 1, 384]
        encoder = D.official_encoder(device, feature_key="x_norm_clstoken")
    else:
        encoder = D.official_encoder(device)
    return CompressedWM(wm, model_action_dim, preprocessor, encoder, stage1, traj["proprio_mean"].float(),
                        traj["proprio_std"].float(), cost=cost, **(wrapper_kwargs or {}))
