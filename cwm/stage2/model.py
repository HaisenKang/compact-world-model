"""Stage 2 world models, built from the official jepa-wms classes and run on cached per-frame latents.

build_world_model: the JEPA-WM predictor with the arguments of the released PushT / Wall / PointMaze configs, on K
tokens of width d per frame, laid out as sqrt(K) x sqrt(K) (our codes: K x d; patch baseline: 256 x 384).
build_official_world_model: the model of a released planning config (the DINO-WM baseline).
set_attention("fast") computes the official block-causal attention frame by frame with a fused kernel (see tests.py).
"""
import math
import os
import re

import torch
import torch.nn.functional as F

from cwm.stage1 import data as D           # puts the official repo on sys.path
import src.models.utils.modules as M

_OFFICIAL_ROPE_FORWARD = M.RoPEAttention.forward


def _fast_rope_forward(self, x, mask=None, attn_mask=None, T=None, H=None, W=None, action_tokens=0):
    """Official RoPEAttention.forward with the block-causal attention computed frame by frame.
    Calls with a token mask, action_tokens > 0, is_causal or no attn_mask use the official forward."""
    if mask is not None or action_tokens > 0 or attn_mask is None or self.is_causal:
        return _OFFICIAL_ROPE_FORWARD(self, x, mask=mask, attn_mask=attn_mask, T=T, H=H, W=W,
                                      action_tokens=action_tokens)
    B, N, C = x.size()
    nf = int(H * W)
    assert N == int(T) * nf, (N, T, H, W)
    ids = torch.arange(int(T * H * W), device=x.device)
    d_mask, h_mask, w_mask = self.separate_positions(ids, H, W)
    h_mask *= self.grid_size / H
    w_mask *= self.grid_size / W
    qkv = self.qkv(x).unflatten(-1, (3, self.num_heads, -1)).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    s = 0
    qd = M.rotate_queries_or_keys(q[..., s: s + self.d_dim], pos=d_mask)
    kd = M.rotate_queries_or_keys(k[..., s: s + self.d_dim], pos=d_mask)
    s += self.d_dim
    qh = M.rotate_queries_or_keys(q[..., s: s + self.h_dim], pos=h_mask)
    kh = M.rotate_queries_or_keys(k[..., s: s + self.h_dim], pos=h_mask)
    s += self.h_dim
    qw = M.rotate_queries_or_keys(q[..., s: s + self.w_dim], pos=w_mask)
    kw = M.rotate_queries_or_keys(k[..., s: s + self.w_dim], pos=w_mask)
    s += self.w_dim
    if s < self.head_dim:
        q = torch.cat([qd, qh, qw, q[..., s:]], dim=-1)
        k = torch.cat([kd, kh, kw, k[..., s:]], dim=-1)
    else:
        q = torch.cat([qd, qh, qw], dim=-1)
        k = torch.cat([kd, kh, kw], dim=-1)
    # official: one call with the block-causal mask; here the queries of frame t attend to frames 0..t
    out = [F.scaled_dot_product_attention(q[:, :, t * nf:(t + 1) * nf], k[:, :, :(t + 1) * nf],
                                          v[:, :, :(t + 1) * nf], dropout_p=self.proj_drop_prob)
           for t in range(int(T))]
    x = torch.cat(out, dim=2).transpose(1, 2).reshape(B, N, C)
    x = self.proj(x)
    x = self.proj_drop(x)
    return x


def set_attention(kind):
    """"official" or "fast" (same computation, fused kernel), for every predictor in this process."""
    assert kind in ("official", "fast"), kind
    M.RoPEAttention.forward = _OFFICIAL_ROPE_FORWARD if kind == "official" else _fast_rope_forward

PRED_DEPTH = 6
PRED_HEADS = 16
PRED_DIM = 384
PROPRIO_EMB = 16
NUM_FRAMES_PRED = 4
LOSS = dict(cos_loss_weight=0.0, l1_loss_weight=0.0, l2_loss_weight=1.0, smooth_l1_loss_weight=0.0)
ROLLOUT = dict(rollout_steps=2, ctxt_window_train_rollout=3, rollout_stop_gradient=True)


def build_world_model(tokens, token_dim, action_dim, proprio_dim, device, depth=PRED_DEPTH, drop_path=0.0):
    """The JEPA-WM predictor and proprio encoder in the official VideoWM, for `tokens` latents (a square number) of
    width `token_dim` per frame. action_dim: frameskip * raw action dim; drop_path: stochastic depth (official 0)."""
    from app.plan_common.models.AdaLN_vit import vit_predictor_AdaLN
    from app.plan_common.models.prop_embedding import ProprioceptiveEmbedding
    from app.vjepa_wm.video_wm import VideoWM

    grid = int(round(math.sqrt(tokens)))
    assert grid * grid == tokens, "the predictor lays tokens out on a square grid"
    predictor = vit_predictor_AdaLN(
        img_size=grid * 14, patch_size=14,          # only sets the token layout
        num_frames=NUM_FRAMES_PRED, tubelet_size=1,
        embed_dim=token_dim, predictor_embed_dim=PRED_DIM, depth=depth, num_heads=PRED_HEADS,
        use_silu=False, use_rope=True, local_window=(3, -1, -1), use_activation_checkpointing=False,
        action_dim=action_dim, proprio_dim=proprio_dim, act_mlp=False, prop_mlp=False,
        proprio_encoder_inpred=False, action_encoder_inpred=True,
        proprio_encoding="feature", proprio_emb_dim=PROPRIO_EMB, proprio_tokens=0,
        init_scale_factor_adaln=10, drop_path_rate=drop_path,
    ).to(device)
    # the fast attention needs the official mask to be block-causal, one block per frame
    m = predictor.attn_mask
    frame = torch.arange(m.shape[0]) // tokens
    assert torch.equal(m.cpu(), frame[:, None] >= frame[None, :]), "official mask is not block-causal"
    proprio_encoder = ProprioceptiveEmbedding(
        num_frames=NUM_FRAMES_PRED, tubelet_size=1, tokens_per_step=1, in_chans=proprio_dim,
        embed_dim=PROPRIO_EMB, shift_input=False, mlp_dims=[token_dim], use_mlp=False,
    ).to(device)
    wm = VideoWM(
        encoder=None, predictor=predictor, action_encoder=None, proprio_encoder=proprio_encoder,
        enc_type="dino", pred_type="AdaLN", grid_size=grid, tubelet_size_enc=1, img_size=224,
        action_dim=action_dim, proprio_dim=proprio_dim, action_tokens=1, proprio_tokens=0,
        use_action=True, use_proprio=True, action_skip=1, frameskip=5,
        action_conditioning="token", proprio_encoding="feature",
        action_encoder_inpred=True, proprio_encoder_inpred=False,
        batchify_video=True, dup_image=False, normalize_reps=False,
        proprio_rollout_mode="predict_proprio", device=device, cfgs_loss=dict(LOSS),
    )
    return wm


def to_grid(latents, grid):
    """[B, F, K, d] -> [B, F, 1, grid, grid, d], the layout the official class expects."""
    b, f, k, d = latents.shape
    return latents.reshape(b, f, 1, grid, grid, d)


def training_loss(wm, video, actions, proprio, rollout_steps=ROLLOUT["rollout_steps"],
                  ctxt_window=ROLLOUT["ctxt_window_train_rollout"], prefix=None, context_noise=0.0):
    """Loss of the official training step: teacher-forced one-step prediction plus a sequential rollout from frame
    `prefix` (random if None) on the model's own predictions. video [B, F, 1, H, W, d]; actions [B, F, A]."""
    prop = wm.encode_proprio(proprio)
    act = wm.encode_act(actions)
    vin = video
    if context_noise > 0:          # teacher-forced inputs only: Gaussian random walk, std context_noise at frame F
        steps = torch.randn_like(video)
        steps = steps * (context_noise / math.sqrt(video.shape[1]))
        vin = video + steps.cumsum(dim=1)
    pred_v, _, pred_p = wm.forward_pred(vin, act, prop)
    tf = wm.compute_loss(pred_v, pred_p, video, prop, shift=1)
    loss = tf["loss"] / (rollout_steps + 1)
    out = {"tf_visual": tf["visual_l2_loss"].detach(), "tf_proprio": tf["proprio_l2_loss"].detach()}
    if rollout_steps > 1:
        t = int(torch.randint(video.shape[1] - rollout_steps, size=(1,))) if prefix is None else prefix
        ro, total, _, _ = wm.rollout(
            video_features=video, pred_video_features=pred_v, proprio_features=prop,
            pred_proprio_features=pred_p, action_features=act, action_noise=0.0, loss_weight=1.0,
            rollout_steps=rollout_steps - 1, rollout_stop_gradient=ROLLOUT["rollout_stop_gradient"],
            ctxt_window=ctxt_window, mode="sequential", t=t,
        )
        loss = loss + total
        out["roll_visual"] = ro["visual_l2_loss"].mean().detach()
        out["roll_proprio"] = ro["proprio_l2_loss"].mean().detach()
    out["loss"] = loss
    return out


@torch.no_grad()
def open_loop_error(wm, video, actions, proprio, context=2, ctxt_window=3):
    """Roll out from `context` true frames on actions only, as the planner does. Returns the per-step [F - context]
    mean squared errors of the predictions and of repeating the last context frame."""
    prop = wm.encode_proprio(proprio)
    act = wm.encode_act(actions)
    steps = video.shape[1] - context
    _, _, vid, _ = wm.rollout(
        video_features=video, proprio_features=prop, action_features=act, pred_video_features=None,
        pred_proprio_features=None, rollout_steps=steps, rollout_stop_gradient=True,
        ctxt_window=ctxt_window, mode="sequential", t=context - 1,
    )
    pred, true = vid[:, context:].float(), video[:, context:].float()
    last = video[:, context - 1: context].float()
    dims = (0, 2, 3, 4, 5)
    return ((pred - true) ** 2).mean(dim=dims), ((last - true) ** 2).mean(dim=dims)


def count_parameters(wm):
    """Parameter counts: (predictor + an action encoder outside it, proprio encoder)."""
    n = lambda m: 0 if m is None else sum(p.numel() for p in m.parameters())
    return n(wm.predictor) + n(getattr(wm, "action_encoder", None)), n(wm.proprio_encoder)


# ---- released architectures (DINO-WM baseline) ---------------------------------------------------------------------
# Default of train.py --official-cfg: the released DINO-WM planning config of the task in $DINO_REPO.
OFFICIAL_CFG = os.path.join(D.REPO, "configs", "evals", "simu_env_planning", "{env}", "dino-wm",
                            "{env}_L2_cem_source{source}_H6_nas6_ctxt2_r224_alpha0.1_ep96_decode.yaml")
OFFICIAL_ENV = {"pusht": dict(env="pt", source="dset"), "wall": dict(env="wall", source="randstate"),
                "point_maze": dict(env="mz", source="randstate")}


def official_model_kwargs(eval_cfg_path):
    """model_kwargs.pretrain_kwargs of an official planning config: the architecture of a released model."""
    import yaml
    return yaml.safe_load(open(eval_cfg_path))["model_kwargs"]["pretrain_kwargs"]


def build_official_world_model(eval_cfg_path, action_dim, proprio_dim, device, train=False, frameskip=5, img_size=224):
    """The model of a released planning config, built as the official planner builds it, without weights or image
    encoder. train=True sets use_sdpa, as the released training config does. Returns (VideoWM, rollout_cfg)."""
    from app.vjepa_wm.utils import init_video_model
    from app.vjepa_wm.video_wm import VideoWM

    mk = official_model_kwargs(eval_cfg_path)
    excluded = {"rollout_cfg", "heads_cfg", "pretrained_path", "visual_encoder", "action_encoder", "proprio_encoder",
                "predictor", "wm_encoding", "attn", "data", "data_aug"}           # as init_module
    kw = {k: v for k, v in mk.items() if k not in excluded}
    for section in ("visual_encoder", "action_encoder", "proprio_encoder", "predictor"):
        kw.update(mk.get(section, {}))
    a_cfg, p_cfg = mk.get("action_encoder", {}), mk.get("proprio_encoder", {})
    action_tokens, proprio_tokens = a_cfg.get("action_tokens", 1), p_cfg.get("proprio_tokens", 1)
    use_action = action_tokens > 0 or a_cfg.get("action_emb_dim", 0) > 0
    use_proprio = proprio_tokens > 0 or p_cfg.get("proprio_emb_dim", 0) > 0
    a_dim, p_dim = (action_dim if use_action else None), (proprio_dim if use_proprio else None)
    kw.update(device=device, img_size=img_size, action_dim=a_dim, proprio_dim=p_dim, cfgs_attn_pattern=mk.get("attn"),
              use_proprio=use_proprio, use_action=use_action, use_activation_checkpointing=False)
    if train:
        kw["use_sdpa"] = True
    predictor, encoder, action_encoder, proprio_encoder = init_video_model(**kw)
    del encoder                                                       # frozen DINOv2; features are cached
    wm = VideoWM(
        device=device, encoder=None, predictor=predictor, action_encoder=action_encoder,
        proprio_encoder=proprio_encoder, action_dim=a_dim, proprio_dim=p_dim, use_proprio=use_proprio,
        use_action=use_action, action_tokens=action_tokens, proprio_tokens=proprio_tokens,
        grid_size=mk.get("grid_size", 14), tubelet_size_enc=mk.get("tubelet_size_enc", 2),
        action_conditioning=mk.get("action_conditioning", "token"),
        proprio_encoding=mk.get("proprio_encoding", "feature"),
        enc_type=mk.get("visual_encoder", {}).get("enc_type", "vjepa"),
        pred_type=mk.get("predictor", {}).get("pred_type", "dino_wm"),
        action_encoder_inpred=a_cfg.get("action_encoder_inpred", False),
        proprio_encoder_inpred=p_cfg.get("proprio_encoder_inpred", False),
        **mk.get("wm_encoding", {}),
        action_skip=1, frameskip=frameskip, img_size=img_size, heads={},
        cfgs_loss=dict(LOSS),                                         # the released training config's loss section
    )
    return wm, mk.get("rollout_cfg", {})


def clean_state_dict(sd):
    """Remove the 'module.' that DDP adds to parameter names in officially trained weights."""
    return {k.replace("module.", ""): v for k, v in sd.items()}


def load_weights(wm, ck):
    """Load predictor, action encoder (if any) and proprio encoder from our Stage 2 checkpoint or an official one."""
    out = [wm.predictor.load_state_dict(clean_state_dict(ck["predictor"]), strict=False)]
    if getattr(wm, "action_encoder", None) is not None:
        out.append(wm.action_encoder.load_state_dict(clean_state_dict(ck["action_encoder"])))
    out.append(wm.proprio_encoder.load_state_dict(clean_state_dict(ck["proprio_encoder"])))
    # the DINO-WM ViTPredictor rebuilds its attention-mask buffers (transformer.layers.<i>.0.bias) at initialization
    missing = [k for k in out[0].missing_keys if not re.fullmatch(r"transformer\.layers\.\d+\.0\.bias", k)]
    assert not missing and not out[0].unexpected_keys, f"predictor keys: missing {missing}, unexpected " \
                                                       f"{out[0].unexpected_keys}"
    return out
