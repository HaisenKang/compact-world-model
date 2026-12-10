"""The CompACT tokenizer for training: the release's DiTDecoder, CompactTokenizer, DiscreteDiffusionWithCFG and
RepGuidancePredictor (COMPACT_REPO, commit 71b3029), unchanged, in the released default configuration at 256 px (CFG).
One substitution: the frozen encoder is DINOv2 ViT-S/14 (cached 16 x 16 x 384 features at 224 px) instead of
DINOv3-B/16, so the QFormer is 384 wide and the REPA target is these features. Runs with diffusers 0.31 (the release
asks for >= 0.33.1; JointTransformerBlock takes the same arguments).
"""
import os
import sys

REPO = os.environ.get("COMPACT_REPO", "./CompACT")
if REPO not in sys.path:
    sys.path.append(REPO)                                      # appended: never shadows a package of the environment

import torch                                                   # noqa: E402
import torch.nn as nn                                          # noqa: E402
import torch.nn.functional as F                                # noqa: E402
from diffusion.disc_diffusion import DiscreteDiffusionWithCFG  # noqa: E402
from token_distill.compact_tokenizer import CompactTokenizer   # noqa: E402
from token_distill.rep_guidance import RepGuidancePredictor    # noqa: E402
from token_distill.vit_components import DiTDecoder, EncoderOutput   # noqa: E402

from cwm.compact.encoder import build_encoder                  # noqa: E402

# 16 tokens x 6 FSQ channels; QFormer of 5 layers, 8 heads; MMDiT decoder of 16 blocks, width 1024, over the 256 MAGE
# ids of a frame (codebook 1,024); masked discrete diffusion with the code dropped for CFG with probability 0.1; REPA
# on decoder block 8; loss = 0.25 commit (zero for FSQ) + diffusion + REPA.
CFG = dict(feat_dim=384, num_1d_tokens=16, num_2d_tokens=256, code_dim=6, levels=[8, 8, 8, 5, 5, 5], num_registers=0,
           qformer_layers=5, qformer_heads=8, dec_dim=1024, dec_blocks=16, process_attn_depth=3, repa_block=8,
           target_codebook_size=1024, num_timesteps=16, schedule="cosine", temperature=1.0, cfg_prob=0.1,
           masking_type="cosine", commit_weight=0.25, diffusion_weight=1.0, repa_weight=1.0)


class _EncoderAdapter(nn.Module):
    """CompactTokenizer.encode() calls encoder(x, return_attn_weights=...) and reads .latent / .repa_feat / .masks."""

    def __init__(self, qformer):
        super().__init__()
        self.qformer = qformer

    def forward(self, feats, return_attn_weights=False):
        return EncoderOutput(latent=self.qformer.latent(feats), repa_feat=feats, write_attn_weights=None,
                             read_attn_weights=None, masks=None)


class CompactModel(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = dict(CFG if cfg is None else cfg)
        c = self.cfg
        self.qformer, fsq = build_encoder(c)
        decoder = DiTDecoder(in_dim=c["dec_dim"], latent_dim=c["dec_dim"], target_codebook_size=c["target_codebook_size"],
                             process_attn_depth=c["process_attn_depth"], num_blocks=c["dec_blocks"],
                             num_2d_tokens=c["num_2d_tokens"], num_1d_tokens=c["num_1d_tokens"], final_norm=False,
                             final_norm_context=True, in_proj_dim=c["code_dim"], repa_target_block_num=c["repa_block"])
        diffusion = DiscreteDiffusionWithCFG(mask_token_id=c["target_codebook_size"], num_timesteps=c["num_timesteps"],
                                             schedule_type=c["schedule"], temperature=c["temperature"],
                                             output_key="decoder_2d_logits", cfg_prob=c["cfg_prob"])
        self.tokenizer = CompactTokenizer(_EncoderAdapter(self.qformer), decoder, fsq, diffusion,
                                          num_1d_tokens=c["num_1d_tokens"], num_2d_tokens=c["num_2d_tokens"],
                                          target_codebook_size=c["target_codebook_size"], masking_type=c["masking_type"],
                                          repa_on_enc=False)
        self.repa = RepGuidancePredictor(c["dec_dim"], c["feat_dim"])

    def losses(self, feats, ids):
        """feats [B, 256, 384] (float32, DINOv2), ids [B, 256] (int64, MAGE) -> (total, dict of floats)."""
        out = self.tokenizer(base_2d_ids=ids, image=feats)
        pred = self.repa(out.repa_feat)
        repa = -F.cosine_similarity(pred.float(), feats.float().detach(), dim=-1).mean()
        commit = out.commit_loss.sum()
        c = self.cfg
        total = c["commit_weight"] * commit + c["diffusion_weight"] * out.diffusion_loss + c["repa_weight"] * repa
        acc = ((out.latent_2d_decoded.argmax(-1) == ids) & out.masks).sum() / out.masks.sum().clamp(min=1)
        return total, dict(loss=float(total), diffusion=float(out.diffusion_loss), repa=float(repa),
                           masked_acc=float(acc))

    @torch.no_grad()
    def encode(self, feats):
        codes, _, _, _ = self.tokenizer.encode(feats)
        return codes

    @torch.no_grad()
    def reconstruct_ids(self, feats):
        """Released sampler (16 MaskGIT steps, CFG scale 2.0, Gumbel temperature 1.0 annealed) -> MAGE ids [B, 256]."""
        return self.tokenizer.decode(self.encode(feats))


def count(m):
    return sum(p.numel() for p in m.parameters())
