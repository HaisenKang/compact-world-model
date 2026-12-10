# Compact Register-Token World Models for Visual Planning

A world model that plans on a few code tokens per frame instead of the 256 x 384 DINOv2 patch features. Each frame
goes through a frozen DINOv2 ViT-S/14. A Stage 1 register compressor turns the patch features into K tokens of d
numbers; it is trained on reconstruction of the patch features, then on reconstruction plus distance matching (log
squared distances between codes match those between patch features, up to one scale). Stage 2 is the JEPA-WM
predictor, trained on the cached codes with the official training step, then continued for the same epochs at lr/10.
Planning is CEM through the official JEPA-WMs evaluator, which loads the model as a plug-in. Code shapes of the main
tables: PushT 64 x 16, Wall 64 x 8, PointMaze 16 x 4.

## Layout

```
cwm/stage1/data.py              official datasets, split, transform and DINOv2 wrapper; feature cache access
cwm/stage1/extract.py           cache the DINOv2 patch features of every frame
cwm/stage1/extract_cls.py       cache the DINOv2 CLS token of every frame (CLS baseline)
cwm/stage1/prepare.py           feature statistics and reference numbers of a task
cwm/stage1/wall_fix.py          Wall: dot positions measured from the images
cwm/stage1/model.py             Stage 1 autoencoder: register or Perceiver compressor, and decoder
cwm/stage1/train.py             Stage 1 reconstruction training
cwm/stage1/experiment.py        Stage 1 fine-tuning: reconstruction + distance matching (A2) or reconstruction only (B0)
cwm/stage1/evaluate.py          Stage 1 checks without Stage 2: reconstruction error, linear state probe
cwm/stage1/tests.py             Stage 1 correctness checks
cwm/stage2/data.py              Stage 2 training windows, sliced as the official TrajSlicerDataset
cwm/stage2/encode.py            cache the Stage 1 code of every frame
cwm/stage2/model.py             Stage 2 world models from the official jepa-wms classes
cwm/stage2/train.py             Stage 2 training on codes or patch features (JEPA-WM or DINO-WM predictor)
cwm/stage2/onestage.py          one-stage model: a compressor trained through the JEPA-WM predictor
cwm/stage2/train_onestage.py    one-stage training
cwm/stage2/tests.py             Stage 2 checks
cwm/stage2/tests_onestage.py    one-stage checks
cwm/plan/wm.py                  evaluator plug-in for our models (codes, patch features, CLS, CompACT)
cwm/plan/wm_onestage.py         evaluator plug-in for the one-stage model
cwm/compact/model.py            CompACT model for training (released classes, DINOv2 ViT-S/14 input)
cwm/compact/encoder.py          CompACT encoder (QFormer + FSQ) and its loader for the planner
cwm/compact/fsq.py              FSQ as CompACT uses it
cwm/compact/frames.py           frames of a task in the row order of the feature cache
cwm/compact/mage_ids.py         MAGE VQGAN ids of every frame (CompACT decoder targets)
cwm/compact/train.py            CompACT training on one task
cwm/compact/encode.py           cache the CompACT code (16 x 6 FSQ) of every frame
cwm/compact/tests.py            CompACT checks
configs/planning/               official evaluator configs of the released DINO-WM, per task and evaluation seed
scripts/env.example.sh          paths; copy to scripts/env.sh
scripts/train_ours.sh           our model and the Perceiver, reconstruction-only and CLS controls, end to end
scripts/train_baselines.sh      patch-feature model (JEPA-WM predictor) and DINO-WM, same recipe
scripts/train_onestage.sh       one-stage model and its continuation
scripts/train_compact.sh        CompACT baseline, end to end
scripts/released_dinowm_cfg.py  configs, checkpoints and evaluator environment of the released DINO-WM
scripts/make_eval_cfg.py        evaluator config for one of our models
scripts/launch_eval.py          run the official evaluator on the GPUs of one node
scripts/eval.sh                 planning evaluation of a model trained here
scripts/eval_onestage.sh        planning evaluation of a one-stage model
scripts/eval_released.sh        planning evaluation of a released DINO-WM or JEPA-WM checkpoint
scripts/fixcam_hook/sitecustomize.py  PointMaze camera fix for the official evaluation module
scripts/analysis/dump_outcomes.py     per-episode outcomes of every evaluation on this machine
scripts/analysis/paired.py      paired comparisons (exact McNemar) and the code shape sweep
scripts/analysis/fit_law.py     law fit of success over K and d
scripts/analysis/tables.py      result tables (LaTeX and markdown)
scripts/analysis/figures.py     result figures
scripts/analysis/flops.py       parameters and FLOPs of the planning encoder
scripts/analysis/planning_flops.py  FLOPs and memory per planning decision, ours vs JEPA-WM
scripts/analysis/run_all.sh     all of the analysis, in order
```

## Setup

1. Check out facebookresearch/jepa-wms at commit `13cf1d9c7e476f53c17714d2e0f1dc239a883ce0` and install its
   environment (PyTorch with CUDA, MuJoCo). DINOv2 ViT-S/14 comes from torch.hub (`facebookresearch/dinov2`) through
   the official wrapper. The CompACT baseline also needs a clone of CompACT, the MAGE VQGAN checkpoint and diffusers.
2. `cp scripts/env.example.sh scripts/env.sh`, set the paths, and run every script from the repository root.
3. Put the JEPA-WMs datasets in `$JEPAWM_DSET` and the released JEPA-WM checkpoints (`{pt,wall,mz}_jepa-wm.pth.tar`)
   in `$JEPAWM_RESULTS/checkpoints`, then write the released DINO-WM configs, checkpoints and evaluator environment:
   `$PY scripts/released_dinowm_cfg.py --repo $DINO_REPO --root $JEPAWM_RESULTS --download-checkpoints`
4. Feature caches and training windows (extraction can be split over GPUs with `--shard I --nshards N`):

```
source scripts/env.sh
for t in pusht wall point_maze; do $PY -m cwm.stage1.extract --task $t --init; $PY -m cwm.stage1.extract --task $t; done
$PY -m cwm.stage1.wall_fix
for t in pusht wall point_maze; do $PY -m cwm.stage1.prepare --task $t; $PY -m cwm.stage2.data --task $t; done
```

## Training (TASK = pusht | wall | point_maze; the last argument is the GPU)

```
scripts/train_ours.sh reg pusht k64d16 0      # ours; also wall k64d8, point_maze k16d4
scripts/train_ours.sh reg TASK kKdD 0         # code shape sweep: k4d16 k16d16 k64d4 k64d8 k64d16 k64d32 k256d16
scripts/train_ours.sh perc|b0 TASK SHAPE 0    # Perceiver compressor | reconstruction only, at our shape
scripts/train_ours.sh cls TASK k1d384 0       # DINOv2 CLS token
scripts/train_baselines.sh patch|dinowm TASK 0   # JEPA-WM predictor | DINO-WM, on patch features
scripts/train_onestage.sh TASK 0              # one-stage model
scripts/train_compact.sh TASK 0               # CompACT
```

## Evaluation protocol

Test seeds 1, 2 and 3, 96 episodes each, on 4 GPUs x 24 episodes; the official CEM planner, costs and success rules
of the released DINO-WM configs; PointMaze with the camera fixed for every model. Per seed S:

```
COST=C scripts/eval.sh 0,1,2,3 TASK NAME LATENT STAGE2 STAGE1|none 96 PORT S
COST=features scripts/eval_onestage.sh 0,1,2,3 TASK NAME $CWM_HOME/runs/OS_RUN/last.pt 96 PORT S   # PointMaze +fixcam
scripts/eval_released.sh TASK S PORT $JEPAWM_RESULTS/checkpoints/CKPT NAME dinowm|jepawm
# released DINO-WM on PushT and Wall (ENV = pusht | wall), read by paired.py as dinowm:ENV
(source $JEPAWM_RESULTS/env.sh; export PYTHONPATH=$DINO_REPO CUDA_VISIBLE_DEVICES=0,1,2,3
 $PY scripts/launch_eval.py --repo $DINO_REPO --config $JEPAWM_RESULTS/configs/ENV_seedS.yaml --port PORT --gpus 4)
```

LATENT, STAGE1 and COST (PushT / Wall / PointMaze) of `eval.sh`:
- ours, Perceiver, reconstruction only: `code`, `$CWM_WORK/runs/S1/last.pt`, `code / features / code+fixcam`;
- CLS `cls`; CompACT `compact` with STAGE1 `$CWM_HOME/runs/ct_TASK/encoder.pt`; patch features and DINO-WM `patch`
  (DINO-WM with `OFFICIAL_CFG=$CWM_HOME/configs/planning/ENV_seed1.yaml`); STAGE1 `none`; `code / code / code+fixcam`.

STAGE2 is `$CWM_HOME/runs/RUN/last.pt` of the continuation, or of the Stage 2 run for the recipe-only rows. S1 is the
Stage 1 run printed by the training script (e.g. `r3_wall_k64d8_A2_w1.0_5k`); NAME is then `eval_S1_s2ft`, plus
`_fcost` (Wall, feature cost) or `_fixcam` (PointMaze), plus `_s2` or `_s3` for seeds 2 and 3, plus `_r4` (no `_s2ft`
for the recipe-only rows). The tables read the run names in `M` of `scripts/analysis/paired.py`; name the evaluations
as there, or edit `M`.

## Analysis

```
scripts/analysis/run_all.sh     # outcomes, paired tests, law fits, tables, figures -> logs/; pools logs/outcomes_*.json
$PY scripts/analysis/flops.py $CWM_WORK/runs/S1/last.pt    # encoder parameters and FLOPs per frame
$PY scripts/analysis/planning_flops.py S1_CKPT S2_OURS S2_JEPAWM TASK    # compute per planning decision
```

## Not included

Datasets, feature and code caches, checkpoints, evaluation outputs and logs.
