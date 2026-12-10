# Paths for the scripts in scripts/. Copy this file to scripts/env.sh and edit it; every script sources scripts/env.sh.

# This repository (the package cwm/; logs/, runs/ and evals/ are written here).
export CWM_HOME=/path/to/compact-world-model
# Large outputs: DINOv2 feature caches (PushT about 450 GB), code caches, Stage 1 runs, planning outputs.
export CWM_WORK=/path/to/work
# facebookresearch/jepa-wms checked out at commit 13cf1d9c7e476f53c17714d2e0f1dc239a883ce0.
export DINO_REPO=/path/to/jepa-wms
# Released checkpoints, evaluator configs and env.sh written by scripts/released_dinowm_cfg.py; the evaluation
# scripts source $JEPAWM_RESULTS/env.sh.
export JEPAWM_RESULTS=/path/to/jepa-wms-results
# The JEPA-WMs datasets (pusht_noise, wall_single, point_maze), where the evaluator environment expects them.
export JEPAWM_DSET=$JEPAWM_RESULTS/datasets
# Python of the jepa-wms environment (PyTorch with CUDA, MuJoCo for PointMaze).
export PY=/path/to/venv/bin/python
# cwm and the jepa-wms modules (predictor, planner, dataset classes) are imported from these folders.
export PYTHONPATH=$CWM_HOME:$DINO_REPO:${PYTHONPATH:-}
# CompACT baseline only: a clone of the CompACT repository, and the MAGE VQGAN checkpoint (vqgan_jax_strongaug.ckpt).
export COMPACT_REPO=/path/to/CompACT
export MAGE_CKPT=/path/to/vqgan_jax_strongaug.ckpt

mkdir -p $CWM_WORK $CWM_HOME/logs
