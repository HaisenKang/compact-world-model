#!/bin/bash
# Patch-feature baselines on the cached DINOv2 patch features (256 x 384 per frame), trained with the recipe of our
# models: batch 256 in 8 micro-batches, lr 5e-4, epochs PushT 1, Wall 30, PointMaze 10; then the continuation (the
# same epochs again at lr/10 from the last checkpoint). A finished model is skipped.
#   MODEL patch   the JEPA-WM predictor on patch features (--latent patch)
#   MODEL dinowm  the DINO-WM predictor and loss (--pred dino_wm), built from the released DINO-WM planning config of
#                 the task (configs/planning/ENV_seed1.yaml; teacher forcing only)
# usage: scripts/train_baselines.sh MODEL TASK [GPU]
source scripts/env.sh
set -u
model=$1; task=$2; gpu=${3:-0}
L=$CWM_HOME/logs; R=$CWM_HOME/runs
case $task in
  pusht) ep=1; env=pusht;;
  wall) ep=30; env=wall;;
  point_maze) ep=10; env=pointmaze;;
  *) echo "unknown task $task"; exit 1;;
esac
log() { echo "[train_baselines] $model $task: $*"; }
done_run() { [ -f $R/$1/results.json ] && [ -f $R/$1/last.pt ]; }

case $model in
  patch)
    base=s2_${task}_patch_lr5e-4_e${ep}
    cont=${base}_dec5e-5_e${ep}
    [ -f $CWM_WORK/cache/$task/traj_train.pt ] || $PY -B -m cwm.stage2.data --task $task
    if ! done_run $base; then
      log "training $base on cuda:$gpu"
      $PY -B -m cwm.stage2.train --task $task --latent patch --name $base --epochs $ep --lr 5e-4 \
        --batch 256 --accum 8 --eval-every 500 --val-windows 2048 --device cuda:$gpu --workers 4 --resume \
        >> $L/$base.log 2>&1
    fi
    done_run $base || { log "FAILED $base (see $L/$base.log)"; exit 1; }
    if ! done_run $cont; then
      log "continuation $cont"
      $PY -B -m cwm.stage2.train --name $cont --latent patch --batch 256 --accum 8 --eval-every 500 \
        --val-windows 2048 --device cuda:$gpu --workers 4 --task $task --epochs $ep --lr 5e-5 \
        --init $R/$base/last.pt >> $L/$cont.log 2>&1
    fi
    ;;
  dinowm)
    ocfg=$CWM_HOME/configs/planning/${env}_seed1.yaml
    base=s2_dinowm_${task}_lr5e-4_e${ep}
    cont=${base}_dec5e-5_e${ep}
    train() {   # NAME EXTRA-ARGS...
      local name=$1
      shift
      if done_run $name; then log "$name already trained"; return 0; fi
      log "training $name on cuda:$gpu"
      $PY -B -m cwm.stage2.train --task $task --latent patch --pred dino_wm --official-cfg $ocfg --name $name \
        --epochs $ep --batch 256 --accum 8 --device cuda:$gpu "$@" > $L/$name.log 2>&1
      done_run $name || { log "FAILED $name (see $L/$name.log)"; exit 1; }
    }
    train $base --lr 5e-4
    train $cont --lr 5e-5 --init $R/$base/last.pt
    ;;
  *) echo "unknown model $model (patch or dinowm)"; exit 1;;
esac
done_run $cont || { log "FAILED $cont (see $L/$cont.log)"; exit 1; }
log "done: $R/$cont/last.pt"
