#!/bin/bash
# One-stage model (compressor trained by the forecast loss) for one task on one GPU, with the recipe of the two-stage
# code of the same shape (data, split, batch 256, epochs, learning rate, seed 0), then the continuation (the same
# epochs again at lr/10 from its last checkpoint, fresh optimizer). A finished model is skipped; a stopped one resumes.
#   point_maze 16 x 4, 10 epochs, lr 1e-3;  wall 64 x 8, 30 epochs, lr 5e-4;  pusht 64 x 16, 1 epoch, lr 1e-3
# usage: scripts/train_onestage.sh TASK [GPU]
source scripts/env.sh
set -u
task=$1; gpu=${2:-0}
case $task in
  point_maze) k=16; d=4; lr=1e-3; dec=1e-4; ep=10;;
  wall) k=64; d=8; lr=5e-4; dec=5e-5; ep=30;;
  pusht) k=64; d=16; lr=1e-3; dec=1e-4; ep=1;;
  *) echo "unknown task $task"; exit 1;;
esac
L=$CWM_HOME/logs; R=$CWM_HOME/runs
base=os_${task}_k${k}d${d}_lr${lr}_e${ep}
cont=${base}_dec${dec}_e${ep}
log() { echo "[train_onestage] $task: $*"; }

train() {   # NAME LR EXTRA-ARGS...
  local name=$1 rate=$2
  shift 2
  if [ -f $R/$name/results.json ]; then log "$name already trained"; return 0; fi
  log "training $name on GPU $gpu (lr $rate, $ep epochs)"
  CUDA_VISIBLE_DEVICES=$gpu $PY -B -m cwm.stage2.train_onestage --task $task --k $k --d $d --name $name --epochs $ep \
    --lr $rate --batch 256 --accum 8 --seed 0 --compile 2 --device cuda:0 --resume "$@" >> $L/$name.log 2>&1
  [ -f $R/$name/results.json ] || { log "FAILED $name (see $L/$name.log)"; exit 1; }
}

train $base $lr
init="--init $R/$base/last.pt"
[ -f $CWM_WORK/runs/$cont/resume.pt ] && init=""        # a stopped continuation resumes (--resume, no --init)
train $cont $dec $init
log "done: $R/$cont/last.pt"
