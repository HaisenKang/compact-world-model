#!/bin/bash
# CompACT baseline for one task on one GPU, end to end; a finished step is skipped on a rerun:
#   1. MAGE VQGAN ids of every frame (cwm.compact.mage_ids; the decoder's targets)
#   2. CompACT itself (encoder, FSQ, decoder), released recipe, STEPS steps at batch 64 (cwm.compact.train ->
#      runs/ct_TASK/encoder.pt; resumes from $CWM_WORK/runs/ct_TASK/resume.pt)
#   3. codes of every frame, 16 x 6 FSQ (cwm.compact.encode -> $CWM_WORK/codes/ct_TASK)
#   4. Stage 2 with the task's recipe on these codes, then the continuation (the same epochs again at lr/10), as in
#      scripts/train_ours.sh (accum 4)
# usage: scripts/train_compact.sh TASK [GPU] [STEPS]          (STEPS default 100000)
source scripts/env.sh
set -u
task=$1; gpu=${2:-0}; steps=${3:-100000}
L=$CWM_HOME/logs; W=$CWM_WORK/runs; R=$CWM_HOME/runs
name=ct_${task}; C=$CWM_WORK/cache/$task
log() { echo "[train_compact] $task: $*"; }
fail() { log "FAILED: $*"; exit 1; }
case $task in
  wall) lr=5e-4; dec=5e-5; ep=30;;
  point_maze) lr=1e-3; dec=1e-4; ep=10;;
  pusht) lr=1e-3; dec=1e-4; ep=1;;
  *) fail "unknown task $task";;
esac
s2=s2_$name
cont=${s2}_dec${dec}_e${ep}

if [ ! -f $C/mage_ids_train.npy ] || [ ! -f $C/mage_ids_val.npy ]; then
  log "MAGE ids"
  $PY -B -m cwm.compact.mage_ids --task $task --device cuda:$gpu --workers 6 --precision bf16 \
    >> $L/mage_ids_$task.log 2>&1 || fail "MAGE ids (see $L/mage_ids_$task.log)"
fi
if [ ! -f $R/$name/results.json ]; then
  log "CompACT, $steps steps"
  $PY -B -m cwm.compact.train --task $task --name $name --steps $steps --device cuda:$gpu --workers 3 \
    >> $L/$name.log 2>&1 || fail "CompACT training (see $L/$name.log)"
fi
grep -q "^COMPACT_TRAIN_DONE" $L/$name.log || fail "CompACT training did not finish (see $L/$name.log)"
if [ ! -f $CWM_WORK/codes/$name/meta.json ]; then
  log "codes"
  $PY -B -m cwm.compact.encode --task $task --encoder $R/$name/encoder.pt --tag $name --device cuda:$gpu \
    >> $L/encode_$name.log 2>&1 || fail "codes (see $L/encode_$name.log)"
fi
if [ ! -f $R/$s2/last.pt ] || [ ! -f $W/$s2/results.json ]; then
  log "stage 2 $s2 (lr $lr, $ep epochs)"
  $PY -B -m cwm.stage2.train --name $s2 --latent code --codes $name --batch 256 --accum 4 --eval-every 500 \
    --val-windows 2048 --device cuda:$gpu --workers 4 --resume --task $task --epochs $ep --lr $lr \
    >> $L/$s2.log 2>&1 || fail "stage 2 (see $L/$s2.log)"
fi
if [ ! -f $R/$cont/last.pt ] || [ ! -f $W/$cont/results.json ]; then
  start="--init $R/$s2/last.pt --resume"
  [ -f $W/$cont/resume.pt ] && start="--resume"
  log "continuation $cont (lr $dec, $ep epochs; $start)"
  $PY -B -m cwm.stage2.train --name $cont --latent code --codes $name --batch 256 --accum 4 --eval-every 500 \
    --val-windows 2048 --device cuda:$gpu --workers 4 --task $task --epochs $ep --lr $dec $start \
    >> $L/$cont.log 2>&1 || fail "continuation (see $L/$cont.log)"
fi
log "done: $R/$cont/last.pt"
