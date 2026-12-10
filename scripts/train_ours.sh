#!/bin/bash
# Our model, or a compressor control, for one task and code shape, end to end on one GPU. A step whose output exists
# is skipped, so a stopped run continues where it stopped (Stage 2 from its resume.pt).
#   KIND reg   register compressor (ours): Stage 1 reconstruction pre-training (the first 10k steps of the task's
#              schedule, lr 1e-3), reconstruction + distance matching (A2, 5k steps), codes, Stage 2 with the task's
#              recipe, then the continuation (the same epochs again at lr/10, from the last Stage 2 checkpoint)
#   KIND perc  as reg, with a Perceiver resampler as the compressor
#   KIND b0    as reg, with reconstruction only (B0) in place of A2
#   KIND cls   the DINOv2 CLS token as the code (cwm.stage1.extract_cls), Stage 2 and the continuation; SHAPE k1d384
# usage: scripts/train_ours.sh KIND TASK SHAPE [GPU]          (SHAPE kKdD, e.g. k64d16)
source scripts/env.sh
set -u
kind=$1; task=$2; shape=$3; gpu=${4:-0}
L=$CWM_HOME/logs; W=$CWM_WORK/runs; R=$CWM_HOME/runs
log() { echo "[train_ours] $kind $task $shape: $*"; }
fail() { log "FAILED: $*"; exit 1; }
# run WHAT LOGFILE APPEND(0|1) CMD...: CMD with its output in LOGFILE (overwritten, or appended with 1)
run() {
  local what=$1 lf=$2 app=$3
  shift 3
  if [ "$app" = 1 ]; then "$@" >> $lf 2>&1; else "$@" > $lf 2>&1; fi || fail "$what (see $lf)"
}
# Stage 1 schedule in k steps, weight of distance matching, Stage 2 lr, continuation lr, Stage 2 epochs
case $task in
  wall) full=30; share=1.0; lr=5e-4; dec=5e-5; ep=30;;
  point_maze) full=40; share=0.3; lr=1e-3; dec=1e-4; ep=10;;
  pusht) full=100; share=0.3; lr=1e-3; dec=1e-4; ep=1;;
  *) fail "unknown task $task";;
esac
K=${shape#k}; K=${K%d*}; Dm=${shape##*d}
case $kind in
  reg) style=register; sfx=""; var=A2;;
  perc) style=perceiver; sfx=_perc; var=A2;;
  b0) style=register; sfx=""; var=B0;;
  cls) style=none; sfx=""; var=none;;
  *) fail "unknown kind $kind";;
esac
pre=s1_${task}_${shape}${sfx}_lr1e-3_${full}k
case $kind in
  reg) s1=r3_${task}_${shape}_A2_w${share}_5k;;
  perc) s1=r6_${task}_${shape}${sfx}_A2_w${share}_5k;;
  b0) s1=r6_${task}_${shape}_B0_5k;;
  cls) s1=cls_${task};;
esac
s2=s2_$s1
cont=${s2}_dec${dec}_e${ep}
# The same 256-window batch per step, split into 4 micro-batches (8 for K >= 256)
accum=4; [ "$K" -ge 256 ] 2> /dev/null && accum=8

log "stage 1 $s1, stage 2 $s2, continuation $cont, accum $accum, cuda:$gpu"
if [ -f $W/$cont/results.json ] && [ -f $R/$cont/last.pt ]; then
  log "continuation already trained"; exit 0
fi
if [ $kind = cls ]; then
  if [ ! -f $CWM_WORK/codes/$s1/meta.json ]; then
    if [ ! -f $CWM_WORK/codes/$s1/done_0of1 ]; then
      run "CLS init" $L/extract_$s1.log 1 $PY -B -m cwm.stage1.extract_cls --task $task --tag $s1 --init
      run "CLS extraction" $L/extract_$s1.log 1 $PY -B -m cwm.stage1.extract_cls --task $task --tag $s1 --shard 0 \
        --nshards 1 --device cuda:$gpu --workers 4
    fi
    run "CLS finalize" $L/extract_$s1.log 1 $PY -B -m cwm.stage1.extract_cls --task $task --tag $s1 --finalize \
      --nshards 1
  fi
else
  if [ ! -f $W/$s1/diag.json ]; then
    if [ ! -f $W/$pre/step_10000.pt ]; then
      log "stage 1 pre-training $pre"
      run "stage 1 pre-training" $L/$pre.log 0 $PY -B -m cwm.stage1.train --task $task --name $pre --registers $K \
        --code-dim $Dm --style $style --lr 1e-3 --steps $((full * 1000)) --stop-at 10000 --no-final-eval --workers 4 \
        --device cuda:$gpu
      [ -f $W/$pre/step_10000.pt ] || fail "no step_10000.pt after pre-training"
    fi
    log "stage 1 $var: $s1"
    run "stage 1 $var" $L/$s1.log 0 $PY -B -m cwm.stage1.experiment --task $task --variant $var \
      --init $W/$pre/step_10000.pt --name $s1 --steps 5000 --share $share --workers 4 --device cuda:$gpu
  fi
  [ -f $W/$s1/last.pt ] || fail "no stage 1 checkpoint $W/$s1/last.pt"
  if [ ! -f $CWM_WORK/codes/$s1/meta.json ]; then
    log "encode $s1"
    run "encode" $L/encode_$s1.log 0 $PY -B -m cwm.stage2.encode --task $task --ckpt $W/$s1/last.pt --tag $s1 \
      --device cuda:$gpu --batch 512
  fi
fi
if [ ! -f $R/$s2/last.pt ] || [ ! -f $W/$s2/results.json ]; then
  log "stage 2 $s2 (lr $lr, $ep epochs)"
  run "stage 2" $L/$s2.log 1 $PY -B -m cwm.stage2.train --name $s2 --latent code --codes $s1 --batch 256 \
    --accum $accum --eval-every 500 --val-windows 2048 --device cuda:$gpu --workers 4 --resume --task $task \
    --epochs $ep --lr $lr
fi
[ -f $R/$s2/last.pt ] || fail "no stage 2 checkpoint $R/$s2/last.pt"
if [ ! -f $R/$cont/last.pt ] || [ ! -f $W/$cont/results.json ]; then
  start="--init $R/$s2/last.pt --resume"
  [ -f $W/$cont/resume.pt ] && start="--resume"
  log "continuation $cont (lr $dec, $ep epochs; $start)"
  run "continuation" $L/$cont.log 1 $PY -B -m cwm.stage2.train --name $cont --latent code --codes $s1 --batch 256 \
    --accum $accum --eval-every 500 --val-windows 2048 --device cuda:$gpu --workers 4 --task $task --epochs $ep \
    --lr $dec $start
fi
[ -f $R/$cont/last.pt ] && [ -f $W/$cont/results.json ] || fail "no continuation checkpoint"
log "done: $R/$cont/last.pt"
