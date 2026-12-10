#!/bin/bash
# Official planning evaluation of one of our models through cwm.plan.wm: writes the evaluator config
# (make_eval_cfg.py), runs it on the given GPUs of one node (launch_eval.py), copies eval.csv to $CWM_HOME/evals/NAME.
# usage: scripts/eval.sh GPUS TASK NAME LATENT STAGE2 STAGE1|none EPISODES PORT [SEED]       (GPUS e.g. 0,1,2,3)
# environment: COST          planning cost: code (default) or features; on PointMaze +fixcam, e.g. code+fixcam
#              OFFICIAL_CFG  evaluator config of a released predictor architecture (DINO-WM, latent patch)
#              NORM          image normalization: cache (default, ImageNet statistics of the feature cache) or dinowm
source scripts/env.sh
source $JEPAWM_RESULTS/env.sh                 # evaluator environment written by scripts/released_dinowm_cfg.py
gpus=$1; task=$2; name=$3; latent=$4; s2=$5; s1=$6; eps=$7; port=$8; seed=${9:-1}
export PYTHONPATH=$CWM_HOME:$DINO_REPO
export CUDA_VISIBLE_DEVICES=$gpus
n=$(echo $gpus | tr ',' '\n' | wc -l)
cfg=$CWM_HOME/evals/configs/${name}_seed${seed}.yaml
s1arg=""; [ "$s1" != "none" ] && s1arg="--stage1 $s1"
$PY -B $CWM_HOME/scripts/make_eval_cfg.py --task $task --name $name --latent $latent --stage2 $s2 $s1arg \
  --cost ${COST:-code} --episodes $eps --seed $seed ${OFFICIAL_CFG:+--official-cfg $OFFICIAL_CFG} \
  ${NORM:+--norm $NORM} --out $cfg || exit 1
echo "[eval] $(date) $name on GPUs $gpus"
$PY $CWM_HOME/scripts/launch_eval.py --repo $DINO_REPO --config $cfg --port $port --gpus $n
code=$?
out=$CWM_WORK/evals/$name/simu_env_planning/seed${seed}
mkdir -p $CWM_HOME/evals/$name
cp $out/eval.csv $out/args_eval.yaml $CWM_HOME/evals/$name/ 2>/dev/null
echo "[eval] $(date) $name exit $code; $(tail -1 $out/eval.csv 2>/dev/null)"
