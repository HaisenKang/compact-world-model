#!/bin/bash
# Official planning evaluation of a one-stage model (cwm.stage2.train_onestage) through cwm.plan.wm_onestage: the
# config of eval.sh with the model module switched to cwm.plan.wm_onestage and latent onestage.
# usage: scripts/eval_onestage.sh GPUS TASK NAME CHECKPOINT EPISODES PORT [SEED]       (GPUS e.g. 0,1,2,3)
# environment: COST  features (default); features+fixcam on PointMaze
source scripts/env.sh
source $JEPAWM_RESULTS/env.sh                 # evaluator environment written by scripts/released_dinowm_cfg.py
gpus=$1; task=$2; name=$3; ck=$4; eps=$5; port=$6; seed=${7:-1}
export PYTHONPATH=$CWM_HOME:$DINO_REPO
export CUDA_VISIBLE_DEVICES=$gpus
n=$(echo $gpus | tr ',' '\n' | wc -l)
cfg=$CWM_HOME/evals/configs/${name}_seed${seed}.yaml
$PY -B $CWM_HOME/scripts/make_eval_cfg.py --task $task --name $name --latent code --stage2 $ck \
  --cost ${COST:-features} --episodes $eps --seed $seed --out $cfg || exit 1
$PY -B - $cfg <<'EOF' || exit 1
import sys
import yaml
p = sys.argv[1]
cfg = yaml.safe_load(open(p))
mk = cfg["model_kwargs"]
mk["module_name"] = "cwm.plan.wm_onestage"
mk["pretrain_kwargs"]["latent"] = "onestage"
mk["pretrain_kwargs"].pop("stage1", None)
yaml.safe_dump(cfg, open(p, "w"), sort_keys=False)
print(f"[cfg] {p}: module cwm.plan.wm_onestage, latent onestage, cost {mk['pretrain_kwargs']['cost']}")
EOF
echo "[eval] $(date) $name on GPUs $gpus"
$PY $CWM_HOME/scripts/launch_eval.py --repo $DINO_REPO --config $cfg --port $port --gpus $n
code=$?
out=$CWM_WORK/evals/$name/simu_env_planning/seed${seed}
mkdir -p $CWM_HOME/evals/$name
cp $out/eval.csv $out/args_eval.yaml $CWM_HOME/evals/$name/ 2>/dev/null
echo "[eval] $(date) $name exit $code; $(tail -1 $out/eval.csv 2>/dev/null)"
