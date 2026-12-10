#!/bin/bash
# Official planning evaluation of a released checkpoint (DINO-WM or JEPA-WM) with the official evaluation module.
# The config is configs/planning/<env>_seed<S>.yaml (episodes, CEM, success rules, proprio weight 0.1); ARCH=jepawm
# swaps in the model settings of the task's official JEPA-WM evaluation config. PointMaze runs with the camera fix
# (scripts/fixcam_hook) unless FIXCAM=0.
# usage: scripts/eval_released.sh TASK SEED PORT CKPT NAME [ARCH=dinowm|jepawm] [GPUS=0,1,2,3] [EPISODES=96]
set -u
task=$1; seed=$2; port=$3; ckpt=$4; name=$5; arch=${6:-dinowm}; gpus=${7:-0,1,2,3}; eps=${8:-96}
source scripts/env.sh
source $JEPAWM_RESULTS/env.sh                 # evaluator environment written by scripts/released_dinowm_cfg.py
case $task in
  pusht) env=pusht; ev=pt;;
  wall) env=wall; ev=wall;;
  point_maze) env=pointmaze; ev=mz;;
  *) echo "unknown task $task"; exit 1;;
esac
if [ "$task" = point_maze ] && [ "${FIXCAM:-1}" = 1 ]; then
  export PYTHONPATH=$CWM_HOME/scripts/fixcam_hook:$DINO_REPO
else
  export PYTHONPATH=$DINO_REPO
fi
export CUDA_VISIBLE_DEVICES=$gpus
n=$(echo $gpus | tr ',' '\n' | wc -l)
cfg=$CWM_HOME/evals/configs/${name}_seed${seed}.yaml
jcfg=$(ls $DINO_REPO/configs/evals/simu_env_planning/$ev/jepa-wm/*.yaml | head -1)
SRC=$CWM_HOME/configs/planning/${env}_seed${seed}.yaml JCFG=$jcfg ARCH=$arch CKPT=$ckpt NAME=$name \
  EPS=$eps SEED=$seed CFG=$cfg $PY - <<'EOF' || exit 1
import os, yaml
cfg = yaml.safe_load(open(os.environ["SRC"]))
mk = cfg["model_kwargs"]
if os.environ["ARCH"] == "jepawm":
    j = yaml.safe_load(open(os.environ["JCFG"]))["model_kwargs"]
    for k in ("module_name", "pretrain_kwargs", "data_aug", "wrapper_kwargs"):
        mk[k] = j[k]
    mk["pretrain_kwargs"]["heads_cfg"] = {"architectures": {}, "new_path_heads": {}, "pretrain_dec_path": {}}
assert os.path.isfile(os.environ["CKPT"]), os.environ["CKPT"]
mk["checkpoint"] = os.environ["CKPT"]
cfg["folder"] = os.path.join(os.environ["CWM_WORK"], "evals", os.environ["NAME"])
cfg["tag"] = "seed" + os.environ["SEED"]
cfg["meta"]["eval_episodes"] = int(os.environ["EPS"])
cfg["logging"]["optional_plots"] = False
os.makedirs(os.path.dirname(os.environ["CFG"]), exist_ok=True)
yaml.safe_dump(cfg, open(os.environ["CFG"], "w"), sort_keys=False)
print("[cfg]", os.environ["CFG"], "arch", os.environ["ARCH"], "module", mk["module_name"], "checkpoint", mk["checkpoint"],
      "normalize", mk["data_aug"]["normalize"], "episodes", cfg["meta"]["eval_episodes"], "seed", cfg["meta"].get("seed"))
EOF
echo "[eval] $(date) $name on GPUs $gpus"
$PY $CWM_HOME/scripts/launch_eval.py --repo $DINO_REPO --config $cfg --port $port --gpus $n
code=$?
out=$CWM_WORK/evals/$name/simu_env_planning/seed${seed}
mkdir -p $CWM_HOME/evals/$name
cp $out/eval.csv $out/args_eval.yaml $CWM_HOME/evals/$name/ 2>/dev/null
echo "[eval] $(date) $name exit $code; $(tail -1 $out/eval.csv 2>/dev/null)"
