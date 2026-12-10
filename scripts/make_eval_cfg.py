"""Write the official evaluator config for one of our models.

Starts from configs/planning/ENV_seedS.yaml (released DINO-WM: episodes, CEM settings, success rule, alpha 0.1) and
changes only the model: module cwm.plan.wm, our checkpoints, and the image normalization of our feature cache.

    python scripts/make_eval_cfg.py --task pusht --name NAME --latent code --stage2 S2.pt --stage1 S1.pt --out CFG.yaml
"""
import argparse
import os

import yaml

CONFIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "configs", "planning")
ENV = {"pusht": "pusht", "wall": "wall", "point_maze": "pointmaze"}
DATA_AUG = dict(auto_augment=False, random_horizontal_flip=False, motion_shift=False,
                random_resize_aspect_ratio=[1.0, 1.0], random_resize_scale=[1.777, 1.777], reprob=0.0,
                normalize=[[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]])

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True, choices=list(ENV))
ap.add_argument("--name", required=True, help="run name; the evaluator writes to $CWM_WORK/evals/NAME")
ap.add_argument("--latent", required=True, choices=["patch", "code", "cls", "compact"])
ap.add_argument("--stage2", required=True, help="Stage 2 checkpoint")
ap.add_argument("--stage1", default=None, help="Stage 1 checkpoint (latent code) or CompACT encoder.pt (compact)")
ap.add_argument("--cost", default="code", help="planning cost: code or features, +fixcam on PointMaze")
ap.add_argument("--official-cfg", default=None,
                help="evaluator config of a released predictor architecture (DINO-WM, latent patch)")
ap.add_argument("--norm", default="cache", choices=["cache", "dinowm"],
                help="image normalization: cache (ImageNet, as the feature cache) or dinowm (mean 0.5, std 0.5)")
ap.add_argument("--episodes", type=int, default=96)
ap.add_argument("--seed", type=int, default=1, help="evaluation seed: test 1-3, dev 101-102")
ap.add_argument("--out", required=True)
a = ap.parse_args()

cfg = yaml.safe_load(open(os.path.join(CONFIGS, f"{ENV[a.task]}_seed{a.seed}.yaml")))
cfg["folder"] = os.path.join(os.environ["CWM_WORK"], "evals", a.name)
cfg["tag"] = f"seed{a.seed}"
cfg["meta"]["eval_episodes"] = a.episodes
cfg["logging"]["optional_plots"] = False
mk = cfg["model_kwargs"]
mk["module_name"] = "cwm.plan.wm"
mk["checkpoint"] = a.stage2
mk["pretrain_kwargs"] = dict(task=a.task, latent=a.latent, stage2=a.stage2, stage1=a.stage1, cost=a.cost)
if a.official_cfg:
    assert a.latent == "patch", "--official-cfg is for patch-feature models"
    mk["pretrain_kwargs"]["official_cfg"] = a.official_cfg
mk["data_aug"] = dict(DATA_AUG)
if a.norm == "dinowm":
    mk["data_aug"]["normalize"] = [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]
mk["wrapper_kwargs"] = {"ctxt_window": 2}
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
yaml.safe_dump(cfg, open(a.out, "w"), sort_keys=False)
print(f"[cfg] {a.out}: {a.task} {a.latent} (cost on {a.cost}), {a.episodes} episodes, seed {a.seed}, planner "
      f"{cfg['planner']['planner_name']} {cfg['planner']['num_samples']}x{cfg['planner']['iterations']}, "
      f"alpha {cfg['planner']['planning_objective']['alpha']}")
