#!/usr/bin/env python3
"""Evaluator configs for the released DINO-WM checkpoints: PushT, Wall and PointMaze, test seeds 1-3.

Starts from the upstream DINO-WM planning configs at the pinned jepa-wms commit and changes only paths, the seed,
96 episodes on 4 GPUs of one node, and the optional decoding heads (off). Also writes ROOT/env.sh, the evaluator's
environment, and runs setup_macros.py. Run it with the Python of the jepa-wms environment.

    python scripts/released_dinowm_cfg.py --repo $DINO_REPO --root $JEPAWM_RESULTS [--download-checkpoints]
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import yaml

COMMIT = '13cf1d9c7e476f53c17714d2e0f1dc239a883ce0'
ENVIRONMENTS = {
    'pusht': ('pt', 'dset', 'dino_wm_pusht.pth.tar'),
    'wall': ('wall', 'randstate', 'dino_wm_wall.pth.tar'),
    'pointmaze': ('mz', 'randstate', 'dino_wm_pointmaze.pth.tar'),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True, help='jepa-wms checkout at the pinned commit')
    parser.add_argument('--root', type=Path, required=True, help='output directory (configs, logs, checkpoints)')
    parser.add_argument('--download-checkpoints', action='store_true', help='fetch the checkpoints from Hugging Face')
    args = parser.parse_args()
    repo, root = args.repo.resolve(), args.root.resolve()
    commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != COMMIT:
        raise SystemExit(f'Expected jepa-wms commit {COMMIT}, got {commit}.')
    for folder in ['configs', 'logs', 'checkpoints', 'datasets', 'encoders', 'provenance']:
        (root / folder).mkdir(parents=True, exist_ok=True)
    manifest = []
    for env, (short, source, checkpoint_name) in ENVIRONMENTS.items():
        checkpoint = root / 'checkpoints' / checkpoint_name
        if args.download_checkpoints:
            from huggingface_hub import hf_hub_download
            checkpoint = Path(hf_hub_download('facebook/jepa-wms', filename=checkpoint_name,
                                            local_dir=str(root / 'checkpoints')))
        template = repo / 'configs/evals/simu_env_planning' / short / 'dino-wm' / (
            f'{short}_L2_cem_source{source}_H6_nas6_ctxt2_r224_alpha0.1_ep96_decode.yaml')
        for seed in [1, 2, 3]:
            cfg = yaml.safe_load(template.read_text())
            cfg['nodes'] = 1
            cfg['tasks_per_node'] = 4
            cfg['folder'] = str(root / 'logs' / env)
            cfg['tag'] = f'seed{seed}'
            cfg['meta']['seed'] = seed
            cfg['meta']['eval_episodes'] = 96
            cfg['logging']['optional_plots'] = False
            cfg['planner']['decode_each_iteration'] = False
            cfg['model_kwargs']['checkpoint'] = str(checkpoint)
            cfg['model_kwargs']['pretrain_kwargs']['heads_cfg'] = {
                'architectures': {}, 'pretrain_dec_path': {}, 'new_path_heads': {}}
            # protocol values stay as in the template
            assert cfg['model_kwargs']['data']['seed'] == 234
            assert cfg['planner']['num_samples'] == 300
            assert cfg['planner']['iterations'] == 30
            assert cfg['planner']['num_elites'] == 10
            assert cfg['planner']['horizon'] == 6
            assert cfg['distributed']['local_rng_samplers'] is True
            assert cfg['distributed']['seed_shift'] == 'horizon_1000'
            output = root / 'configs' / f'{env}_seed{seed}.yaml'
            output.write_text(yaml.safe_dump(cfg, sort_keys=False))
            manifest.append({'environment': env, 'seed': seed, 'episodes': 96,
                             'config': str(output), 'checkpoint': str(checkpoint)})
    envs = {
        'JEPAWM_HOME': str(repo.parent), 'JEPAWM_DSET': str(root / 'datasets'),
        'JEPAWM_LOGS': str(root / 'logs'), 'JEPAWM_CKPT': str(root / 'checkpoints'),
        'JEPAWM_OSSCKPT': str(root / 'encoders'), 'MUJOCO_GL': 'egl',
        'PYOPENGL_PLATFORM': 'egl', 'WANDB_MODE': 'disabled'}
    import shlex
    (root / 'env.sh').write_text(''.join(f'export {k}={shlex.quote(v)}\n' for k, v in envs.items()))
    # setup_macros.py writes these paths into the evaluator's macros
    subprocess.run([os.sys.executable, str(repo / 'setup_macros.py')],
                   env={**os.environ, **envs}, check=True)
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (root / 'provenance' / 'upstream_commit.txt').write_text(commit + '\n')
    (root / 'provenance' / 'git_diff.patch').write_text(subprocess.check_output(
        ['git', '-C', str(repo), 'diff'], text=True))
    print(f'Prepared nine configs at {root / "configs"}. Source {root / "env.sh"} before running.')


if __name__ == '__main__':
    main()
