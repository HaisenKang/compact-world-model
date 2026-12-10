#!/usr/bin/env python3
"""Run the official evaluator (evals.main of jepa-wms) on the GPUs of one node, one worker per GPU.

Worker r is evaluator rank r, so episodes and sampler seeds follow the protocol (4 ranks x 24 episodes); a failed
worker fails the launcher.

    python scripts/launch_eval.py --repo $DINO_REPO --config CFG.yaml --port 29341 --gpus 4
"""
import argparse
import functools
import os
from pathlib import Path
import sys


def worker(rank, repo, config, devices, port):
    os.environ['CUDA_VISIBLE_DEVICES'] = devices[rank]
    for key in ['SLURM_LOCALID', 'RANK', 'WORLD_SIZE', 'LOCAL_RANK']:   # ranks come from this launcher only
        os.environ.pop(key, None)
    sys.path.insert(0, repo)
    os.chdir(repo)
    import evals.main as entry
    # the evaluator's rendezvous port is fixed; each run gets its own
    entry.init_distributed = functools.partial(entry.init_distributed, port=port)
    namespace = argparse.Namespace(checkpoint=None, model_name=None, batch_size=None,
                                   folder='', use_fsdp=False)
    entry.process_main(namespace, rank, config, len(devices),
                       [f'cuda:{device}' for device in devices])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True, help='jepa-wms checkout')
    parser.add_argument('--config', type=Path, required=True, help='evaluator config')
    parser.add_argument('--port', type=int, required=True, help='rendezvous port')
    parser.add_argument('--gpus', type=int, default=4, choices=[1, 4])
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    devices = visible.split(',') if visible else [str(i) for i in range(args.gpus)]
    if len(devices) != args.gpus:
        raise SystemExit(f'Expected {args.gpus} allocated GPUs, CUDA_VISIBLE_DEVICES={visible!r}')
    import yaml
    cfg = yaml.safe_load(args.config.read_text())
    if args.gpus == 4 and cfg['meta']['eval_episodes'] != 96:
        raise SystemExit('Full four-GPU runs must evaluate 96 episodes.')
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(str(args.repo.resolve()), str(args.config.resolve()), devices, args.port),
             nprocs=args.gpus, join=True)


if __name__ == '__main__':
    main()
