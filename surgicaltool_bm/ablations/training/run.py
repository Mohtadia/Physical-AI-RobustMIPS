"""Run isolated training variants; --smoke checks execution, not accuracy."""
import argparse
from pathlib import Path
import os
import time

# Set before any torch/MMEngine import, even if the caller selected another GPU.
os.environ['CUDA_VISIBLE_DEVICES'] = '0'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=['control', 'cosine', 'reduced_dropout'])
    parser.add_argument('--seed', type=int, default=21)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    from mmengine.config import Config
    from mmengine.runner import Runner
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    cfg = Config.fromfile(str(Path(__file__).parent / 'configs' / f'{args.variant}.py'))
    cfg.randomness = dict(seed=args.seed)
    cfg.work_dir = str(Path(__file__).parent / ('smoke_results' if args.smoke else 'results') /
                       f'{args.variant}_seed{args.seed}_{time.strftime("%Y%m%d_%H%M%S")}')
    cfg.visualizer = dict(type='PoseLocalVisualizer', vis_backends=[])
    if args.smoke:
        cfg.train_dataloader.dataset.indices = 16
        cfg.train_dataloader.batch_size = 8
        cfg.train_dataloader.num_workers = 0
        cfg.train_dataloader.persistent_workers = False
        cfg.train_cfg = dict(by_epoch=True, max_epochs=1, val_interval=2)
        cfg.val_cfg = cfg.val_dataloader = cfg.val_evaluator = None
        cfg.default_hooks.checkpoint = dict(type='CheckpointHook', interval=1)
        cfg.default_hooks.logger.interval = 1
    Runner.from_cfg(cfg).train()


if __name__ == '__main__':
    main()
