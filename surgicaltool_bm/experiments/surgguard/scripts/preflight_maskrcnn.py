#!/usr/bin/env python3
"""Preflight checks for SurgGuard Mask R-CNN COCO datasets and config."""
from __future__ import annotations
import argparse
from pathlib import Path
from mmengine.config import Config
from mmdet.registry import DATASETS
from mmdet.utils import register_all_modules


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(args.config)
    assert cfg.model.roi_head.bbox_head.num_classes == 1
    assert cfg.model.roi_head.mask_head.num_classes == 1
    assert cfg.train_dataloader.batch_size == 1
    assert cfg.train_dataloader.dataset.filter_cfg.filter_empty_gt is False
    assert all("Stage_2" not in d.ann_file and "Stage_3" not in d.ann_file for d in (
        cfg.train_dataloader.dataset, cfg.val_dataloader.dataset))
    for label, datacfg in (("train", cfg.train_dataloader.dataset), ("val", cfg.val_dataloader.dataset)):
        print(f"\nBuilding {label} dataset...")
        data = DATASETS.build(datacfg)
        print(f"{label}: {len(data)} images, classes={data.metainfo['classes']}")
        assert len(data) > 0
        for index in (0, min(1, len(data)-1)):
            info = data.get_data_info(index)
            img_path = Path(info["img_path"])
            print(f"  {index}: {img_path}, annotated instances={len(info['instances'])}")
            assert img_path.exists(), f"Image file not found: {img_path}"
            sample = data[index]
            print(f"    tensor={tuple(sample['inputs'].shape)}, masks={len(sample['data_samples'].gt_instances)}")
        if label == "train":
            expected = 64 if "smoke" in str(args.config) else 5630
        else:
            expected = 24 if "smoke" in str(args.config) else 663
        assert len(data) == expected, f"Expected {expected} {label} images, got {len(data)}"
    print("\nPREFLIGHT PASSED")


if __name__ == "__main__":
    main()
