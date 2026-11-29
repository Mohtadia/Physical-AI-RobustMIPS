import json
import os
from pathlib import Path

import numpy as np
import torch

from mmengine.config import Config
from mmengine.registry import DefaultScope
from mmdet.apis import init_detector, inference_detector
from mmpose.apis import init_model, inference_topdown

from experiments.surgguard.geometry import (
    Pose,
    MaskCandidate,
    associate_poses_masks,
    geometry_features,
)

ROOT = Path.cwd()

MASK_CONFIG = ROOT / (
    "experiments/surgguard/configs/"
    "maskrcnn_r50_surg_v1.py"
)

MASK_CHECKPOINT = ROOT / (
    "ablations/surgguard/maskrcnn_r50_bs4/"
    "best_coco_segm_mAP_epoch_10.pth"
)

POSE_CHECKPOINT = Path(
    "/path/to/local-project/"
    "ROBUST_MIPS_BASELINE_FROZEN_20261021_004037/"
    "surgicaltool_bm/work_dirs/"
    "rtmpose_m_paper_baseline/"
    "best_coco_AP_epoch_305.pth"
)

IMAGE = Path(os.environ["ROBUSTMIPS_IMAGE"])

OUTPUT = ROOT / (
    "ablations/surgguard/visualizations/"
    "stage1_fusion_features.json"
)

for path in [
    MASK_CONFIG,
    MASK_CHECKPOINT,
    POSE_CHECKPOINT,
    IMAGE,
]:
    if not path.is_file():
        raise FileNotFoundError(path)


# -----------------------------------------------
# STEP 1: MMDetection
# -----------------------------------------------

print("\n[1/4] Loading Mask R-CNN")

with DefaultScope.overwrite_default_scope("mmdet"):
    detector = init_detector(
        str(MASK_CONFIG),
        str(MASK_CHECKPOINT),
        device="cuda:0",
    )

    print("[2/4] Predicting instrument masks")

    detection = inference_detector(
        detector,
        str(IMAGE),
    )

instances = detection.pred_instances

scores = instances.scores.cpu().numpy()
boxes = instances.bboxes.cpu().numpy()
masks = instances.masks.cpu().numpy()

keep = np.flatnonzero(scores >= 0.5)

print("Detected instruments:", len(keep))

if not len(keep):
    raise RuntimeError(
        "No instruments with confidence >= 0.5"
    )

selected_boxes = boxes[keep].astype(np.float32)


# -----------------------------------------------
# STEP 2: MMPose
# -----------------------------------------------

print("[3/4] Loading RTMPose")

checkpoint = torch.load(
    str(POSE_CHECKPOINT),
    map_location="cpu",
)

config_text = checkpoint.get("meta", {}).get("config")

if config_text:
    pose_cfg = Config.fromstring(
        config_text,
        file_format=".py",
    )
else:
    config_files = sorted(
        POSE_CHECKPOINT.parent.glob("*.py")
    )
    if len(config_files) != 1:
        raise RuntimeError(
            "Cannot identify RTMPose configuration: "
            f"{config_files}"
        )
    pose_cfg = Config.fromfile(str(config_files[0]))

del checkpoint

with DefaultScope.overwrite_default_scope("mmpose"):
    pose_model = init_model(
        pose_cfg,
        str(POSE_CHECKPOINT),
        device="cuda:0",
    )

    print("[4/4] Predicting keypoints")

    pose_results = inference_topdown(
        pose_model,
        str(IMAGE),
        bboxes=selected_boxes,
        bbox_format="xyxy",
    )


# -----------------------------------------------
# STEP 3: SurgGuard geometry
# -----------------------------------------------

if len(pose_results) != len(keep):
    raise RuntimeError(
        "Detection / pose count mismatch"
    )

poses = []
mask_candidates = []

for n, (sample, idx) in enumerate(
    zip(pose_results, keep)
):
    predicted = sample.pred_instances

    xy = np.asarray(
        predicted.keypoints
    )[0]

    keypoint_scores = np.asarray(
        predicted.keypoint_scores
    )[0]

    poses.append(
        Pose(
            xy=xy,
            scores=keypoint_scores,
        )
    )

    mask_candidates.append(
        MaskCandidate(
            mask=masks[idx],
            score=float(scores[idx]),
            mask_id=str(n),
        )
    )


# Association uses predicted information only.
associations = associate_poses_masks(
    poses,
    mask_candidates,
)

output = []

for pose_idx, (mask_idx, ambiguity) in enumerate(
    associations
):
    matched_mask = (
        mask_candidates[mask_idx]
        if mask_idx >= 0
        else None
    )

    features = geometry_features(
        poses[pose_idx],
        matched_mask,
        ambiguity=ambiguity,
    )

    row = {
        "pose_index": int(pose_idx),
        "mask_index": int(mask_idx),
        "association_ambiguity": float(ambiguity),
        "keypoints": poses[pose_idx].xy.tolist(),
        "keypoint_scores": (
            poses[pose_idx].scores.tolist()
        ),
        "features": features,
    }

    output.append(row)

    print("\n" + "=" * 50)
    print("INSTRUMENT:", pose_idx + 1)
    print("=" * 50)

    print("Matched mask:", mask_idx)

    for key, value in features.items():
        print(f"{key}: {value:.6f}")


# -----------------------------------------------
# STEP 4: Save predictions
# -----------------------------------------------

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT.write_text(
    json.dumps(output, indent=2)
)

print("\n" + "=" * 60)
print("SURGGUARD REAL-DATA FUSION COMPLETED")
print("=" * 60)

print("Predicted poses:", len(poses))
print("Predicted masks:", len(mask_candidates))
print("Saved results:", OUTPUT)
