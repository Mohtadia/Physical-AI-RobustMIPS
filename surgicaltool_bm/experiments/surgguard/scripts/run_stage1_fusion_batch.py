#!/usr/bin/env python3
"""SurgGuard Stage-1 development-only batch inference and evaluation labels.

Prediction steps use only Mask R-CNN and RTMPose predictions. Ground truth is
consulted afterward solely for scoring predicted pose localization error.
Assumes repo run from surgicaltool_bm and baseline artifacts at fixed paths.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from mmengine.config import Config
from mmengine.registry import DefaultScope
from mmdet.apis import init_detector, inference_detector
from mmpose.apis import init_model, inference_topdown
from experiments.surgguard.geometry import (
    Pose, MaskCandidate, associate_poses_masks, geometry_features,
    permutation_invariant_error_px,
)

BASE = Path.cwd()
ORIGINAL = Path('/path/to/local-project/RobustMIPS')
MASK_CONFIG = BASE / 'experiments/surgguard/configs/maskrcnn_r50_surg_v1.py'
MASK_WEIGHTS = BASE / ('ablations/surgguard/maskrcnn_r50_bs4/'
                       'best_coco_segm_mAP_epoch_10.pth')
POSE_WEIGHTS = Path('/path/to/local-project/'
    'ROBUST_MIPS_BASELINE_FROZEN_20261021_004037/surgicaltool_bm/'
    'work_dirs/rtmpose_m_paper_baseline/best_coco_AP_epoch_305.pth')
SEG_COCO = BASE / 'ablations/surgguard/data/seg_val_stage1.json'
POSE_COCO = BASE / 'dataset/cocoformat_val.json'


def canonical_pose_path(file_name):
    text = str(file_name).replace('\\', '/')
    if '__' in Path(text).stem:
        fields = Path(text).stem.split('__')
        fields = ['Rectal resection' if x == 'Rectal_resection' else x
                  for x in fields]
        return '/'.join(fields) + '/raw.png'
    return text


def box_iou(xyxy, gt_xywh):
    x1, y1, x2, y2 = map(float, xyxy)
    gx, gy, gw, gh = map(float, gt_xywh)
    ix1, iy1 = max(x1, gx), max(y1, gy)
    ix2, iy2 = min(x2, gx + gw), min(y2, gy + gh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_b = max(0.0, gw) * max(0.0, gh)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--max-images', type=int, default=10,
                   help='0 processes all 663 images')
    p.add_argument('--score-threshold', type=float, default=0.50)
    p.add_argument('--min-gt-box-iou', type=float, default=0.30)
    p.add_argument('--output', default='ablations/surgguard/stage1_fusion_smoke.json')
    p.add_argument('--pose-coco', default=str(POSE_COCO))
    args = p.parse_args()

    for path in (MASK_CONFIG, MASK_WEIGHTS, POSE_WEIGHTS, SEG_COCO,
                 Path(args.pose_coco)):
        if not path.is_file():
            raise FileNotFoundError(f'Required file missing: {path}')

    segmentation = json.loads(SEG_COCO.read_text())
    poses_gt = json.loads(Path(args.pose_coco).read_text())
    image_by_name = {im['file_name'].replace('\\', '/'): im
                     for im in segmentation['images']}
    pose_images = {canonical_pose_path(im['file_name']): im['id']
                   for im in poses_gt['images']}
    matched_names = set(image_by_name) & set(pose_images)
    if len(matched_names) != len(image_by_name):
        missing = sorted(set(image_by_name) - set(pose_images))
        raise RuntimeError(
            f'Pose/segmentation frame mapping mismatch: '
            f'{len(matched_names)}/{len(image_by_name)} matched. '
            f'Missing examples: {missing[:5]}. '
            f'Pose filename examples: '
            f'{[im["file_name"] for im in poses_gt["images"][:3]]}'
        )
    by_pose_image = defaultdict(list)
    for ann in poses_gt['annotations']:
        by_pose_image[ann['image_id']].append(ann)

    print('Mapped Stage 1 images:', len(matched_names))
    print('Loading frozen Mask R-CNN and RTMPose checkpoints...')
    with DefaultScope.overwrite_default_scope('mmdet'):
        detector = init_detector(str(MASK_CONFIG), str(MASK_WEIGHTS), device='cuda:0')
    checkpoint = torch.load(str(POSE_WEIGHTS), map_location='cpu')
    config_text = checkpoint.get('meta', {}).get('config')
    if config_text:
        pose_cfg = Config.fromstring(config_text, file_format='.py')
    else:
        configs = sorted(POSE_WEIGHTS.parent.glob('*.py'))
        if len(configs) != 1:
            raise RuntimeError(f'Cannot identify unique RTMPose config: {configs}')
        pose_cfg = Config.fromfile(str(configs[0]))
    del checkpoint
    with DefaultScope.overwrite_default_scope('mmpose'):
        pose_model = init_model(pose_cfg, str(POSE_WEIGHTS), device='cuda:0')

    images = [im for im in segmentation['images']
              if im['file_name'].replace('\\', '/') in matched_names]
    images = sorted(images, key=lambda im: im['file_name'])
    if args.max_images > 0:
        images = images[:args.max_images]
    all_rows, image_stats = [], []
    for index, image in enumerate(images, 1):
        name = image['file_name'].replace('\\', '/')
        path = ORIGINAL / name
        if not path.is_file():
            raise FileNotFoundError(path)

        # Inference: no GT annotations are used for detection, pose, or association.
        with DefaultScope.overwrite_default_scope('mmdet'):
            detected = inference_detector(detector, str(path)).pred_instances
        scores = detected.scores.cpu().numpy()
        indices = np.flatnonzero(scores >= args.score_threshold)
        boxes = detected.bboxes.cpu().numpy()[indices].astype(np.float32)
        masks = detected.masks.cpu().numpy()[indices] if len(indices) else []

        predicted_poses, predicted_masks = [], []
        if len(indices):
            with DefaultScope.overwrite_default_scope('mmpose'):
                results = inference_topdown(pose_model, str(path), bboxes=boxes,
                                            bbox_format='xyxy')
            if len(results) != len(indices):
                raise RuntimeError(f'{name}: detector/RTMPose count mismatch')
            for k, sample in enumerate(results):
                inst = sample.pred_instances
                keypoints = np.asarray(inst.keypoints)[0]
                kp_scores = np.asarray(inst.keypoint_scores)[0]
                predicted_poses.append(Pose(keypoints, kp_scores))
                predicted_masks.append(MaskCandidate(
                    np.asarray(masks[k], dtype=bool),
                    score=float(scores[indices[k]]), mask_id=str(k)))
        associated = associate_poses_masks(predicted_poses, predicted_masks)
        if len(associated) != len(predicted_poses):
            raise RuntimeError('Unexpected association output count')

        # Evaluation-only GT matching by bbox IoU; GT never enters predictions.
        candidates = []
        for ann in by_pose_image[pose_images[name]]:
            keypoints = np.asarray(ann['keypoints'], dtype=float).reshape(4, 3)
            if np.any(keypoints[:, 2] > 0):
                candidates.append((ann, keypoints))
        matches = {}
        if len(boxes) and candidates:
            overlaps = np.array([
                [box_iou(box, ann['bbox']) for ann, _ in candidates]
                for box in boxes
            ])
            rs, cs = linear_sum_assignment(-overlaps)
            for r, c in zip(rs, cs):
                if overlaps[r, c] >= args.min_gt_box_iou:
                    matches[int(r)] = (int(c), float(overlaps[r, c]))

        for pose_i, pose in enumerate(predicted_poses):
            mask_i, ambiguity = associated[pose_i]
            feature = geometry_features(
                pose, predicted_masks[mask_i] if mask_i >= 0 else None,
                ambiguity=ambiguity)
            segments = name.split('/')
            row = {
                'image_id': name,
                'procedure_id': '/'.join(segments[:4]),
                'pose_index': pose_i,
                'mask_index': mask_i,
                'detection_score': float(scores[indices[pose_i]]),
                'features': feature,
                'predicted_keypoints': pose.xy.tolist(),
                'predicted_keypoint_scores': pose.scores.tolist(),
                'gt_annotation_id': None,
                'gt_box_iou': None,
                'gt_error_px': None,
                'gt_visible_points': None,
            }
            if pose_i in matches:
                gt_i, overlap = matches[pose_i]
                annotation, gt = candidates[gt_i]
                row.update(
                    gt_annotation_id=annotation['id'],
                    gt_box_iou=overlap,
                    gt_error_px=permutation_invariant_error_px(
                        pose, gt[:, :2], gt[:, 2]),
                    gt_visible_points=int(np.count_nonzero(gt[:, 2] > 0)),
                )
            all_rows.append(row)
        image_stats.append({
            'image_id': name,
            'n_predictions': len(predicted_poses),
            'n_annotated_active_poses': len(candidates),
            'n_gt_matched_predictions': len(matches),
        })
        if index % 10 == 0 or index == len(images):
            print(f'Processed {index}/{len(images)} images; '
                  f'predictions={len(all_rows)}, '
                  f'GT-matched={sum(r["gt_error_px"] is not None for r in all_rows)}',
                  flush=True)

    valid = [r for r in all_rows if r['gt_error_px'] is not None]
    errors = np.asarray([r['gt_error_px'] for r in valid], dtype=float)
    summary = {
        'images_processed': len(images),
        'predicted_instances': len(all_rows),
        'evaluation_matched_instances': len(valid),
        'unmatched_predicted_instances': len(all_rows) - len(valid),
        'mean_error_px': float(errors.mean()) if len(errors) else None,
        'high_error_over_10px': int((errors > 10).sum()) if len(errors) else 0,
        'high_error_over_20px': int((errors > 20).sum()) if len(errors) else 0,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        'research_note': 'Stage 1 was used to select segmentation checkpoint: development analysis only.',
        'settings': vars(args), 'summary': summary,
        'image_stats': image_stats, 'rows': all_rows,
    }, indent=2))
    print(json.dumps(summary, indent=2))
    print('Saved:', out)
    print('Only the `rows` with non-null gt_error_px are eligible for risk scoring.')


if __name__ == '__main__':
    main()
