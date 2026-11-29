"""Features from predicted 2-D surgical poses and *predicted* instance masks.

ROBUST-MIPS landmarks: Entry, Hinge, Tip1, Tip2. Tip identity is unordered.
Entry denotes an image field-of-view boundary, NOT a robot trocar pivot.
No fixed shaft length, jaw angle, 3-D constraints, or GT at inference.
"""
from dataclasses import dataclass
from typing import List, Optional
import numpy as np


@dataclass
class Pose:
    xy: np.ndarray        # [4,2] in full-image pixels
    scores: np.ndarray    # [4], predicted score, not GT visibility
    bbox: Optional[np.ndarray] = None  # [x,y,width,height]

    def __post_init__(self):
        self.xy = np.asarray(self.xy, dtype=float)
        self.scores = np.asarray(self.scores, dtype=float)
        if self.xy.shape != (4, 2) or self.scores.shape != (4,):
            raise ValueError('Expected 4 keypoints [E,H,T1,T2] in image pixels')
        if not np.all(np.isfinite(self.xy)) or not np.all(np.isfinite(self.scores)):
            raise ValueError('Nonfinite pose/scores')
        if self.bbox is not None:
            self.bbox = np.asarray(self.bbox, dtype=float)
            if self.bbox.shape != (4,):
                raise ValueError('bbox must be [x,y,w,h]')


@dataclass
class MaskCandidate:
    mask: np.ndarray
    score: float = 1.0
    mask_id: str = ''

    def __post_init__(self):
        self.mask = np.asarray(self.mask).astype(bool)
        if self.mask.ndim != 2 or self.mask.size == 0:
            raise ValueError('Mask must be nonempty 2D image')
        if not 0 <= self.score <= 1:
            raise ValueError('Mask score must be in [0,1]')


def _sample_segment(p0, p1, points=32):
    t = np.linspace(0, 1, points)[:, None]
    return p0[None, :] * (1-t) + p1[None, :] * t


def _inside(mask, points):
    h, w = mask.shape
    coords = np.rint(points).astype(int)
    keep = (coords[:, 0] >= 0) & (coords[:, 0] < w) & (coords[:, 1] >= 0) & (coords[:, 1] < h)
    result = np.zeros(len(points), dtype=bool)
    good = coords[keep]
    result[keep] = mask[good[:, 1], good[:, 0]]
    return result


def _distance_to_foreground(mask, xy):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return 1.0
    # Work in image-diagonal units. No SciPy dependency is required.
    h, w = mask.shape
    d2 = (xs - xy[0]) ** 2 + (ys - xy[1]) ** 2
    return float(np.sqrt(d2.min()) / max(np.hypot(h, w), 1.0))


def _mask_cost(pose, mask, score_threshold=0.2):
    if not mask.any():
        return 10.0
    visible = pose.scores >= score_threshold  # predicted confidence, not annotation visibility
    # Penalize masked endpoints, not the EntryPoint, which may be outside visible instrument.
    indices = [i for i in (1, 2, 3) if visible[i]]
    endpoint = float(np.mean([_distance_to_foreground(mask, pose.xy[i]) for i in indices])) if indices else 1.0
    shaft = _sample_segment(pose.xy[0], pose.xy[1])
    # The entry itself may be at the FoV boundary. Count only interior portion of shaft.
    h, w = mask.shape
    within = (shaft[:, 0] >= 0) & (shaft[:, 0] < w) & (shaft[:, 1] >= 0) & (shaft[:, 1] < h)
    frac_out = 1 - float(_inside(mask, shaft)[within].mean()) if within.any() else 1.0
    return float(endpoint + 0.1 * frac_out)


def associate_poses_masks(poses: List[Pose], masks: List[MaskCandidate], max_cost=0.45):
    """One-to-one greedy association. Does not consult ground truth.

    For crowded scenes, a learned association model may be preferable. Unmatched
    poses receive -1; matching ambiguity is exposed rather than hidden.
    """
    if not poses:
        return []
    if not masks:
        return [(-1, 1.0) for _ in poses]
    shape = masks[0].mask.shape
    if any(m.mask.shape != shape for m in masks):
        raise ValueError('All masks must use the same full-image pixel frame')
    costs = np.array([[_mask_cost(p, m.mask) + .05*(1-m.score) for m in masks] for p in poses])
    edges = sorted((float(costs[i, j]), i, j) for i in range(len(poses)) for j in range(len(masks)))
    selected = [-1] * len(poses)
    used = set()
    for cost, i, j in edges:
        if cost > max_cost:
            break
        if selected[i] == -1 and j not in used:
            selected[i] = j
            used.add(j)
    result = []
    for i, j in enumerate(selected):
        if j < 0:
            result.append((-1, 1.0))
        else:
            alternatives = [float(costs[i, z]) for z in range(len(masks)) if z != j]
            # ambiguity near 1 if two masks have near-identical costs.
            gap = min(alternatives) - costs[i, j] if alternatives else 1.0
            ambiguity = float(np.clip(np.exp(-max(0.0, gap)/0.05), 0.0, 1.0)) if alternatives else 0.0
            result.append((j, ambiguity))
    return result


def geometry_features(pose: Pose, mask: Optional[MaskCandidate], ambiguity=0.0):
    """Return finite, dimensionless descriptors and explicit mask availability.

    With no mask, geometry features are 0 ONLY as placeholders; the explicit
    mask_available=0 is mandatory and downstream geometry fits reject such rows.
    """
    out = {
        'pose_confidence': float(np.clip(np.mean(pose.scores), 0, 1)),
        'lowest_keypoint_confidence': float(np.clip(pose.scores.min(), 0, 1)),
        'mask_available': float(mask is not None),
        'mask_confidence': 0.0,
        'endpoint_mask_distance': 0.0,
        'shaft_outside_fraction': 0.0,
        'jaws_outside_fraction': 0.0,
        'association_ambiguity': float(np.clip(ambiguity, 0, 1)),
        'jaw_opening_normalized': 0.0,
    }
    if mask is None:
        return out
    m = mask.mask
    if m.sum() == 0:
        raise ValueError('Predicted mask is empty, cannot compute geometry features')
    if not np.all(np.isfinite(pose.xy)):
        raise ValueError('Invalid pose')
    h, w = m.shape
    diag = max(float(np.hypot(w, h)), 1.0)
    endpoints = [i for i in (1, 2, 3) if pose.scores[i] >= 0.2]
    endpoint_dist = [_distance_to_foreground(m, pose.xy[i]) for i in endpoints]
    shaft = _sample_segment(pose.xy[0], pose.xy[1])
    within = (shaft[:, 0] >= 0) & (shaft[:, 0] < w) & (shaft[:, 1] >= 0) & (shaft[:, 1] < h)
    frac_shaft = 1-float(_inside(m, shaft)[within].mean()) if within.any() else 1.0
    jaw_1 = _sample_segment(pose.xy[1], pose.xy[2]); jaw_2 = _sample_segment(pose.xy[1], pose.xy[3])
    tips = [jaw for idx, jaw in ((2, jaw_1), (3, jaw_2)) if pose.scores[idx] >= 0.2]
    jaw_out = float(np.mean([1 - _inside(m, line).mean() for line in tips])) if tips else 0.0
    out.update({
        'mask_confidence': float(mask.score),
        'endpoint_mask_distance': float(np.mean(endpoint_dist)) if endpoint_dist else 0.0,
        'shaft_outside_fraction': float(frac_shaft),
        'jaws_outside_fraction': jaw_out,
        'jaw_opening_normalized': float(np.linalg.norm(pose.xy[2]-pose.xy[3]) / diag),
    })
    return out


def permutation_invariant_error_px(pred: Pose, gt_xy, gt_visibility):
    """Maximum localization error of labeled GT keypoints (v>0), in pixels.

    Tip1/Tip2 globally permute; invisible/missing (v=0) landmarks do not count.
    Occluded-but-labeled v=1 are scored, as in the underlying evaluation convention.
    If no points are labeled the record cannot be calibrated.
    """
    gt = np.asarray(gt_xy, dtype=float)
    vis = np.asarray(gt_visibility)
    if gt.shape != (4, 2) or vis.shape != (4,):
        raise ValueError('Expected GT [4,2] and visibility [4]')
    active = vis > 0
    if not active.any():
        raise ValueError('Cannot compute risk label without labeled keypoints')
    def cost(index):
        errs = np.linalg.norm(pred.xy - gt[index], axis=1)
        enabled = active[index]
        return float(errs[enabled].max()) if enabled.any() else float('inf')
    return min(cost([0, 1, 2, 3]), cost([0, 1, 3, 2]))
