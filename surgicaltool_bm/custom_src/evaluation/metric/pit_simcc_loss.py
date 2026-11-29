"""Permutation-invariant SimCC KL loss for 4-keypoint ROBUST-MIPS poses.

Entry/Hinge use standard KL. Tip1/Tip2 use the lower of the two complete
assignments, including the single-present-tip case. No ground-truth test data
are used for training or choosing the permutation.
"""
import torch
from mmpose.models.losses import KLDiscretLoss
from mmpose.registry import MODELS


@MODELS.register_module()
class PermutationInvariantKLDiscretLoss(KLDiscretLoss):
    def forward(self, pred_simcc, gt_simcc, target_weight):
        px, py = pred_simcc
        gx, gy = gt_simcc
        B, K, _ = px.shape
        if K != 4:
            raise ValueError(f"Expected 4 ROBUST-MIPS keypoints, got {K}")
        if self.mask is not None:
            raise ValueError("PIT loss requires mask=None; visibility weights are supported")

        weights = target_weight.reshape(B, K).to(dtype=px.dtype)

        def joint_cost(x_targets, y_targets):
            # KLDiscretLoss.criterion is the same temperature-scaled SimCC
            # KL used by the baseline; calculate one value per keypoint.
            cx = self.criterion(px.reshape(B*K, -1),
                                x_targets.reshape(B*K, -1)).reshape(B, K)
            cy = self.criterion(py.reshape(B*K, -1),
                                y_targets.reshape(B*K, -1)).reshape(B, K)
            return cx + cy

        normal = joint_cost(gx, gy)
        exchanged = joint_cost(gx[:, [0, 1, 3, 2], :],
                               gy[:, [0, 1, 3, 2], :])

        # Exactly reproduce the original loss for fixed Entry and Hinge.
        roots = (normal[:, :2] * weights[:, :2]).sum(dim=1)

        # Weights follow the *target* keypoint under permutation.
        normal_tips = (normal[:, 2:] * weights[:, 2:]).sum(dim=1)
        swapped_tips = (exchanged[:, 2] * weights[:, 3]
                        + exchanged[:, 3] * weights[:, 2])
        tip_loss = torch.minimum(normal_tips, swapped_tips)

        # Original KLDiscretLoss reduces sum of losses / number of keypoints.
        return (roots + tip_loss).sum() / K
