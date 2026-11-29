"""Prediction-only tip alignment; compatible with existing RTMCC checkpoints.

Uses predictions only. Entry/hinge stay fixed and one permutation is shared
between the x and y distributions. No parameters or training loss are changed.
"""
import torch
from mmengine.structures import PixelData
from mmpose.codecs.utils import get_simcc_normalized
from mmpose.models.heads import RTMCCHead
from mmpose.models.utils.tta import flip_vectors
from mmpose.registry import MODELS
from mmpose.utils.tensor_utils import to_numpy


def align_tip_distributions(reference, candidate):
    """Minimize summed squared distances between normalized tip distributions.

    Ties retain the original ordering. Softmax is used only for matching;
    returned tensors retain the original logits for baseline-compatible fusion.
    """
    if any(t.ndim != 3 or t.shape[1] != 4 for t in (*reference, *candidate)):
        raise ValueError('Expected (batch, 4, bins) SimCC tensors')
    if any(a.shape != b.shape for a, b in zip(reference, candidate)):
        raise ValueError('Reference and candidate shapes must match')
    direct = reference[0].new_zeros(reference[0].shape[0])
    swapped = torch.zeros_like(direct)
    for ref, cand in zip(reference, candidate):
        p, q = ref[:, 2:].softmax(-1), cand[:, 2:].softmax(-1)
        direct += (p - q).square().sum((1, 2))
        swapped += (p - q.flip(1)).square().sum((1, 2))
    exchange = swapped < direct
    aligned = tuple(torch.where(exchange[:, None, None],
                                t[:, [0, 1, 3, 2]], t) for t in candidate)
    return aligned, exchange


@MODELS.register_module()
class SymmetryRTMCCHead(RTMCCHead):
    """RTMCC inference with opt-in, prediction-only tip alignment."""

    def predict(self, feats, batch_data_samples, test_cfg=None):
        test_cfg = test_cfg or {}
        if not test_cfg.get('align_tips', False) or not test_cfg.get('flip_test', False):
            return super().predict(feats, batch_data_samples, test_cfg)
        if not isinstance(feats, list) or len(feats) != 2:
            raise ValueError('Flip testing requires original and flipped features')
        original = self.forward(feats[0])
        flipped = flip_vectors(*self.forward(feats[1]),
                               flip_indices=batch_data_samples[0].metainfo['flip_indices'])
        aligned, _ = align_tip_distributions(original, flipped)
        x, y = tuple((a + b) * 0.5 for a, b in zip(original, aligned))
        predictions = self.decode((x, y))
        if not test_cfg.get('output_heatmaps', False):
            return predictions
        x, y = get_simcc_normalized(x), get_simcc_normalized(y)
        fields = [PixelData(heatmaps=h) for h in
                  (y.unsqueeze(-1) @ x.unsqueeze(-2)).detach()]
        for prediction, px, py in zip(predictions, to_numpy(x), to_numpy(y)):
            prediction.keypoint_x_labels = px[None]
            prediction.keypoint_y_labels = py[None]
        return predictions, fields
