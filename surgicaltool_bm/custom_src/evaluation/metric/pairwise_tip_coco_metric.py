import numpy as np

from xtcocotools.cocoeval import COCOeval
from mmpose.registry import METRICS
from mmpose.evaluation.metrics import CocoMetric


class PairwiseTipCOCOeval(COCOeval):
    """Compute permutation-invariant OKS for every detection-GT pair."""

    def computeOks(self, imgId, catId):
        # Original COCO OKS matrix: [num_predictions, num_GT].
        original = super().computeOks(imgId, catId)

        if isinstance(original, list):
            return original

        key = (imgId, catId)
        original_gts = self._gts[key]

        swapped_gts = []

        for gt in original_gts:
            gt_copy = dict(gt)

            points = np.asarray(
                gt["keypoints"], dtype=np.float64
            )

            if points.size != 12:
                raise ValueError(
                    "Expected four keypoints: "
                    "Entry, Hinge, Tip1, Tip2"
                )

            points = points.reshape(4, 3).copy()

            # Swap both coordinates and visibility labels.
            points[[2, 3]] = points[[3, 2]]

            gt_copy["keypoints"] = points.reshape(-1).tolist()
            swapped_gts.append(gt_copy)

        # Recompute the full pairwise matrix with swapped GT.
        # Restore original annotations even if evaluation fails.
        try:
            self._gts[key] = swapped_gts
            swapped = super().computeOks(imgId, catId)
        finally:
            self._gts[key] = original_gts

        if original.shape != swapped.shape:
            raise RuntimeError("OKS matrix shapes do not match")

        return np.maximum(original, swapped)


@METRICS.register_module()
class PairwiseTipCocoMetric(CocoMetric):
    """COCO AP using pairwise tip-permutation-invariant OKS."""

    default_prefix = "pairwise_tip"

    def _do_python_keypoint_eval(self, outfile_prefix):
        if self.iou_type != "keypoints":
            raise ValueError(
                "PairwiseTipCocoMetric requires iou_type='keypoints'"
            )

        result_file = f"{outfile_prefix}.keypoints.json"
        coco_det = self.coco.loadRes(result_file)

        coco_eval = PairwiseTipCOCOeval(
            self.coco,
            coco_det,
            self.iou_type,
            self.dataset_meta["sigmas"],
            self.use_area,
        )

        coco_eval.params.useSegm = None
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        names = [
            "AP", "AP .5", "AP .75", "AP (M)", "AP (L)",
            "AR", "AR .5", "AR .75", "AR (M)", "AR (L)",
        ]

        return list(zip(names, coco_eval.stats))
