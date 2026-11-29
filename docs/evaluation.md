# Evaluation

The locally retained pose results in `results/` are saved aggregate pairwise-tip COCO metrics. These result files are excluded from the upload preview pending redistribution review. They were computed using locally retained evaluation configs under `surgicaltool_bm/ablations/training/results/`, which are excluded from Git pending upstream provenance; these refer to local annotations, detector boxes and checkpoints. Configure paths and verify the exact versions before running `tools/test.py`. Mask R-CNN epoch-10 and epoch-12 metrics must not be mixed. The original feature table is local and excluded from this release.

The following command uses the retained risk script's supported arguments and writes to a new output file. Replace the input placeholder with the original local feature table. It evaluates all 10, 20 and 50 px cutoffs; the slide corresponds to 20. With the recovered Python 3.10 environment and original feature export, this procedure reproduced all 195 saved numeric threshold results exactly; output was saved separately from the original evidence.

```bash
cd surgicaltool_bm
python experiments/surgguard/scripts/surgguard_incremental_geometry_v3.py \
  --input /path/to/local/stage1_fusion_all.json \
  --output validation-output/incremental_geometry_v3.json \
  --folds 5 --bootstrap 1000 --seed 21 --budget 0.2
```
