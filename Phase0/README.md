# Phase 0 v3: ROBUST-MIPS flattened filename fix

**Changes from v2:** The original converted ROBUST-MIPS filenames use `Testing__Stage_1__Surgery__Procedure__Frame.png` for validation and `Testing__Stage_2__...` / `Testing__Stage_3__...` for testing. v2 only recognized an older compact prefix. v3 handles both. Split CSVs now carry a `stage` column and place Stage 2 and Stage 3 into distinct official subsets (`official_test_stage2` and `official_test_stage3`). This is a parser/manifest correction, not a new trained model.

**For user on WSL:**

```bash
cd /path/to/local-project/Phase0
conda activate surgical_phase0
export DATA="/path/to/local-project/ROBUST_MIPS_toolpose/dataset"
python -m unittest discover -s tests -v
python phase0.py inventory --root "$DATA" --out runs/inventory
python phase0.py pose-audit --root "$DATA" --split training --max-frames 300 --out runs/pose_audit
python phase0.py split --root "$DATA" --seed 42 --folds 3 --out runs/splits.csv
```

The converted training dataset may contain no `instrument_instances.png`. Use `pose-audit` until original instance masks are available. The output of `split` is a proposed procedure-level plan, not proof of patient-level isolation. Official Stage 1 includes patients from training and must not be treated as a patient-independent test.

---

# Converted ROBUST-MIPS dataset (MMPose)

**If your dataset has `cocoformat_train.json` and `training/img/`, read [`FLAT_LAYOUT_GUIDE.md`](FLAT_LAYOUT_GUIDE.md) first.** It contains the correct `pose-audit` command, which runs before instance masks are available. The original `audit` command still requires instance segmentation masks.

# Phase 0: ROBUST-MIPS surgical pose and mask feasibility

This is a **research pilot** to audit ROBUST-MIPS annotations and measure the available mask-candidate headroom. It does not train Mask2Former, reproduce the graph selector, prove mask/pixel IDs correspond to pose IDs, or validate clinical/robotic safety.

## 0. Environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Python 3.10+ recommended. Scripts need CPU only. GPU is needed only for training/inference in an external detector.

## 1. Dataset layout

Use **original hierarchical** ROBUST-MIPS extraction (not the flattened MMPose dataset):

```
ROBUST-MIPS/
  training/
    <surgery_type>/<procedure_id>/<frame_id>/
      raw.png
      raw.json
      instrument_instances.png
  val/                # ROBUST-MIS Stage1; patients overlap training
    ...
  testing/            # ROBUST-MIS Stage2+3; preserve untouched
    ...
```

The dataset must be obtained from its official provider, <https://doi.org/10.7303/syn64023381>. Review its non-commercial and attribution terms. **Never send patient images to public services without authorization.**

The reader supports original `raw.json` with a list of instrument dictionaries, each containing four entries under `nodes` and `tags`; it does not assume any official mask-to-pose identity correspondence. Unrecognized schema triggers an error, not a silent guess. For flattened `training/img` and `training/json` layouts, recover the original procedure identifiers first.

## 2. Start on real data: inventory and audit

```bash
export DATA=/absolute/path/to/ROBUST-MIPS
python phase0.py inventory --root "$DATA" --out runs/inventory
python phase0.py audit --root "$DATA" --split training --max-frames 300 --out runs/audit
```

Review `runs/audit/summary.json`, `frames.csv`, `pose_mask_suggestions.csv`, and `manual_review/*.jpg`.

The association heuristic checks **visible HingePoint, Tip1 and Tip2**, ignoring EntryPoint because its definition is tied to image/FOV and sometimes lies beyond boundaries. It allows 5 px near-boundary tolerance. It flags count mismatch, weak geometric support and ambiguous associations. **Manual review and original file inspection are mandatory.** For genuine mask-to-pose labels, verify instance pixel ID agreement from source metadata or carefully reviewed images. If the original masks have nontrivial palettes, inspect `png_mode` and pixel values in the CSV.

To audit all training frames after checking a sample, omit `--max-frames` or use `--max-frames 0`.

## 3. Procedure-level training/development split

```bash
python phase0.py split --root "$DATA" --seed 42 --folds 3 --out runs/splits.csv
```

`runs/splits.csv` uses only original `training` procedures for `development_train` and `development_validation`. It explicitly excludes `val` (Stage1 shared-patient) and `testing` (Stage2/3) from the development experiment. It assigns each development training procedure to one upstream cross-fit fold. **This is a split manifest only.** You must train detector folds separately, each on *other* training procedures, and export predictions only for the held-out fold. Train a distinct detector on all `development_train` procedures to export predictions for `development_validation`. Never use Stage2/3 for tuning.

Verify identifiers correspond to actual patients/procedures against source metadata. If there are too few training procedures, reduce folds or gather more data. The upstream model training procedure should also use case-disjoint data and model selection.

## 4. Candidate export format (requires pretrained/trained detector)

Each frame gets one compressed `.npz` containing:

```python
import numpy as np
np.savez_compressed('/path/to/frame.npz',
                    masks=predicted_masks.astype(np.uint8),  # [N,H,W] bool/0-1
                    scores=predicted_scores.astype(np.float32)) # [N]
```

- Candidate masks MUST already align with the full-resolution GT pixel grid, and be **per instrument instance**, not a single union mask.
- Float masks are treated as probabilities in [0,1] and thresholded at 0.5; logits are rejected.
- Export low-confidence candidates and retain duplicates. For faithful replication of the paper, use *pre-NMS query outputs*, not default postprocessed detections.
- Do not export detector predictions on an image that upstream detector saw during training (except for separate diagnostics explicitly labelled *in-sample*).
- Candidate scores should represent confidence from the same detector; top-k only checks their ordering.

Write a JSONL manifest. Each record has a `frame` path relative to DATA and a `npz` path relative to the JSONL directory (or absolute):

```json
{"frame":"training/rectal/Proc01/frame_0001","npz":"npz/training__rectal__Proc01__frame_0001.npz"}
```

If `.npz` outputs match `<PRED_ROOT>/<frame_rel_path>.npz`, generate JSONL automatically:

```bash
python examples/build_candidate_manifest.py --data "$DATA" \
    --npz-root /path/to/outputs --out runs/candidates.jsonl
```

**Training Mask2Former and extracting raw queries is not implemented here.** Its MMDetection/Detectron2 version, pretrained weights, training split and raw-query API need to be identified on your machine. A different postprocessed output changes the candidate-ceiling experiment and must be reported.

### Optional MMDetection 3.x checkpoint adapter (postprocessed output only)

If you already have an instance-segmentation checkpoint trained **without** the selected internal-validation procedures, run the following in its MMDetection environment:

```bash
python examples/export_mmdet_postprocessed.py --root "$DATA" \
  --split-csv runs/splits.csv --subset development_validation \
  --config /path/to/mask2former_config.py \
  --checkpoint /path/to/heldout_detector.pth \
  --device cuda:0 --out runs/mmdet_export \
  --i-verified-checkpoint-did-not-train-on-this-subset

python phase0.py oracle --root "$DATA" --manifest runs/splits.csv \
  --subset development_validation \
  --candidates runs/mmdet_export/candidates.jsonl \
  --out runs/oracle_postprocessed --strict
```

This uses MMDetection's `pred_instances`, which generally contains **postprocessed** detections, **not the raw 100 low-confidence queries**. It is useful as a first smoke test but may understate the true oracle ceiling. A faithful original-paper comparison needs a detector-specific raw-query export implementation.

## 5. Oracle candidate and pose feasibility tests

```bash
python phase0.py oracle --root "$DATA" \
  --manifest runs/splits.csv --subset development_validation \
  --candidates runs/candidates.jsonl --out runs/oracle --strict
```

Output `runs/oracle/oracle_frames.csv` and `summary.json` provide:

- Candidate recall at mask IoU >= 0.5, number of missed reference instruments.
- Free-cardinality oracle ceiling `2m/(g+m)` for positive frames, where `m` is the size of a maximum matching.
- Fixed-true-cardinality oracle ceiling `m/g` where `N >= g`; missing-count infeasibility is separately reported through `oracle_capped`.
- Fixed-true-cardinality top-k and simple IoU-greedy pilot controls.
- GT-pose matching probe with the same fixed true count, and a **same-count, different-procedure wrong-frame pose** negative control (unavailable when no other selected procedure has the same count). This checks whether even ground-truth landmarks help, not whether predicted poses will.
- Mean performance **equal-weighted by procedure**, and paired procedure-bootstrap confidence intervals across cases. Do not interpret small-sample CIs as powerful hypothesis tests.

The pilot **does not** compare to the original trained graph, nor predict cardinality, nor include a trainable geometry-structured selector. That work follows only if there is headroom. False activation on empty frames must be measured after adding a predicted presence/count model; oracle true count makes empty-frame activations trivially zero. Selection ceilings are computed on positive frames.

## 6. Verify package without clinical data

```bash
python examples/make_demo.py
python phase0.py inventory --root examples/synthetic_robust_mips --out examples/demo_run/inventory
python phase0.py audit --root examples/synthetic_robust_mips --max-frames 0 --out examples/demo_run/audit
python phase0.py split --root examples/synthetic_robust_mips --folds 2 --out examples/demo_run/splits.csv
python phase0.py oracle --root examples/synthetic_robust_mips \
    --manifest examples/demo_run/splits.csv --subset development_validation \
    --candidates examples/synthetic_predictions/candidates.jsonl \
    --out examples/demo_run/oracle --strict
```

Synthetic results are demonstration only. The first real milestone is a verified data audit, **not** a publishable F1 gain.

## 7. Go/no-go interpretation

1. Verify source masks and poses can be reliably linked after **manual** audit. The heuristic itself cannot certify matching IDs.
2. Quantify candidate ceiling and compare it to a fixed-true-count score baseline. If most errors are due to missing candidates, focus on candidate generation rather than selection.
3. Measure whether correct GT poses improve fixed-count selection over score-only, IoU-greedy, and same-count wrong-frame poses. The GT poses include information unavailable at deployment, so this is diagnostic only.
4. Plan final minimal effects and statistical power from pilot **per-procedure** differences. Do not tune or accept/reject on the official Stage2/3 test.
5. Cross-fit upstream candidate generation before training any learned selector to avoid overly clean in-sample upstream predictions.

## Sources used to design the input format

- Han et al. *ROBUST-MIPS*, Scientific Data 2026, https://doi.org/10.1038/s41597-026-06938-5
- https://github.com/cai4cai/ROBUST_MIPS_toolpose
- Zhang and Zhang, *Topology-Aware Query Selection*, https://arxiv.org/abs/2608.11607
- https://github.com/yqjyzzz/structured-instance-set-selection
