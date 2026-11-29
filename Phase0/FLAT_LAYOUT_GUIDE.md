# Phase 0 with the converted ROBUST-MIPS / MMPose dataset

The official `ROBUST_MIPS_toolpose/utilities/reorganizedata.py` flattens source
`raw.png` and `raw.json` files into `training/img`, `training/json` etc. The
original hierarchy is no longer present, but the flattened image basenames
retain surgery/procedure/frame fields, e.g.
`Training__Surgery__Procedure__Frame.png` or `Testing__Stage_1__Surgery__Procedure__Frame.png`.

`phase0.py` auto-detects two layouts:

* Original: `ROOT/Training-or-training/Surgery/Procedure/Frame/raw.json` (note:
  the original CLI's hierarchy recognition is limited to lowercase top-level
  `training/val/testing` as in its initial contract).
* Flattened: `ROOT/cocoformat_train.json`, `cocoformat_val.json`,
  `cocoformat_test.json`, plus `ROOT/training/img/...`, etc.

For flattened records, it prefers an original per-image pose file in
`ROOT/training/json/<image_stem>.json`. Otherwise it parses keypoints from the
COCO JSON. The conversion program creates an all-zero annotation for empty
frames; the code **does not treat these as an instrument**.

## Correct path for the user's WSL machine

```bash
cd /path/to/local-project/Phase0
conda activate surgical_phase0
export DATA=/path/to/local-project/ROBUST_MIPS_toolpose/dataset
```

## Commands that do not need instance masks

```bash
python phase0.py inventory --root "$DATA" --out runs/inventory
python phase0.py pose-audit --root "$DATA" --split training --max-frames 300 --out runs/pose_audit
python phase0.py split --root "$DATA" --seed 42 --folds 3 --out runs/splits.csv
```

Inspect `runs/inventory/inventory.json`, `runs/pose_audit/summary.json`,
`runs/pose_audit/pose_frames.csv`, and `runs/splits.summary.json`.

The `split` command **only writes a procedure-level split plan**. It does not
train any detector or generate out-of-fold candidates. Grouping based on
surgery/procedure fields should be checked against patient identifiers in the
original metadata. Stage 1 (`val`) shares patients with training, so it is
explicitly NOT independent patient-level validation.

## Check whether actual instance segmentation masks exist

```bash
find "$DATA" -type f -name 'instrument_instances.png' | head -5
find /path/to/local-project -type f -name 'instrument_instances.png' -print -quit
```

The published MMPose conversion code copies `raw.png` and `raw.json` into the
flattened dataset, **not** `instrument_instances.png`. Therefore those mask
files may need to be obtained from the full ROBUST-MIPS data archive.

If you have original source masks at `ORIGINAL_ROOT/Training/Surgery/Procedure/Frame/instrument_instances.png`,
or `ORIGINAL_ROOT/Testing/Stage_2/...`, set:

```bash
export ORIGINAL_ROOT=/path/to/original/RobustMIPS
python phase0.py inventory --root "$DATA" --masks-root "$ORIGINAL_ROOT" --out runs/inventory_with_masks
python phase0.py audit --root "$DATA" --masks-root "$ORIGINAL_ROOT" --split training --max-frames 300 --out runs/audit
```

`--masks-root` builds an index keyed by original surgery/procedure/frame, and
checks the original split or test stage. It does not invent a mask–skeleton
correspondence and refuses duplicate keys. Check visual overlays carefully.

Only run `oracle` after you additionally have leakage-controlled Mask2Former
candidate masks, not just COCO bounding boxes or pose predictions.

## Package validation

```bash
python -m unittest discover -s tests -v
```

The synthetic tests are only program logic checks. They do not establish that
actual user data or mask-to-skeleton associations are valid.

## v3 stage handling

`cocoformat_val.json` commonly contains filenames starting with `Testing__Stage_1__`; v3 interprets these as official Stage 1. `cocoformat_test.json` contains `Testing__Stage_2__` or `Testing__Stage_3__`. v3 preserves stage in `splits.csv`; official test subsets are named `official_test_stage2` and `official_test_stage3`.
