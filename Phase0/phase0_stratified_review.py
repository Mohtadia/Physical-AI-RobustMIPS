#!/usr/bin/env python3
"""Stratified manual-review gallery for ROBUST-MIPS Phase 0 v3 audits.

Run from the Phase0 folder so `import phase0` finds the existing audit code.

Uses existing labels without modifying them. Overlaid assignments are suggestions.
"""
import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

import phase0

CATEGORIES = (
    ("COUNT_MISMATCH", "count_mismatch"),
    ("LOW_KEYPOINT_SUPPORT", "low_support"),
    ("POSE_HAS_NO_VISIBLE_HINGE_OR_TIPS", "no_visible_points"),
    ("AMBIGUOUS_ASSOCIATION", "ambiguous"),
    ("", "unflagged_control"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--masks-root", required=True)
    parser.add_argument("--audit-csv", default="runs/mask_pose_audit_full/frames.csv")
    parser.add_argument("--out", default="runs/stratified_review")
    parser.add_argument("--per-procedure", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = Path(args.out)
    images_out = out / "overlays"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    with open(args.audit_csv, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    records = {r["frame"]: r for r in phase0.discover(args.root, args.masks_root)}
    by_proc = defaultdict(list)
    for row in rows:
        if row["frame"] in records:
            by_proc[row["procedure"]].append(row)

    selection = []
    for proc, group in sorted(by_proc.items()):
        chosen = set()
        # Prefer balanced sampling of each failure type. Include one
        # apparently clean frame to measure errors missed by automated flags.
        ordered_types = ["COUNT_MISMATCH", "LOW_KEYPOINT_SUPPORT", "POSE_HAS_NO_VISIBLE_HINGE_OR_TIPS", "AMBIGUOUS_ASSOCIATION", ""]
        for category in ordered_types:
            options = [r for r in group if r["frame"] not in chosen and
                       ((category in r["flags"].split(";")) if category else not r["flags"])]
            if options and len(chosen) < args.per_procedure:
                row = rng.choice(options)
                chosen.add(row["frame"])
                selection.append((row, category or "unflagged_control"))
        # Fill any slots from remaining flags (only if they exist).
        remaining = [r for r in group if r["frame"] not in chosen]
        rng.shuffle(remaining)
        for row in remaining[:max(0, args.per_procedure - len(chosen))]:
            selection.append((row, "additional"))

    entries = []
    for idx, (row, reason) in enumerate(selection, 1):
        rec = records[row["frame"]]
        poses = phase0.record_poses(rec)
        label_map, _ = phase0.read_labelmap(rec["mask"])
        ids, masks = phase0.masks_from_label(label_map)
        scores, _ = phase0.compat_matrix(masks, poses)
        pairs = phase0.best_pairs(scores, min_score=-1)
        phase0.maybe_visual(rec, poses, ids, label_map, pairs, True, images_out, len(selection), idx - 1)
        overlay_name = row["frame"].replace("/", "__") + ".jpg"
        entries.append({
            "procedure": row["procedure"],
            "original_frame": row["frame"],
            "reason_sampled": reason,
            "flags": row["flags"],
            "gt_mask_count": row["gt_mask_count"],
            "gt_pose_count": row["gt_pose_count"],
            "overlay": str(images_out / overlay_name),
            "manual_verdict": "",  # e.g. correct, mismatched, uncertain
            "notes": "",
        })
    if entries:
        with open(out / "review_manifest.csv", "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)
    print(f"Rendered {len(entries)} overlays across {len(by_proc)} procedures")
    print(f"Review spreadsheet: {out / 'review_manifest.csv'}")
    print(f"Image folder: {images_out}")
    print("Sample counts:", dict(Counter(reason for _, reason in selection)))
    print("Do not use the automatic correspondences as validated labels without review.")


if __name__ == "__main__":
    main()
