import json
import csv
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from pycocotools import mask as mask_utils
except ImportError:
    from xtcocotools import mask as mask_utils


ROOT = Path("/path/to/local-project/RobustMIPS")

OUTPUT = Path("ablations/surgguard/data")
OUTPUT.mkdir(parents=True, exist_ok=True)

SPLITS = {
    "train": ROOT / "Training",
    "val_stage1": ROOT / "Testing/Stage_1",
}


def convert(split_name, split_root):
    images = []
    annotations = []
    mappings = []

    annotation_id = 1
    empty_images = 0
    label_histogram = {}

    mask_paths = sorted(
        split_root.rglob("instrument_instances.png")
    )

    for image_id, mask_path in enumerate(mask_paths, start=1):
        image_path = mask_path.parent / "raw.png"

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        with Image.open(mask_path) as im:
            mask = np.asarray(im)

        if mask.ndim != 2:
            raise ValueError(
                f"Expected grayscale instance mask: {mask_path}"
            )

        height, width = mask.shape

        with Image.open(image_path) as rgb:
            if rgb.size != (width, height):
                raise ValueError(
                    f"Image/mask size mismatch: {image_path}"
                )

        relative_image = str(
            image_path.relative_to(ROOT)
        )

        images.append({
            "id": image_id,
            "file_name": relative_image,
            "width": width,
            "height": height,
        })

        labels = [
            int(v) for v in np.unique(mask)
            if int(v) != 0
        ]

        if not labels:
            empty_images += 1

        for value in labels:
            label_histogram[value] = (
                label_histogram.get(value, 0) + 1
            )

            binary = (mask == value).astype(np.uint8)

            if not binary.any():
                continue

            rle = mask_utils.encode(
                np.asfortranarray(binary)
            )

            rle["counts"] = rle["counts"].decode("ascii")

            ys, xs = np.nonzero(binary)

            x1 = int(xs.min())
            y1 = int(ys.min())
            x2 = int(xs.max()) + 1
            y2 = int(ys.max()) + 1

            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": 1,
                "segmentation": rle,
                "area": int(binary.sum()),
                "bbox": [
                    x1, y1,
                    x2 - x1, y2 - y1
                ],
                "iscrowd": 0,
            })

            mappings.append({
                "annotation_id": annotation_id,
                "image_id": image_id,
                "image_file": relative_image,
                "mask_file": str(mask_path.relative_to(ROOT)),
                "mask_value": value,
                "pixel_area": int(binary.sum()),
            })

            annotation_id += 1

    coco = {
        "info": {
            "description": "ROBUST-MIPS instance segmentation",
            "split": split_name,
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{
            "id": 1,
            "name": "instrument",
            "supercategory": "surgical_tool",
        }],
    }

    json_path = OUTPUT / f"seg_{split_name}.json"
    json_path.write_text(json.dumps(coco))

    mapping_path = OUTPUT / f"seg_{split_name}_mapping.csv"

    with mapping_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "annotation_id",
                "image_id",
                "image_file",
                "mask_file",
                "mask_value",
                "pixel_area",
            ],
        )
        writer.writeheader()
        writer.writerows(mappings)

    print(f"\n===== {split_name.upper()} =====")
    print("Frames:", len(images))
    print("Instrument instances:", len(annotations))
    print("Empty-mask frames:", empty_images)
    print("Instance labels:", label_histogram)
    print("COCO JSON:", json_path)
    print("Instance mapping:", mapping_path)

    assert len(images) == len(mask_paths)


for split_name, split_root in SPLITS.items():
    convert(split_name, split_root)

print("\nSegmentation conversion complete.")
print("Stage 2 and Stage 3 were not processed.")
