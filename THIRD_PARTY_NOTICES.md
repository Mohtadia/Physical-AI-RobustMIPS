# Third-party notices and provenance

- [MMPose](https://github.com/open-mmlab/mmpose) is distributed under Apache License 2.0. Its retained license and notices are in `third_party/mmpose/`. OpenMMLab-derived tools retain their copyright headers. The observed local MMPose source commit is `5408bc76f5b848cf925a0d1857899011d8c5b497`.
- [ROBUST-MIPS benchmark code](https://github.com/cai4cai/ROBUST_MIPS_toolpose) provides pose data handling and a swap evaluator. Its README states terms for the dataset but does not unambiguously grant a license for all software. The local `swap_coco_metric.py` is byte-identical to the benchmark snapshot and excluded from Git until its redistribution rights are clarified. Configurations may require an authorized local copy; see `docs/reproducibility.md`.
- The [ROBUST-MIPS dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13133286/) describes CC BY-NC-SA terms and source-data non-commercial restrictions. The dataset, images, annotations, weights and per-image feature exports are not included. Confirm the provider's actual terms before use or redistribution.

No license is asserted for the entire research release. The author has authorized sharing her original research implementations and configurations. Redistribution permission for the upstream swap evaluator and provenance of six expanded configurations remain unresolved; these files are excluded from Git. Derived result artifacts remain local pending rights review.

- [MMDetection](https://github.com/open-mmlab/mmdetection) is an OpenMMLab project distributed under Apache License 2.0. The retained project-specific Mask R-CNN configuration references an external MMDetection base configuration. Expanded resolved copies remain excluded while provenance is reviewed.
