# RobustMIPS-PhysicalAI: Surgical Instrument Perception and Reliability Analysis

This research snapshot preserves experiments on surgical instrument pose, instance masks and reliability in ROBUST-MIPS. The CPU risk analysis has been reproduced, while full-dataset inference and evaluation have not been rerun. The original datasets and trained weights must be obtained separately; do not use the outputs for clinical decision-making.

ROBUST-MIPS contains 10,040 images in the converted data: 5,983 training, 663 Stage 1, 514 Stage 2 and 2,880 Stage 3. A conservative count-consistency filter produced 5,630 training frames and 6,335 mask instances. Its quality control is a heuristic, not verification of every annotation.

The completed work uses four-point RTMPose (entry, hinge and two interchangeable tips), a permutation-invariant SimCC loss with a cosine learning-rate schedule, Mask R-CNN with ResNet-50/FPN, and predicted mask/pose association to derive geometric and confidence features. Mask2Former was proposed in the presentation; Mask R-CNN is the model supported by the located training evidence.

```mermaid
flowchart LR
  I[RGB frame] --> P[RTMPose keypoints]
  I --> M[Mask R-CNN instances]
  P --> A[Mask-pose association]
  M --> A
  A --> G[Geometry and confidence features]
  G --> R[Grouped risk ablation]
```

Saved pairwise-tip pose test results are shown below. Values come from the located result JSONs, not a fresh rerun. Baseline overall AP exceeds cosine PIT overall AP.

| Method | AP | AP50 | AP75 | AR |
|---|---:|---:|---:|---:|
| RTMPose baseline, epoch 305 | 74.42 | 83.79 | 75.86 | 78.24 |
| Cosine PIT, epoch 540 | 74.13 | 83.52 | 75.53 | 78.23 |

The epoch-10 Mask R-CNN training log reports Stage 1 mask mAP **0.613** and AP50 **0.901** over 663 images. The presentation gives AP50 0.899; the source found for that value is epoch 12. A separate epoch-10 evaluation could explain the discrepancy, but has not been found. Stage 1 selected the segmentation checkpoint and was then used for fusion and risk development: it is not an independent final test.

For 720 matched Stage 1 predictions, five sequence-disjoint folds gave AUROC 0.6621 using confidence, 0.6813 with mask score, and 0.6835 with mask score and geometry for maximum **labeled** keypoint error >20 pixels. The geometry increment is +0.0022617203825257004, with exploratory paired sequence-bootstrap 95% interval [-0.014947581079232447, +0.02206944899239153]. It includes zero and does not establish a statistically significant geometry-specific improvement. This analysis excludes unmatched predictions and does not include checkpoint selection or model retraining in bootstrap uncertainty. Labeled occluded points are included; missing points are excluded.

A real development case had predicted tip separation **1.50 px**, annotated separation **106.55 px**, and maximum labeled-keypoint error **112.44 px**. The reported mask IoU has not been independently verified. CARTS visibility-aware counterfactual recovery, abstention and active camera reobservation remain proposed; the midterm did not establish closed-loop robot control.

## Research Presentation

[Physical AI Mid Presentation (PDF)](Physical%20AI%20Mid%20Presentation.pdf). This presentation contains a student identifier and embedded laparoscopic examples; review privacy and image redistribution rights before publishing it.

## Dataset Availability

- [ROBUST-MIPS dataset](https://doi.org/10.7303/syn64023381)
- [Original ROBUST-MIS dataset](https://doi.org/10.7303/syn18779624)
- [Original Scientific Data publication](https://www.nature.com/articles/s41597-026-06938-5)
- [Official benchmark repository](https://github.com/cai4cai/ROBUST_MIPS_toolpose)
- [Annotation software](https://github.com/cai4cai/tool-pose-annotation-gui)

The dataset authors state that ROBUST-MIPS is licensed under Creative Commons Attribution-NonCommercial-ShareAlike (CC BY-NC-SA): give appropriate credit, use it non-commercially, and share adaptations under the same terms. The paper does not specify a license version; check the provider's current access and license terms, including the original ROBUST-MIS requirements, before use or redistribution. Synapse access may require an account and acceptance of its conditions.

Dataset image and annotation files are not redistributed as a dataset in this repository; obtain them from the official sources. The presentation PDF includes embedded surgical image examples, whose redistribution rights and privacy status require review before it is published.

## Reproduction status

See [dataset preparation](docs/dataset_preparation.md), [training](docs/training.md), [evaluation](docs/evaluation.md), and [reproducibility](docs/reproducibility.md). On the recovered Python 3.10 environment, 13 Phase0 tests and five synthetic geometry checks passed; the SurgGuard rerun matched all 195 saved numeric threshold values exactly. Configurations loaded and all three local checkpoints loaded on CPU with no missing, unexpected or shape-mismatched keys. Single-image CPU inference completed for all three models and produced finite keypoints or masks. The raw SimCC peak response is not a calibrated probability and may exceed one: the cosine-PIT score-range assertion did not pass. This check does not reproduce full-dataset metrics. Copied configurations contain redacted path placeholders; configure them locally. Full dataset processing, model training and end-to-end evaluation have not been rerun. Original feature-level outputs and standalone clinical image files are excluded; see the presentation note above for embedded examples.

The original setup documented an 11 GB GPU; exact minimum hardware and a complete reproducible dependency lock remain unverified. The dataset's authors specify a non-commercial share-alike license; consult the [dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13133286/) and provider before redistribution. The original research code is shared with the author's authorization. See [third-party notices](THIRD_PARTY_NOTICES.md) for external dependencies and exclusions. No blanket software license is asserted.

## Installation and data

For lightweight checks, use a compatible Python 3.10 environment with the observed CPU package versions in `requirements.txt`, then run `python -m unittest discover -s Phase0/tests -v`. Full OpenMMLab execution requires a separately configured compatible PyTorch, MMPose and MMDetection stack, project-specific modules, local datasets and checkpoints. The exact environment is not a verified lock; see [reproducibility](docs/reproducibility.md). Prepare the official data using [dataset preparation](docs/dataset_preparation.md), keeping images and annotations local.

Six resolved configurations with unresolved upstream redistribution provenance, the upstream swap evaluator, and three derived result artifacts are excluded from Git and remain local. The inherited configurations and full model-evaluation commands need the missing resolved files and an authorized copy of the upstream evaluator; see [reproducibility](docs/reproducibility.md). This repository is not a standalone reproduction environment.

## Reference

Han, Z., Budd, C., Zhang, G., Tian, H., Bergeles, C. & Vercauteren, T. “ROBUST-MIPS: A Combined Skeletal Pose and Instance Segmentation Dataset for Laparoscopic Surgical Instruments.” *Scientific Data* 13, 684 (2026). [doi:10.1038/s41597-026-06938-5](https://doi.org/10.1038/s41597-026-06938-5).
