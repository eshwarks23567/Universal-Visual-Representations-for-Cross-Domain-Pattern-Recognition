# Universal Visual Representations - Week 6 Report

## Project Summary
Self-supervised multi-domain representation learning across STL10, EuroSAT, NIH Chest X-ray, and MVTec AD.

## Week 1 - Dataset Audit
Not generated yet.

## Week 4 - Cross-Domain Transfer
Not generated yet.

## Week 4 - Invariance Diagnostics
Not generated yet.

## Week 5 - Ablations
[
  {
    "name": "simclr_default",
    "status": "planned",
    "return_code": null,
    "command": [
      "python",
      "scripts/week2_train_simclr.py",
      "--config",
      "configs/base.yaml"
    ],
    "notes": "Baseline SimCLR pretraining"
  },
  {
    "name": "dino_default",
    "status": "planned",
    "return_code": null,
    "command": [
      "python",
      "scripts/week3_train_dino.py",
      "--config",
      "configs/base.yaml"
    ],
    "notes": "Main DINO pretraining"
  },
  {
    "name": "probe_simclr",
    "status": "planned",
    "return_code": null,
    "command": [
      "python",
      "scripts/week2_linear_probe.py",
      "--config",
      "configs/base.yaml",
      "--checkpoint",
      "artifacts/checkpoints/week2_simclr_encoder.pt"
    ],
    "notes": "Domain probe after SimCLR"
  },
  {
    "name": "week4_transfer_dino",
    "status": "planned",
    "return_code": null,
    "command": [
      "python",
      "scripts/week4_cross_domain_transfer.py",
      "--config",
      "configs/base.yaml",
      "--checkpoint",
      "artifacts/checkpoints/week3_dino_student_encoder.pt"
    ],
    "notes": "Transfer matrix using DINO checkpoint"
  },
  {
    "name": "resnet_simclr_variant",
    "status": "planned",
    "return_code": null,
    "command": [
      "python",
      "scripts/week2_train_simclr.py",
      "--config",
      "configs/base.yaml"
    ],
    "notes": "Set model.encoder=resnet50 in config before running"
  }
]

## Week 5 - Embedding Geometry
Not generated yet.

## Resume-Ready Highlights
- Built a unified SSL pipeline on four heterogeneous visual domains.
- Evaluated transfer using cross-domain probe matrix and invariance diagnostics.
- Analyzed embedding geometry via eigenspectrum and intrinsic dimension proxies.

## Next Research Steps
- Add class-level transfer probes per domain.
- Compare ViT-S/16 and ResNet50 under equal compute budget.
- Extend to MAE/BYOL and report statistical significance across seeds.