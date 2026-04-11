# Universal Visual Representations - Week 6 Report

## Project Summary
Self-supervised multi-domain representation learning across STL10, EuroSAT, NIH Chest X-ray, and MVTec AD.

## Week 1 - Dataset Audit
{
  "stl10": 150,
  "eurosat": 150,
  "nih_chest_xray": 150,
  "mvtec_ad": 150
}

## Week 4 - Cross-Domain Transfer
{
  "domains": [
    "stl10",
    "eurosat",
    "nih_chest_xray",
    "mvtec_ad"
  ],
  "transfer_matrix": [
    [
      1.0,
      0.0,
      0.0,
      0.0
    ],
    [
      0.0,
      1.0,
      0.0,
      0.0
    ],
    [
      0.0,
      0.0,
      1.0,
      0.0
    ],
    [
      0.0,
      0.0,
      0.0,
      1.0
    ]
  ]
}

## Week 4 - Invariance Diagnostics
{
  "domains": [
    "stl10",
    "eurosat",
    "nih_chest_xray",
    "mvtec_ad"
  ],
  "domain_probe_accuracy": 0.25833333333333336,
  "silhouette_by_domain": 0.5752363801002502,
  "centroid_distance_matrix": [
    [
      0.0,
      9.223397254943848,
      26.14341926574707,
      0.4192405343055725
    ],
    [
      9.223397254943848,
      0.0,
      25.90639305114746,
      9.296107292175293
    ],
    [
      26.14341926574707,
      25.90639305114746,
      0.0,
      26.424924850463867
    ],
    [
      0.4192405343055725,
      9.296107292175293,
      26.424924850463867,
      0.0
    ]
  ]
}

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
{
  "embedding_dim": 384,
  "sample_count": 600,
  "top10_explained_variance": 0.9999930521225651,
  "participation_ratio_dimension": 1.2260011564831943,
  "isotropy_ratio": 8.137510687597189e-15
}

## Resume-Ready Highlights
- Built a unified SSL pipeline on four heterogeneous visual domains.
- Evaluated transfer using cross-domain probe matrix and invariance diagnostics.
- Analyzed embedding geometry via eigenspectrum and intrinsic dimension proxies.

## Next Research Steps
- Add class-level transfer probes per domain.
- Compare ViT-S/16 and ResNet50 under equal compute budget.
- Extend to MAE/BYOL and report statistical significance across seeds.