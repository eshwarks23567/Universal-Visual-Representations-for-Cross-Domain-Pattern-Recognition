# Universal Visual Representations for Cross-Domain Pattern Recognition

A professional self-supervised learning pipeline and dashboard for pattern recognition across heterogeneous visual domains:
- **STL10** (Natural Images)
- **EuroSAT** (Satellite Imagery)
- **NIH Chest X-ray** (Medical Imaging)
- **MVTec AD** (Industrial Anomaly Detection)

## 1) Architecture Overview

This project implements a 6-week research pipeline:
1. **Week 1:** Dataset Audit & Preprocessing
2. **Week 2:** SimCLR Pre-training & Domain Probing
3. **Week 3:** DINO (Self-Distillation) Training & UMAP Visualization
4. **Week 4:** Cross-Domain Transfer Analysis & Invariance Diagnostics
5. **Week 5:** Ablation Studies & Embedding Geometry Analysis
6. **Week 6:** Automated Insight Generation

## 2) Quick Start

### Backend Setup
```bash
pip install -r requirements.txt
```

### Frontend Dashboard
The project features a professional, low-fidelity Next.js dashboard to monitor pipeline progress and visualize results.
```bash
cd frontend
npm install
npm run dev
```
Navigate to [http://localhost:3000](http://localhost:3000).

## 3) Data Configuration

Edit [configs/base.yaml](configs/base.yaml) to point to your local dataset roots.

If you need to download the datasets from Kaggle:
```powershell
powershell -ExecutionPolicy Bypass -File scripts/download_datasets.ps1
```

## 4) Pipeline Execution

Run the scripts sequentially to populate the dashboard:

```bash
# Week 1
python scripts/week1_data_audit.py --config configs/base.yaml

# Week 2
python scripts/week2_train_simclr.py --config configs/base.yaml
python scripts/week2_linear_probe.py --config configs/base.yaml --checkpoint artifacts/checkpoints/week2_simclr_encoder.pt

# Week 3
python scripts/week3_train_dino.py --config configs/base.yaml
python scripts/evaluate_embeddings.py --config configs/base.yaml --checkpoint artifacts/checkpoints/week3_dino_student_encoder.pt

# Week 4
python scripts/week4_cross_domain_transfer.py --config configs/base.yaml
python scripts/week4_invariance_diagnostics.py --config configs/base.yaml

# Week 5
python scripts/week5_ablation_runner.py --config configs/base.yaml
python scripts/week5_embedding_geometry.py --config configs/base.yaml

# Week 6
python scripts/week6_generate_report.py --config configs/base.yaml
```

## 5) Project Structure

- `src/`: Core Python modules (data loaders, model backbones, SSL implementations)
- `scripts/`: Weekly research scripts
- `frontend/`: Next.js TypeScript dashboard
- `artifacts/`: Generated JSON data, plots, and checkpoints
- `configs/`: YAML configuration files

# Universal-Visual-Representations-for-Cross-Domain-Pattern-Recognition
