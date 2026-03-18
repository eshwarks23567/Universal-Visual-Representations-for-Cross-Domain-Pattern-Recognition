from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st

st.set_page_config(page_title="Universal Visual Representations", layout="wide")
st.title("Learning Universal Visual Representations")
st.caption("Cross-domain SSL demo for STL10, EuroSAT, NIH Chest X-ray, and MVTec AD")

artifacts_dir = Path("artifacts")
summary_path = artifacts_dir / "week1_dataset_summary.json"
embed_path = artifacts_dir / "embeddings" / "embeddings.npy"
labels_path = artifacts_dir / "embeddings" / "domain_labels.npy"
plot_path = artifacts_dir / "embeddings" / "umap_domain.png"
transfer_json = artifacts_dir / "week4" / "cross_domain_transfer.json"
transfer_plot = artifacts_dir / "week4" / "cross_domain_transfer.png"
invariance_json = artifacts_dir / "week4" / "invariance_diagnostics.json"
ablation_json = artifacts_dir / "week5" / "ablation_plan_results.json"
geometry_json = artifacts_dir / "week5" / "embedding_geometry.json"
geometry_plot = artifacts_dir / "week5" / "eigenspectrum.png"
report_path = Path("PROJECT_REPORT.md")

left, right = st.columns(2)

with left:
    st.subheader("Week 1 Dataset Audit")
    if summary_path.exists():
        st.json(summary_path.read_text(encoding="utf-8"))
    else:
        st.info("Run: python scripts/week1_data_audit.py")

with right:
    st.subheader("Week 2/3 Embedding Status")
    if embed_path.exists() and labels_path.exists():
        embeddings = np.load(embed_path)
        labels = np.load(labels_path)
        st.metric("Embedding vectors", int(embeddings.shape[0]))
        st.metric("Embedding dimension", int(embeddings.shape[1]))
        st.metric("Domains present", int(np.unique(labels).shape[0]))
    else:
        st.info("Run training + evaluation to generate embeddings.")

st.subheader("UMAP Visualization")
if plot_path.exists():
    st.image(str(plot_path), use_container_width=True)
else:
    st.warning("No UMAP yet. Run: python scripts/evaluate_embeddings.py --checkpoint artifacts/checkpoints/week3_dino_student_encoder.pt")

st.subheader("Week 4 Cross-Domain Transfer")
if transfer_json.exists():
    st.json(transfer_json.read_text(encoding="utf-8"))
    if transfer_plot.exists():
        st.image(str(transfer_plot), use_container_width=True)
else:
    st.info("Run: python scripts/week4_cross_domain_transfer.py --config configs/base.yaml --checkpoint artifacts/checkpoints/week3_dino_student_encoder.pt")

st.subheader("Week 4 Invariance Diagnostics")
if invariance_json.exists():
    st.json(invariance_json.read_text(encoding="utf-8"))
else:
    st.info("Run: python scripts/week4_invariance_diagnostics.py --config configs/base.yaml --checkpoint artifacts/checkpoints/week3_dino_student_encoder.pt")

st.subheader("Week 5 Ablation and Geometry")
if ablation_json.exists():
    st.json(ablation_json.read_text(encoding="utf-8"))
else:
    st.info("Run: python scripts/week5_ablation_runner.py --config configs/base.yaml")

if geometry_json.exists():
    st.json(geometry_json.read_text(encoding="utf-8"))
    if geometry_plot.exists():
        st.image(str(geometry_plot), use_container_width=True)
else:
    st.info("Run: python scripts/week5_embedding_geometry.py --config configs/base.yaml --checkpoint artifacts/checkpoints/week3_dino_student_encoder.pt")

st.subheader("Week 6 Report")
if report_path.exists():
    st.success(f"Generated: {report_path}")
    st.code(report_path.read_text(encoding="utf-8")[:3000])
else:
    st.info("Run: python scripts/week6_generate_report.py --config configs/base.yaml")

st.subheader("Run Commands")
st.code(
    "\n".join(
        [
            "pip install -r requirements.txt",
            "python scripts/week1_data_audit.py --config configs/base.yaml",
            "python scripts/week2_train_simclr.py --config configs/base.yaml",
            "python scripts/week2_linear_probe.py --config configs/base.yaml --checkpoint artifacts/checkpoints/week2_simclr_encoder.pt",
            "python scripts/week3_train_dino.py --config configs/base.yaml",
            "python scripts/evaluate_embeddings.py --config configs/base.yaml --checkpoint artifacts/checkpoints/week3_dino_student_encoder.pt",
            "python scripts/week4_cross_domain_transfer.py --config configs/base.yaml --checkpoint artifacts/checkpoints/week3_dino_student_encoder.pt",
            "python scripts/week4_invariance_diagnostics.py --config configs/base.yaml --checkpoint artifacts/checkpoints/week3_dino_student_encoder.pt",
            "python scripts/week5_ablation_runner.py --config configs/base.yaml",
            "python scripts/week5_embedding_geometry.py --config configs/base.yaml --checkpoint artifacts/checkpoints/week3_dino_student_encoder.pt",
            "python scripts/week6_generate_report.py --config configs/base.yaml",
            "streamlit run app/streamlit_app.py",
        ]
    )
)
