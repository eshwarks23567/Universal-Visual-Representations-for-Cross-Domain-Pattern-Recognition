from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.datasets import MultiDomainDataset, resolve_kaggle_domain_roots
from src.data.transforms import build_transforms
from src.models.backbones import build_encoder
from src.utils.config import ensure_dir, load_yaml


def extract_features(encoder, loader, device):
    encoder.eval()
    feats = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Extract features", leave=False):
            x = batch["image"].to(device, non_blocking=True)
            features = encoder(x).cpu().numpy()
            feats.append(features)
    return np.concatenate(feats, axis=0)


def intrinsic_dimension_participation_ratio(eigenvalues: np.ndarray) -> float:
    denom = np.sum(eigenvalues**2) + 1e-12
    num = (np.sum(eigenvalues) ** 2)
    return float(num / denom)


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 5: Embedding geometry analysis")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transforms = build_transforms(cfg["data"]["image_size"])
    domain_roots = resolve_kaggle_domain_roots(cfg["data"]["domains"])
    dataset = MultiDomainDataset(
        domain_roots=domain_roots,
        transform=transforms["eval"],
        sample_limit_per_domain=cfg["data"].get("probe_sample_limit_per_domain", 1000),
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=True,
    )

    encoder = build_encoder(cfg["model"]["encoder"], pretrained=False).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    encoder.load_state_dict(checkpoint["encoder"])

    embeddings = extract_features(encoder, loader, device)
    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    cov = np.cov(centered, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(cov)
    eigenvalues = np.sort(np.clip(eigenvalues, a_min=0.0, a_max=None))[::-1]

    explained = eigenvalues / (np.sum(eigenvalues) + 1e-12)
    cumulative = np.cumsum(explained)
    top10_ratio = float(cumulative[min(9, len(cumulative) - 1)])
    pr_dim = intrinsic_dimension_participation_ratio(eigenvalues)
    isotropy = float(np.min(eigenvalues + 1e-12) / np.max(eigenvalues + 1e-12))

    metrics = {
        "embedding_dim": int(embeddings.shape[1]),
        "sample_count": int(embeddings.shape[0]),
        "top10_explained_variance": top10_ratio,
        "participation_ratio_dimension": pr_dim,
        "isotropy_ratio": isotropy,
    }

    out_dir = ensure_dir(Path(cfg["paths"]["artifacts_dir"]) / "week5")
    (out_dir / "embedding_geometry.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    plt.figure(figsize=(8, 5))
    k = min(100, len(explained))
    plt.plot(range(1, k + 1), explained[:k])
    plt.xlabel("Component Index")
    plt.ylabel("Explained Variance Ratio")
    plt.title("Week 5 Eigenspectrum (Top 100)")
    plt.tight_layout()
    plt.savefig(out_dir / "eigenspectrum.png", dpi=180)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
