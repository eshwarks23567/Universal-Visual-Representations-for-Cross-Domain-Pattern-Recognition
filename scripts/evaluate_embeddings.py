from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.datasets import MultiDomainDataset, resolve_kaggle_domain_roots
from src.data.transforms import build_transforms
from src.models.backbones import build_encoder
from src.utils.config import ensure_dir, load_yaml


def extract_features(encoder, loader, device):
    encoder.eval()
    feats, domains = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Extract embeddings", leave=False):
            x = batch["image"].to(device, non_blocking=True)
            features = encoder(x).cpu().numpy()
            feats.append(features)
            domains.extend(batch["domain_idx"].numpy().tolist())
    return np.concatenate(feats, axis=0), np.array(domains)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate embedding universality and domain invariance")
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

    embeddings, domain_labels = extract_features(encoder, loader, device)

    split = int(0.8 * len(embeddings))
    x_train, x_test = embeddings[:split], embeddings[split:]
    y_train, y_test = domain_labels[:split], domain_labels[split:]

    domain_probe = LogisticRegression(max_iter=2000)
    domain_probe.fit(x_train, y_train)
    preds = domain_probe.predict(x_test)
    domain_acc = accuracy_score(y_test, preds)
    print(f"Domain probe accuracy (lower is better for invariance): {domain_acc:.4f}")

    umap_module = importlib.util.find_spec("umap")
    if umap_module is not None:
        reducer = importlib.import_module("umap").UMAP(n_components=2, random_state=42)
        points = reducer.fit_transform(embeddings)
        plot_title = "UMAP of learned embeddings (colored by domain)"
    else:
        reducer = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto")
        points = reducer.fit_transform(embeddings)
        plot_title = "t-SNE of learned embeddings (colored by domain)"

    out_dir = ensure_dir(Path(cfg["paths"]["artifacts_dir"]) / "embeddings")
    np.save(out_dir / "embeddings.npy", embeddings)
    np.save(out_dir / "domain_labels.npy", domain_labels)

    plt.figure(figsize=(8, 6))
    # Explicit domain color mapping for readability in reports.
    cmap = ListedColormap(["#440154", "#31688e", "#35b779", "#fde725"])
    plt.scatter(points[:, 0], points[:, 1], c=domain_labels, s=5, alpha=0.7, cmap=cmap)
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap(i), markersize=6)
        for i in range(len(dataset.domains))
    ]
    plt.legend(handles, dataset.domains, title="Domains", loc="best", fontsize=8)
    plt.title(plot_title)
    plt.tight_layout()
    fig_path = out_dir / "umap_domain.png"
    plt.savefig(fig_path, dpi=180)
    print(f"Saved UMAP: {fig_path}")


if __name__ == "__main__":
    main()
