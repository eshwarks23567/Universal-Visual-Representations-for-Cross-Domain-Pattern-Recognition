from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, silhouette_score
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
        for batch in tqdm(loader, desc="Extract features", leave=False):
            x = batch["image"].to(device, non_blocking=True)
            features = encoder(x).cpu().numpy()
            feats.append(features)
            domains.extend(batch["domain_idx"].numpy().tolist())
    return np.concatenate(feats, axis=0), np.array(domains)


def centroid_distance_matrix(embeddings: np.ndarray, labels: np.ndarray, n_domains: int) -> np.ndarray:
    centroids = []
    for idx in range(n_domains):
        mask = labels == idx
        centroid = embeddings[mask].mean(axis=0)
        centroids.append(centroid)
    centroids = np.stack(centroids)
    dist = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=-1)
    return dist


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 4: Domain invariance diagnostics")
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

    clf = LogisticRegression(max_iter=2000)
    clf.fit(x_train, y_train)
    pred = clf.predict(x_test)
    domain_probe_acc = accuracy_score(y_test, pred)

    silhouette_domain = silhouette_score(embeddings, domain_labels)
    centroid_dist = centroid_distance_matrix(embeddings, domain_labels, len(dataset.domains))

    diag = {
        "domains": dataset.domains,
        "domain_probe_accuracy": float(domain_probe_acc),
        "silhouette_by_domain": float(silhouette_domain),
        "centroid_distance_matrix": centroid_dist.tolist(),
    }

    out_dir = ensure_dir(Path(cfg["paths"]["artifacts_dir"]) / "week4")
    (out_dir / "invariance_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")

    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
