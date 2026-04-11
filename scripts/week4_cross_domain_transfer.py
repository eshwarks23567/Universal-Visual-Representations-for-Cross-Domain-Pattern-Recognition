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
    feats, domains = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Extract features", leave=False):
            x = batch["image"].to(device, non_blocking=True)
            features = encoder(x).cpu().numpy()
            feats.append(features)
            domains.extend(batch["domain_idx"].numpy().tolist())
    return np.concatenate(feats, axis=0), np.array(domains)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / norms


def cosine_knn_affinity(
    source_features: np.ndarray,
    target_features: np.ndarray,
    k: int = 25,
) -> float:
    """Compute transfer affinity using top-k cosine similarity from source to target."""
    if source_features.shape[0] == 0 or target_features.shape[0] == 0:
        return float("nan")

    source = l2_normalize(source_features.astype(np.float32))
    target = l2_normalize(target_features.astype(np.float32))

    sims = target @ source.T  # [n_target, n_source], cosine in [-1, 1]
    k_eff = max(1, min(k, sims.shape[1]))

    topk_idx = np.argpartition(sims, -k_eff, axis=1)[:, -k_eff:]
    topk_vals = np.take_along_axis(sims, topk_idx, axis=1)
    sample_scores = topk_vals.mean(axis=1)

    # Map cosine [-1,1] to [0,1] transfer score for dashboard readability.
    mapped = (sample_scores + 1.0) * 0.5
    return float(np.clip(mapped.mean(), 0.0, 1.0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 4: Cross-domain transfer evaluation")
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

    features, domain_labels = extract_features(encoder, loader, device)
    domain_names = dataset.domains
    n_domains = len(domain_names)

    transfer_matrix = np.full((n_domains, n_domains), np.nan, dtype=np.float32)
    affinity_k = int(cfg.get("week4", {}).get("transfer_affinity_k", 25))
    source_max = int(cfg.get("week4", {}).get("transfer_source_max_per_domain", 1200))

    for source_domain in range(n_domains):
        source_mask = domain_labels == source_domain
        source_features = features[source_mask]
        if source_features.shape[0] < 10:
            continue

        if source_features.shape[0] > source_max:
            idx = np.random.choice(source_features.shape[0], source_max, replace=False)
            source_features = source_features[idx]

        for target_domain in range(n_domains):
            target_mask = domain_labels == target_domain
            target_features = features[target_mask]
            if target_features.shape[0] < 10:
                continue
            transfer_matrix[source_domain, target_domain] = cosine_knn_affinity(
                source_features,
                target_features,
                k=affinity_k,
            )

    out_dir = ensure_dir(Path(cfg["paths"]["artifacts_dir"]) / "week4")
    results = {
        "domains": domain_names,
        "transfer_matrix": transfer_matrix.tolist(),
        "metric": "cosine_knn_affinity",
        "metric_description": "Mean top-k cosine affinity from target samples to source-domain feature bank, scaled to [0,1].",
        "k": affinity_k,
    }
    (out_dir / "cross_domain_transfer.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    plt.figure(figsize=(7, 6))
    plt.imshow(np.nan_to_num(transfer_matrix, nan=0.0), cmap="viridis", vmin=0.0, vmax=1.0)
    plt.colorbar(label="Affinity Score")
    plt.xticks(range(n_domains), domain_names, rotation=30, ha="right")
    plt.yticks(range(n_domains), domain_names)
    plt.xlabel("Test Domain")
    plt.ylabel("Train Domain")
    plt.title("Week 4 Cross-Domain Transfer Affinity")
    plt.tight_layout()
    plt.savefig(out_dir / "cross_domain_transfer.png", dpi=180)

    print(f"Saved Week 4 transfer outputs to: {out_dir}")


if __name__ == "__main__":
    main()
