from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.datasets import MultiDomainDataset, resolve_kaggle_domain_roots
from src.data.transforms import build_transforms
from src.models.backbones import build_encoder
from src.utils.config import load_yaml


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 2: Linear probe on domain IDs")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--checkpoint", type=str, default="artifacts/checkpoints/week2_simclr_encoder.pt")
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

    split = int(0.8 * len(features))
    x_train, x_test = features[:split], features[split:]
    y_train, y_test = domain_labels[:split], domain_labels[split:]

    clf = LogisticRegression(max_iter=2000)
    clf.fit(x_train, y_train)
    preds = clf.predict(x_test)
    acc = accuracy_score(y_test, preds)

    print(f"Domain linear probe accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
