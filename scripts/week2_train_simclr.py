from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.datasets import MultiDomainDataset, resolve_kaggle_domain_roots
from src.data.transforms import build_transforms
from src.models.backbones import build_encoder
from src.ssl.simclr import SimCLR, nt_xent_loss
from src.utils.config import ensure_dir, load_yaml


def train_one_epoch(model, loader, optimizer, device, temperature: float):
    model.train()
    running_loss = 0.0
    for batch in tqdm(loader, desc="Week2 SimCLR train", leave=False):
        views = batch["image"]
        x1 = views[0].to(device, non_blocking=True)
        x2 = views[1].to(device, non_blocking=True)

        z1 = model(x1)
        z2 = model(x2)
        loss = nt_xent_loss(z1, z2, temperature=temperature)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
    return running_loss / max(1, len(loader))


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 2: SimCLR pretraining")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transforms = build_transforms(cfg["data"]["image_size"])
    domain_roots = resolve_kaggle_domain_roots(cfg["data"]["domains"])
    dataset = MultiDomainDataset(
        domain_roots=domain_roots,
        transform=transforms["simclr"],
        sample_limit_per_domain=cfg["data"].get("sample_limit_per_domain"),
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=True,
        drop_last=True,
    )

    encoder = build_encoder(cfg["model"]["encoder"], pretrained=False)
    model = SimCLR(encoder, projection_dim=cfg["ssl"]["simclr"]["projection_dim"]).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )

    for epoch in range(cfg["train"]["epochs_week2"]):
        loss = train_one_epoch(model, loader, optimizer, device, cfg["ssl"]["simclr"]["temperature"])
        print(f"Epoch {epoch + 1}/{cfg['train']['epochs_week2']} - loss: {loss:.4f}")

    ckpt_dir = ensure_dir(Path(cfg["paths"]["artifacts_dir"]) / "checkpoints")
    ckpt_path = ckpt_dir / "week2_simclr_encoder.pt"
    torch.save({"encoder": model.encoder.state_dict(), "config": cfg}, ckpt_path)
    print(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
