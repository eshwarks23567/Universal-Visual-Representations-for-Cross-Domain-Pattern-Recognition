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
from src.ssl.dino import DINOWrapper, dino_loss
from src.utils.config import ensure_dir, load_yaml


def train_one_epoch(model, loader, optimizer, device, temp_student: float, temp_teacher: float, teacher_momentum: float):
    model.train()
    running_loss = 0.0
    for batch in tqdm(loader, desc="Week3 DINO train", leave=False):
        crops = batch["image"]
        global_1 = crops[0].to(device, non_blocking=True)
        global_2 = crops[1].to(device, non_blocking=True)

        student_out_1 = model.forward_student(global_1)
        student_out_2 = model.forward_student(global_2)

        with torch.no_grad():
            teacher_out_1 = model.forward_teacher(global_1)
            teacher_out_2 = model.forward_teacher(global_2)

        loss = 0.5 * (
            dino_loss(student_out_1, teacher_out_2, temp_student=temp_student, temp_teacher=temp_teacher)
            + dino_loss(student_out_2, teacher_out_1, temp_student=temp_student, temp_teacher=temp_teacher)
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        model.update_teacher(momentum=teacher_momentum)

        running_loss += loss.item()
    return running_loss / max(1, len(loader))


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 3: DINO pretraining")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transforms = build_transforms(cfg["data"]["image_size"])
    domain_roots = resolve_kaggle_domain_roots(cfg["data"]["domains"])
    dataset = MultiDomainDataset(
        domain_roots=domain_roots,
        transform=transforms["dino"],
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
    model = DINOWrapper(encoder, out_dim=cfg["ssl"]["dino"]["out_dim"]).to(device)
    optimizer = AdamW(
        model.student_encoder.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )

    for epoch in range(cfg["train"]["epochs_week3"]):
        loss = train_one_epoch(
            model,
            loader,
            optimizer,
            device,
            temp_student=cfg["ssl"]["dino"]["temp_student"],
            temp_teacher=cfg["ssl"]["dino"]["temp_teacher"],
            teacher_momentum=cfg["ssl"]["dino"]["teacher_momentum"],
        )
        print(f"Epoch {epoch + 1}/{cfg['train']['epochs_week3']} - loss: {loss:.4f}")

    ckpt_dir = ensure_dir(Path(cfg["paths"]["artifacts_dir"]) / "checkpoints")
    ckpt_path = ckpt_dir / "week3_dino_student_encoder.pt"
    torch.save({"encoder": model.student_encoder.state_dict(), "config": cfg}, ckpt_path)
    print(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
