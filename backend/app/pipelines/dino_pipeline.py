"""
DINO Training Pipeline
======================
Wraps scripts/week3_train_dino.py into a reusable BasePipeline.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader

from backend.app.core.config import get_settings
from backend.app.core.logging import get_logger
from backend.app.pipelines.base import BasePipeline, PipelineResult

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.datasets import MultiDomainDataset  # noqa: E402
from src.data.transforms import dino_transforms, MultiCropTransform  # noqa: E402
from src.data.sampler import DomainBalancedBatchSampler, build_domain_index_map  # noqa: E402
from src.models.backbones import build_encoder  # noqa: E402
from src.ssl.dino import DINOWrapper, dino_loss  # noqa: E402

log = get_logger(__name__)


class DINOPipeline(BasePipeline):
    """Train a DINO student-teacher encoder on the multi-domain dataset."""

    name = "dino"

    def run(self) -> PipelineResult:
        settings = get_settings()
        cfg = self.config

        # -- Hyperparameters ------------------------------------------------
        epochs = int(cfg.get("epochs", settings.train.epochs_week3))
        batch_size = int(cfg.get("batch_size", settings.train.batch_size))
        lr = float(cfg.get("lr", settings.train.lr))
        wd = float(cfg.get("weight_decay", settings.train.weight_decay))
        enc_name = cfg.get("encoder", settings.default_encoder)
        out_dim = int(cfg.get("out_dim", settings.ssl.dino.out_dim))
        temp_s = float(cfg.get("temp_student", settings.ssl.dino.temp_student))
        temp_t = float(cfg.get("temp_teacher", settings.ssl.dino.temp_teacher))
        momentum = float(cfg.get("teacher_momentum", settings.ssl.dino.teacher_momentum))
        ckpt_rel = cfg.get("checkpoint_out", "checkpoints/week3_dino_student_encoder.pt")
        ckpt_path = settings.artifacts_dir / ckpt_rel
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log.info("[DINO] Starting — encoder=%s epochs=%d bs=%d device=%s",
                 enc_name, epochs, batch_size, device)

        # -- Dataset --------------------------------------------------------
        self._report_progress(0.02, "Building dataset")
        domain_paths = {
            name: str(_PROJECT_ROOT / rel)
            for name, rel in settings.data.domains.items()
        }
        global_size = settings.data.image_size
        crop_tfm = dino_transforms(global_size=global_size, local_size=96, local_crops=6)
        transform = MultiCropTransform(crop_tfm["global"], crop_tfm["local"])

        try:
            dataset = MultiDomainDataset(
                domain_paths=domain_paths,
                transform=transform,
                sample_limit=settings.data.sample_limit_per_domain,
            )
        except Exception as exc:
            return PipelineResult(success=False, error=f"Dataset init failed: {exc}")

        domain_index_map = build_domain_index_map(dataset)
        sampler = DomainBalancedBatchSampler(
            domain_index_map=domain_index_map,
            batch_size=batch_size,
            drop_last=True,
        )
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=min(settings.train.num_workers, 4),
            pin_memory=device.type == "cuda",
        )
        log.info("[DINO] Dataset: %d images", len(dataset))

        # -- Model ----------------------------------------------------------
        self._report_progress(0.05, "Building model")
        encoder = build_encoder(enc_name, pretrained=False)
        model = DINOWrapper(
            encoder=encoder,
            out_dim=out_dim,
            teacher_momentum=momentum,
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.student.parameters(), lr=lr, weight_decay=wd
        )

        # -- Training loop --------------------------------------------------
        metrics: Dict[str, Any] = {"losses": []}
        t0 = time.time()

        for epoch in range(1, epochs + 1):
            model.train()
            epoch_loss = 0.0
            n_batches = 0

            for batch in loader:
                images, meta = batch
                # MultiCropTransform returns list: [global1, global2, local1, …]
                if isinstance(images, (list, tuple)):
                    views = [v.to(device) for v in images]
                else:
                    views = [images.to(device)]

                student_out, teacher_out = model(views)
                loss = dino_loss(student_out, teacher_out, temp_s, temp_t)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                model.update_teacher()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            metrics["losses"].append(round(avg_loss, 6))
            progress = 0.05 + 0.90 * (epoch / epochs)
            self._report_progress(progress, f"Epoch {epoch}/{epochs} loss={avg_loss:.4f}")
            log.info("[DINO] Epoch %d/%d  loss=%.4f", epoch, epochs, avg_loss)

        # -- Save -----------------------------------------------------------
        self._report_progress(0.97, "Saving checkpoint")
        torch.save(
            {
                "encoder": model.student.encoder.state_dict(),
                "config": {
                    "encoder": enc_name,
                    "out_dim": out_dim,
                    "epochs": epochs,
                },
                "metrics": metrics,
            },
            ckpt_path,
        )
        elapsed = time.time() - t0
        metrics["elapsed_seconds"] = round(elapsed, 1)
        metrics["final_loss"] = metrics["losses"][-1] if metrics["losses"] else None

        log.info("[DINO] Done. Checkpoint → %s  (%.1fs)", ckpt_path, elapsed)
        self._report_progress(1.0, "Completed")

        return PipelineResult(
            success=True,
            metrics=metrics,
            artifacts={"checkpoint": str(ckpt_path)},
        )
