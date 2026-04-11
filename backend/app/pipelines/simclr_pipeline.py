"""
SimCLR Training Pipeline
========================
Wraps the logic from scripts/week2_train_simclr.py into a reusable
BasePipeline subclass.  The original script is left untouched; this
module imports from src/ directly and applies the same training loop.

Config keys (all optional — defaults fall back to Settings):
    epochs       : int
    batch_size   : int
    lr           : float
    weight_decay : float
    encoder      : str   (encoder backbone name)
    checkpoint_out: str  (output path, relative to artifacts_dir)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from backend.app.core.config import get_settings
from backend.app.core.logging import get_logger
from backend.app.pipelines.base import BasePipeline, PipelineResult

# Ensure project root is on the path so src/ imports work
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.datasets import MultiDomainDataset  # noqa: E402
from src.data.transforms import simclr_base_transform, TwoCropTransform  # noqa: E402
from src.data.sampler import DomainBalancedBatchSampler, build_domain_index_map  # noqa: E402
from src.models.backbones import build_encoder  # noqa: E402
from src.ssl.simclr import SimCLR, nt_xent_loss  # noqa: E402

log = get_logger(__name__)


class SimCLRPipeline(BasePipeline):
    """Train a SimCLR encoder on the multi-domain dataset."""

    name = "simclr"

    def run(self) -> PipelineResult:
        settings = get_settings()
        cfg = self.config

        # -- Hyperparameters ------------------------------------------------
        epochs = int(cfg.get("epochs", settings.train.epochs_week2))
        batch_size = int(cfg.get("batch_size", settings.train.batch_size))
        lr = float(cfg.get("lr", settings.train.lr))
        wd = float(cfg.get("weight_decay", settings.train.weight_decay))
        enc_name = cfg.get("encoder", settings.default_encoder)
        proj_dim = int(cfg.get("projection_dim", settings.ssl.simclr.projection_dim))
        temperature = float(cfg.get("temperature", settings.ssl.simclr.temperature))
        ckpt_rel = cfg.get("checkpoint_out", "checkpoints/week2_simclr_encoder.pt")
        ckpt_path = settings.artifacts_dir / ckpt_rel
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log.info("[SimCLR] Starting — encoder=%s epochs=%d bs=%d device=%s",
                 enc_name, epochs, batch_size, device)

        # -- Dataset --------------------------------------------------------
        self._report_progress(0.02, "Building dataset")
        domain_paths = {
            name: str(_PROJECT_ROOT / rel)
            for name, rel in settings.data.domains.items()
        }
        transform = TwoCropTransform(simclr_base_transform(settings.data.image_size))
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
        log.info("[SimCLR] Dataset: %d images across %d domains",
                 len(dataset), len(domain_paths))

        # -- Model ----------------------------------------------------------
        self._report_progress(0.05, "Building model")
        encoder = build_encoder(enc_name, pretrained=False)
        model = SimCLR(
            encoder=encoder,
            projection_dim=proj_dim,
            hidden_dim=encoder.feature_dim,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

        # -- Training loop --------------------------------------------------
        metrics: Dict[str, Any] = {"losses": []}
        t0 = time.time()

        for epoch in range(1, epochs + 1):
            model.train()
            epoch_loss = 0.0
            n_batches = 0

            for batch in loader:
                images, meta = batch
                # TwoCropTransform returns a list of 2 tensors
                if isinstance(images, (list, tuple)) and len(images) == 2:
                    x1, x2 = images[0].to(device), images[1].to(device)
                else:
                    # Fallback: split batch in half
                    x1 = images[:batch_size // 2].to(device)
                    x2 = images[batch_size // 2:].to(device)

                z1 = model(x1)
                z2 = model(x2)
                loss = nt_xent_loss(z1, z2, temperature=temperature)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            metrics["losses"].append(round(avg_loss, 6))
            progress = 0.05 + 0.90 * (epoch / epochs)
            self._report_progress(progress, f"Epoch {epoch}/{epochs} loss={avg_loss:.4f}")
            log.info("[SimCLR] Epoch %d/%d  loss=%.4f", epoch, epochs, avg_loss)

        # -- Save -----------------------------------------------------------
        self._report_progress(0.97, "Saving checkpoint")
        torch.save(
            {
                "encoder": model.encoder.state_dict(),
                "projector": model.projector.state_dict(),
                "config": {
                    "encoder": enc_name,
                    "proj_dim": proj_dim,
                    "temperature": temperature,
                    "epochs": epochs,
                },
                "metrics": metrics,
            },
            ckpt_path,
        )
        elapsed = time.time() - t0
        metrics["elapsed_seconds"] = round(elapsed, 1)
        metrics["final_loss"] = metrics["losses"][-1] if metrics["losses"] else None

        log.info("[SimCLR] Done. Checkpoint → %s  (%.1fs)", ckpt_path, elapsed)
        self._report_progress(1.0, "Completed")

        return PipelineResult(
            success=True,
            metrics=metrics,
            artifacts={"checkpoint": str(ckpt_path)},
        )
