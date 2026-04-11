"""
Artifact Store
==============
Typed helpers for reading/writing the artifacts/ directory produced
by the weekly scripts.  All file I/O for the API layer goes through here.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from backend.app.core.config import get_settings
from backend.app.core.logging import get_logger

log = get_logger(__name__)


class ArtifactStore:
    """Read and write artifacts with path resolution relative to artifacts_dir."""

    def __init__(self, artifacts_dir: Optional[Path] = None) -> None:
        self._root = artifacts_dir or get_settings().artifacts_dir
        self._root.mkdir(parents=True, exist_ok=True)

    # -- JSON ----------------------------------------------------------------

    def read_json(self, rel_path: str) -> Dict[str, Any]:
        path = self._root / rel_path
        if not path.exists():
            raise FileNotFoundError(f"Artifact not found: {path}")
        with open(path) as f:
            return json.load(f)

    def write_json(self, rel_path: str, data: Dict[str, Any]) -> Path:
        path = self._root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        log.debug("Wrote JSON artifact: %s", path)
        return path

    # -- NumPy ---------------------------------------------------------------

    def read_npy(self, rel_path: str) -> np.ndarray:
        path = self._root / rel_path
        if not path.exists():
            raise FileNotFoundError(f"NumPy artifact not found: {path}")
        return np.load(path)

    def write_npy(self, rel_path: str, arr: np.ndarray) -> Path:
        path = self._root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, arr)
        log.debug("Wrote npy artifact: %s", path)
        return path

    # -- Checkpoints ---------------------------------------------------------

    def checkpoint_path(self, rel_path: str) -> Path:
        return self._root / rel_path

    def list_checkpoints(self) -> list[Path]:
        ckpt_dir = self._root / "checkpoints"
        if not ckpt_dir.exists():
            return []
        return sorted(ckpt_dir.glob("*.pt"))

    # -- Metadata helpers ----------------------------------------------------

    def record_job_start(self, job_id: str, pipeline: str) -> None:
        meta = {
            "job_id": job_id,
            "pipeline": pipeline,
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "metrics": {},
            "artifacts": {},
            "error": None,
            "progress": 0.0,
        }
        self.write_json(f"jobs/{job_id}.json", meta)

    def update_job(self, job_id: str, **kwargs: Any) -> None:
        try:
            meta = self.read_json(f"jobs/{job_id}.json")
        except FileNotFoundError:
            meta = {"job_id": job_id}
        meta.update(kwargs)
        self.write_json(f"jobs/{job_id}.json", meta)

    def finish_job(
        self,
        job_id: str,
        metrics: Dict[str, Any],
        artifacts: Dict[str, str],
        error: Optional[str] = None,
    ) -> None:
        self.update_job(
            job_id,
            status="failed" if error else "completed",
            finished_at=datetime.now(timezone.utc).isoformat(),
            metrics=metrics,
            artifacts=artifacts,
            error=error,
            progress=1.0 if not error else None,
        )

    def read_job(self, job_id: str) -> Dict[str, Any]:
        return self.read_json(f"jobs/{job_id}.json")
