"""
Abstract base class for all ML pipelines.

A pipeline encapsulates a full ML workflow (e.g. SimCLR training,
cross-domain evaluation) that can be triggered via the API or the CLI.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional


@dataclass
class PipelineResult:
    """Structured output returned by every pipeline run."""
    success: bool
    metrics: Dict[str, Any] = field(default_factory=dict)
    artifacts: Dict[str, str] = field(default_factory=dict)  # name → abs path
    error: Optional[str] = None


class BasePipeline(abc.ABC):
    """
    Contract every concrete pipeline must satisfy.

    Subclasses override :meth:`run` and optionally :meth:`validate_config`.
    They should call :meth:`_report_progress` periodically so callers can
    track long-running jobs.
    """

    name: str = "base"

    def __init__(
        self,
        config: Dict[str, Any],
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> None:
        self.config = config
        self._progress_cb = progress_callback

    @abc.abstractmethod
    def run(self) -> PipelineResult:
        """Execute the pipeline and return a structured result."""

    def validate_config(self) -> None:
        """Optionally raise ValueError for bad config before running."""

    def _report_progress(self, fraction: float, message: str = "") -> None:
        """0.0 → 1.0 progress update forwarded to the callback if set."""
        if self._progress_cb:
            self._progress_cb(min(max(fraction, 0.0), 1.0), message)
