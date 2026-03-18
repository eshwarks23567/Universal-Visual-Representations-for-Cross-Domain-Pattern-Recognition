from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import ensure_dir, load_yaml


def load_json_if_exists(path: Path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 6: Generate portfolio/research report")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])

    week1 = load_json_if_exists(artifacts_dir / "week1_dataset_summary.json")
    week4_transfer = load_json_if_exists(artifacts_dir / "week4" / "cross_domain_transfer.json")
    week4_invariance = load_json_if_exists(artifacts_dir / "week4" / "invariance_diagnostics.json")
    week5_ablation = load_json_if_exists(artifacts_dir / "week5" / "ablation_plan_results.json")
    week5_geometry = load_json_if_exists(artifacts_dir / "week5" / "embedding_geometry.json")

    report_lines = [
        "# Universal Visual Representations - Week 6 Report",
        "",
        "## Project Summary",
        "Self-supervised multi-domain representation learning across STL10, EuroSAT, NIH Chest X-ray, and MVTec AD.",
        "",
        "## Week 1 - Dataset Audit",
        json.dumps(week1, indent=2) if week1 is not None else "Not generated yet.",
        "",
        "## Week 4 - Cross-Domain Transfer",
        json.dumps(week4_transfer, indent=2) if week4_transfer is not None else "Not generated yet.",
        "",
        "## Week 4 - Invariance Diagnostics",
        json.dumps(week4_invariance, indent=2) if week4_invariance is not None else "Not generated yet.",
        "",
        "## Week 5 - Ablations",
        json.dumps(week5_ablation, indent=2) if week5_ablation is not None else "Not generated yet.",
        "",
        "## Week 5 - Embedding Geometry",
        json.dumps(week5_geometry, indent=2) if week5_geometry is not None else "Not generated yet.",
        "",
        "## Resume-Ready Highlights",
        "- Built a unified SSL pipeline on four heterogeneous visual domains.",
        "- Evaluated transfer using cross-domain probe matrix and invariance diagnostics.",
        "- Analyzed embedding geometry via eigenspectrum and intrinsic dimension proxies.",
        "",
        "## Next Research Steps",
        "- Add class-level transfer probes per domain.",
        "- Compare ViT-S/16 and ResNet50 under equal compute budget.",
        "- Extend to MAE/BYOL and report statistical significance across seeds.",
    ]

    report = "\n".join(report_lines)
    report_path = Path("PROJECT_REPORT.md")
    report_path.write_text(report, encoding="utf-8")

    out_dir = ensure_dir(artifacts_dir / "week6")
    (out_dir / "report_status.json").write_text(
        json.dumps(
            {
                "report_generated": True,
                "report_path": str(report_path),
                "has_week1": week1 is not None,
                "has_week4_transfer": week4_transfer is not None,
                "has_week4_invariance": week4_invariance is not None,
                "has_week5_ablation": week5_ablation is not None,
                "has_week5_geometry": week5_geometry is not None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Generated report at: {report_path}")


if __name__ == "__main__":
    main()
