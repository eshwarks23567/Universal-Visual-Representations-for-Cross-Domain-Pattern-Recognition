from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import ensure_dir, load_yaml


def run_command(command: list[str]) -> int:
    print(" ".join(command))
    process = subprocess.run(command, check=False)
    return process.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 5: Ablation runner")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--execute", action="store_true", help="Actually execute experiment commands")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    ablations = cfg.get("ablation", {})

    settings = [
        {
            "name": "simclr_default",
            "command": ["python", "scripts/week2_train_simclr.py", "--config", args.config],
            "notes": "Baseline SimCLR pretraining",
        },
        {
            "name": "dino_default",
            "command": ["python", "scripts/week3_train_dino.py", "--config", args.config],
            "notes": "Main DINO pretraining",
        },
        {
            "name": "probe_simclr",
            "command": [
                "python",
                "scripts/week2_linear_probe.py",
                "--config",
                args.config,
                "--checkpoint",
                "artifacts/checkpoints/week2_simclr_encoder.pt",
            ],
            "notes": "Domain probe after SimCLR",
        },
        {
            "name": "week4_transfer_dino",
            "command": [
                "python",
                "scripts/week4_cross_domain_transfer.py",
                "--config",
                args.config,
                "--checkpoint",
                "artifacts/checkpoints/week3_dino_student_encoder.pt",
            ],
            "notes": "Transfer matrix using DINO checkpoint",
        },
    ]

    if ablations.get("include_resnet"):
        settings.append(
            {
                "name": "resnet_simclr_variant",
                "command": ["python", "scripts/week2_train_simclr.py", "--config", args.config],
                "notes": "Set model.encoder=resnet50 in config before running",
            }
        )

    results = []
    for setting in settings:
        status = "planned"
        return_code = None
        if args.execute:
            return_code = run_command(setting["command"])
            status = "success" if return_code == 0 else "failed"
        results.append(
            {
                "name": setting["name"],
                "status": status,
                "return_code": return_code,
                "command": setting["command"],
                "notes": setting["notes"],
            }
        )

    out_dir = ensure_dir(Path(cfg["paths"]["artifacts_dir"]) / "week5")
    (out_dir / "ablation_plan_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved ablation plan/results to: {out_dir / 'ablation_plan_results.json'}")


if __name__ == "__main__":
    main()
