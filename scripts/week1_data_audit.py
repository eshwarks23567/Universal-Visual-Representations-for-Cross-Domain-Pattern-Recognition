from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.datasets import MultiDomainDataset, resolve_kaggle_domain_roots
from src.data.transforms import build_transforms
from src.utils.config import ensure_dir, load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 1: Multi-domain dataset audit")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    transforms = build_transforms(cfg["data"]["image_size"])
    domain_roots = resolve_kaggle_domain_roots(cfg["data"]["domains"])
    dataset = MultiDomainDataset(
        domain_roots=domain_roots,
        transform=transforms["eval"],
        sample_limit_per_domain=cfg["data"].get("sample_limit_per_domain"),
    )

    counts = dataset.domain_counts()
    out_dir = ensure_dir(cfg["paths"]["artifacts_dir"])
    output_path = Path(out_dir) / "week1_dataset_summary.json"
    output_path.write_text(json.dumps(counts, indent=2), encoding="utf-8")

    print("Domain image counts:")
    for domain, count in counts.items():
        print(f"- {domain}: {count}")
    print(f"Saved summary to: {output_path}")


if __name__ == "__main__":
    main()
