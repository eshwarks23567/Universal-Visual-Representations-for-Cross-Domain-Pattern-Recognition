from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Tuple

from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SUPPORTED_DOMAINS = ("stl10", "eurosat", "nih_chest_xray", "mvtec_ad")


@dataclass(frozen=True)
class DomainConfig:
    name: str
    root: str


@dataclass(frozen=True)
class DatasetSearchRule:
    domain: str
    candidate_subdirs: Tuple[str, ...]


SEARCH_RULES = (
    DatasetSearchRule("stl10", ("stl10_binary", "stl10", "STL10", "stl-10")),
    DatasetSearchRule("eurosat", ("EuroSAT", "eurosat", "2750", "eurosat-dataset")),
    DatasetSearchRule(
        "nih_chest_xray",
        (
            "images",
            "chest_xray",
            "NIH_Chest_X-rays",
            "nih-chest-xrays",
        ),
    ),
    DatasetSearchRule("mvtec_ad", ("mvtec_anomaly_detection", "mvtec_ad", "MVTec_AD", "mvtec-ad")),
)


def _list_image_files(root: Path) -> List[Path]:
    return [p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]


def _resolve_with_candidates(base_path: Path, candidates: Iterable[str]) -> Path:
    if base_path.exists() and len(_list_image_files(base_path)) > 0:
        return base_path

    for candidate in candidates:
        path = base_path / candidate
        if path.exists() and len(_list_image_files(path)) > 0:
            return path

    if base_path.exists():
        discovered = [p for p in base_path.rglob("*") if p.is_dir()]
        for path in discovered:
            if len(_list_image_files(path)) > 0:
                return path
    raise RuntimeError(f"Could not locate image files under: {base_path}")


def resolve_kaggle_domain_roots(raw_roots: Dict[str, str]) -> Dict[str, str]:
    missing = [domain for domain in SUPPORTED_DOMAINS if domain not in raw_roots]
    if missing:
        raise ValueError(
            "Config must provide all required domains: "
            + ", ".join(SUPPORTED_DOMAINS)
            + f". Missing: {', '.join(missing)}"
        )

    unsupported = [domain for domain in raw_roots.keys() if domain not in SUPPORTED_DOMAINS]
    if unsupported:
        raise ValueError(f"Unsupported domains found in config: {unsupported}")

    resolved: Dict[str, str] = {}
    for rule in SEARCH_RULES:
        base = Path(raw_roots[rule.domain])
        if not base.exists():
            raise FileNotFoundError(f"Configured path for {rule.domain} does not exist: {base}")
        resolved_path = _resolve_with_candidates(base, rule.candidate_subdirs)
        resolved[rule.domain] = str(resolved_path)
    return resolved


class ImageFolderDomainDataset(Dataset):
    def __init__(self, root: str, transform: Callable | None = None, force_rgb: bool = True):
        self.root = Path(root)
        self.transform = transform
        self.force_rgb = force_rgb
        if not self.root.exists():
            raise FileNotFoundError(f"Domain path does not exist: {self.root}")

        self.samples = _list_image_files(self.root)
        if len(self.samples) == 0:
            raise RuntimeError(f"No images found under {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path = self.samples[index]
        with Image.open(path) as image:
            if self.force_rgb:
                image = image.convert("RGB")
            transformed = self.transform(image) if self.transform else image
        return transformed, str(path)


class MultiDomainDataset(Dataset):
    def __init__(
        self,
        domain_roots: Dict[str, str],
        transform: Callable | None = None,
        sample_limit_per_domain: int | None = None,
    ):
        self.domains: List[str] = [domain for domain in SUPPORTED_DOMAINS if domain in domain_roots]
        self.datasets: List[ImageFolderDomainDataset] = []
        self.index_map: List[Tuple[int, int]] = []

        for domain_idx, domain_name in enumerate(self.domains):
            dataset = ImageFolderDomainDataset(domain_roots[domain_name], transform=transform)
            if sample_limit_per_domain is not None and len(dataset.samples) > sample_limit_per_domain:
                dataset.samples = random.sample(dataset.samples, sample_limit_per_domain)
            self.datasets.append(dataset)
            for sample_idx in range(len(dataset)):
                self.index_map.append((domain_idx, sample_idx))

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, index: int):
        domain_idx, sample_idx = self.index_map[index]
        image, path = self.datasets[domain_idx][sample_idx]
        return {
            "image": image,
            "domain_idx": domain_idx,
            "domain_name": self.domains[domain_idx],
            "path": path,
        }

    def domain_counts(self) -> Dict[str, int]:
        return {name: len(dataset) for name, dataset in zip(self.domains, self.datasets)}
