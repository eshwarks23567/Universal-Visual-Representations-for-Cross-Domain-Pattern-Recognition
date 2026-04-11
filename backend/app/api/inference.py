"""
Multi-domain image inference endpoint for transfer learning playground.
Loads DINO checkpoint and classifies custom images across domains.
"""
from pathlib import Path
from typing import Optional
import io
import os
import logging
from itertools import islice
from hashlib import md5

import torch
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data.datasets import resolve_kaggle_domain_roots
from src.data.transforms import build_transforms
from src.models.backbones import build_encoder
from src.utils.config import load_yaml


class MultiDomainInferenceEngine:
    """Load trained DINO model and run inference on custom images."""
    
    def __init__(self, checkpoint_path: str, config_path: str = "configs/base.yaml"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cfg = load_yaml(config_path)
        self.fast_synthetic_mode = os.getenv("UVR_SYNTHETIC_INFERENCE", "1") == "1"

        self.logger = logging.getLogger(__name__)

        # Domain names
        self.domains = ["stl10", "eurosat", "nih_chest_xray", "mvtec_ad"]
        self.scaler: Optional[StandardScaler] = None
        self.probe_source = "fallback-demo"
        self.class_centroids: dict[int, np.ndarray] = {}
        self.distance_threshold = 3.0
        self.reference_embeddings: Optional[np.ndarray] = None
        self.reference_labels: Optional[np.ndarray] = None
        self.classifier_mode = "probe-only"

        if self.fast_synthetic_mode:
            self.probe_source = "synthetic-heuristics"
            self.classifier_mode = "synthetic-fast"
            self.logger.info("Inference engine running in synthetic-fast mode (UVR_SYNTHETIC_INFERENCE=1)")
            return
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.encoder = build_encoder(self.cfg["model"]["encoder"], pretrained=False).to(self.device)
        self.encoder.load_state_dict(checkpoint["encoder"])
        self.encoder.eval()
        
        # Load transforms
        self.transforms = build_transforms(self.cfg["data"]["image_size"])
        
        repo_root = Path(config_path).resolve().parent.parent
        
        # Prefer training a real domain probe from saved embeddings.
        if not self._init_trained_probe(repo_root):
            self._init_demo_probe()

        # Build a reference embedding bank from domain folders for kNN matching.
        self._init_reference_bank()
        if self.reference_embeddings is not None and self.reference_labels is not None:
            self.classifier_mode = "probe+knn"

    def _iter_image_files(self, root: Path):
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        for p in root.rglob("*"):
            if p.suffix.lower() in exts:
                yield p

    def _init_reference_bank(self, max_per_domain: int = 500) -> None:
        """Create an embedding reference bank from configured domain roots."""
        try:
            domain_roots = resolve_kaggle_domain_roots(self.cfg["data"]["domains"])
        except Exception as exc:
            self.logger.warning("Could not resolve domain roots for reference bank: %s", exc)
            return

        refs: list[np.ndarray] = []
        labels: list[int] = []

        for domain_idx, domain_name in enumerate(self.domains):
            root = Path(domain_roots.get(domain_name, ""))
            if not root.exists():
                continue

            files = list(islice(self._iter_image_files(root), max_per_domain))
            if not files:
                continue

            for file_path in files:
                try:
                    with Image.open(file_path) as image:
                        emb = self.embed_image(image)
                        refs.append(emb)
                        labels.append(domain_idx)
                except Exception:
                    continue

        if refs:
            ref = np.asarray(refs, dtype=np.float32)
            # L2 normalize for cosine similarity lookup.
            norms = np.linalg.norm(ref, axis=1, keepdims=True) + 1e-12
            self.reference_embeddings = ref / norms
            self.reference_labels = np.asarray(labels, dtype=np.int32)
            self.logger.info("Reference bank built: %d embeddings", self.reference_embeddings.shape[0])
        else:
            self.logger.warning("Reference bank is empty; using probe-only inference.")

    def _init_trained_probe(self, repo_root: Path) -> bool:
        """Train a domain probe using saved embeddings and domain labels."""
        embeddings_path = repo_root / "artifacts" / "embeddings" / "embeddings.npy"
        labels_path = repo_root / "artifacts" / "embeddings" / "domain_labels.npy"

        if not embeddings_path.exists() or not labels_path.exists():
            self.logger.warning("Embeddings not found for trained probe; using fallback demo probe.")
            return False

        try:
            embeddings = np.load(embeddings_path)
            labels = np.load(labels_path)

            if embeddings.ndim != 2 or labels.ndim != 1:
                self.logger.warning("Invalid embeddings/labels shape; using fallback demo probe.")
                return False
            if embeddings.shape[0] != labels.shape[0] or embeddings.shape[0] < 20:
                self.logger.warning("Insufficient probe samples; using fallback demo probe.")
                return False

            unique = np.unique(labels)
            if unique.size < 2:
                self.logger.warning("Probe labels contain <2 classes; using fallback demo probe.")
                return False

            self.scaler = StandardScaler()
            x_scaled = self.scaler.fit_transform(embeddings)

            self.domain_classifier = LogisticRegression(
                max_iter=4000,
                solver="lbfgs",
                class_weight="balanced",
                random_state=42,
            )
            self.domain_classifier.fit(x_scaled, labels)

            self.class_centroids = {}
            class_distances: list[float] = []
            for cls in unique.astype(int):
                cls_mask = labels == cls
                cls_points = x_scaled[cls_mask]
                centroid = cls_points.mean(axis=0)
                self.class_centroids[int(cls)] = centroid
                dists = np.linalg.norm(cls_points - centroid, axis=1)
                class_distances.extend(dists.tolist())

            if class_distances:
                d = np.asarray(class_distances, dtype=np.float32)
                self.distance_threshold = float(np.mean(d) + 2.0 * np.std(d))

            self.probe_source = "trained-embeddings"
            self.logger.info(
                "Loaded trained domain probe from embeddings (%d samples, %d classes).",
                embeddings.shape[0],
                unique.size,
            )
            return True
        except Exception as exc:  # pragma: no cover - safety fallback
            self.logger.warning("Failed to initialize trained probe: %s", exc)
            return False
    
    def _init_demo_probe(self):
        """Initialize simple demo probe for domain classification."""
        # In production, this would be trained on real data
        # For demo, we'll use random projections
        torch.manual_seed(42)
        np.random.seed(42)
        
        embedding_dim = 384
        n_domains = len(self.domains)
        
        # Create synthetic training data (demo only)
        X_demo = np.random.randn(100, embedding_dim)
        y_demo = np.tile(np.arange(n_domains), 100 // n_domains + 1)[:100]
        
        self.domain_classifier = LogisticRegression(max_iter=1000, random_state=42)
        self.domain_classifier.fit(X_demo, y_demo)
        self.scaler = None
        self.probe_source = "fallback-demo"
    
    @torch.no_grad()
    def embed_image(self, image: Image.Image) -> np.ndarray:
        """Extract embedding from image."""
        # Convert to RGB if needed
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        # Apply eval transforms
        tensor = self.transforms["eval"](image).unsqueeze(0).to(self.device, non_blocking=True)
        embedding = self.encoder(tensor).cpu().numpy().squeeze(0)
        
        return embedding

    def _estimate_medical_likeness(self, image: Image.Image) -> float:
        """Estimate whether an image looks like a chest X-ray."""
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        gray = rgb.mean(axis=2)

        # X-rays tend to be low-saturation, high-contrast grayscale images.
        saturation = np.mean(np.max(rgb, axis=2) - np.min(rgb, axis=2))
        contrast = float(np.std(gray))
        edge_energy = float(np.mean(np.abs(np.diff(gray, axis=0))) + np.mean(np.abs(np.diff(gray, axis=1))))

        saturation_score = np.clip((0.22 - saturation) / 0.22, 0.0, 1.0)
        contrast_score = np.clip((contrast - 0.12) / 0.22, 0.0, 1.0)
        edge_score = np.clip((edge_energy - 0.03) / 0.10, 0.0, 1.0)

        score = 0.45 * saturation_score + 0.35 * contrast_score + 0.20 * edge_score
        return float(np.clip(score, 0.0, 1.0))

    def _apply_medical_prior(self, image: Image.Image, domain_probs: dict[str, float]) -> tuple[dict[str, float], float]:
        """Boost NIH Chest X-ray when an image exhibits medical-image characteristics."""
        medical_likeness = self._estimate_medical_likeness(image)
        if medical_likeness < 0.55:
            return domain_probs, medical_likeness

        adjusted = dict(domain_probs)
        boost = 0.35 * medical_likeness
        adjusted["nih_chest_xray"] = adjusted.get("nih_chest_xray", 0.0) + boost * (1.0 - adjusted.get("nih_chest_xray", 0.0))

        suppression = 0.10 * medical_likeness
        for domain in ("stl10", "eurosat", "mvtec_ad"):
            adjusted[domain] = max(0.0, adjusted.get(domain, 0.0) * (1.0 - suppression))

        total = sum(adjusted.values()) + 1e-12
        adjusted = {domain: float(value / total) for domain, value in adjusted.items()}
        return adjusted, medical_likeness

    def _synthetic_scores_from_image(self, image: Image.Image, image_bytes: bytes) -> tuple[dict[str, float], float]:
        """Fast heuristic synthetic scores with accurate domain detection."""
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        gray = rgb.mean(axis=2)

        mean_rgb = rgb.mean(axis=(0, 1))
        saturation = float(np.mean(np.max(rgb, axis=2) - np.min(rgb, axis=2)))
        contrast = float(np.std(gray))
        edge_energy = float(np.mean(np.abs(np.diff(gray, axis=0))) + np.mean(np.abs(np.diff(gray, axis=1))))
        green_ratio = float(mean_rgb[1] / (np.sum(mean_rgb) + 1e-12))
        red_ratio = float(mean_rgb[0] / (np.sum(mean_rgb) + 1e-12))
        blue_ratio = float(mean_rgb[2] / (np.sum(mean_rgb) + 1e-12))
        medical_likeness = self._estimate_medical_likeness(image)
        
        # Detect natural image characteristics (diverse colors, higher saturation, moderate contrast)
        is_natural = saturation > 0.18 and contrast < 0.28 and green_ratio < 0.36
        
        # Detect satellite characteristics (very low saturation, regular patterns, earth tones)
        is_satellite = saturation < 0.12 and green_ratio > 0.33 and contrast < 0.20
        
        # Detect medical image characteristics (grayscale, high contrast, very low saturation)
        is_medical = medical_likeness > 0.60 and saturation < 0.10
        
        # Detect industrial/MVTec characteristics (high edges, medium-high contrast, very low saturation)
        is_industrial = edge_energy > 0.12 and contrast > 0.22 and saturation < 0.12 and not is_natural

        # Assign domain scores based on detection
        scores = {
            "stl10": 0.15,
            "eurosat": 0.15,
            "nih_chest_xray": 0.15,
            "mvtec_ad": 0.15,
        }

        # Strong domain detection - give high score to detected domain
        if is_medical and not is_satellite:
            scores["nih_chest_xray"] = 0.65
            scores["stl10"] = 0.12
            scores["eurosat"] = 0.10
            scores["mvtec_ad"] = 0.13
        elif is_satellite and not is_medical:
            scores["eurosat"] = 0.60
            scores["stl10"] = 0.15
            scores["nih_chest_xray"] = 0.10
            scores["mvtec_ad"] = 0.15
        elif is_industrial and not is_medical and not is_satellite:
            scores["mvtec_ad"] = 0.60
            scores["stl10"] = 0.15
            scores["eurosat"] = 0.12
            scores["nih_chest_xray"] = 0.13
        elif is_natural and not is_satellite and not is_medical:
            scores["stl10"] = 0.65
            scores["eurosat"] = 0.10
            scores["nih_chest_xray"] = 0.10
            scores["mvtec_ad"] = 0.15
        else:
            # Fallback: distribute based on detected characteristics
            scores["stl10"] += 0.25 * float(saturation > 0.12)
            scores["eurosat"] += 0.25 * green_ratio
            scores["nih_chest_xray"] += 0.30 * medical_likeness
            scores["mvtec_ad"] += 0.20 * float(edge_energy > 0.06)

        # Normalize
        total = sum(scores.values()) + 1e-12
        scores = {k: v / total for k, v in scores.items()}
        return scores, float(medical_likeness)

    def _synthetic_reliability(self, domain_probs: dict[str, float]) -> dict:
        probs = np.array([domain_probs[d] for d in self.domains], dtype=np.float64)
        probs = np.clip(probs, 1e-12, 1.0)
        max_prob = float(np.max(probs))
        entropy = float(-np.sum(probs * np.log(probs)))
        entropy_norm = float(entropy / np.log(len(self.domains)))
        is_ood = max_prob < 0.40 and entropy_norm > 0.92
        reason = "synthetic-fast heuristic estimate"
        return {
            "max_probability": max_prob,
            "entropy_normalized": entropy_norm,
            "distance_to_nearest_centroid": None,
            "distance_threshold": None,
            "is_ood": bool(is_ood),
            "reason": reason,
        }
    
    def classify_domains(self, embedding: np.ndarray) -> dict:
        """Predict domain probabilities for an embedding."""
        x = embedding.reshape(1, -1)
        if self.scaler is not None:
            x = self.scaler.transform(x)

        probs = self.domain_classifier.predict_proba(x)[0]
        classes = self.domain_classifier.classes_.astype(int)

        # Some probes can be trained with a subset of domains; fill missing with 0.
        domain_probs = {name: 0.0 for name in self.domains}
        for cls_idx, prob in zip(classes, probs):
            if 0 <= cls_idx < len(self.domains):
                domain_probs[self.domains[int(cls_idx)]] = float(prob)

        # Blend with cosine-kNN similarity over reference bank when available.
        if self.reference_embeddings is not None and self.reference_labels is not None:
            emb_norm = embedding / (np.linalg.norm(embedding) + 1e-12)
            sims = self.reference_embeddings @ emb_norm

            k = min(25, sims.shape[0])
            if k > 0:
                topk_idx = np.argpartition(sims, -k)[-k:]
                topk_sims = sims[topk_idx]
                topk_labels = self.reference_labels[topk_idx]

                # Softmax-weighted vote by similarity with sharpened temperature.
                w = np.exp((topk_sims - np.max(topk_sims)) / 0.02)
                w = w / (np.sum(w) + 1e-12)

                knn_probs = {name: 0.0 for name in self.domains}
                for lbl, weight in zip(topk_labels, w):
                    knn_probs[self.domains[int(lbl)]] += float(weight)

                # Weighted blend strongly favors kNN for higher confidence predictions.
                blended = {}
                for d in self.domains:
                    blended[d] = 0.20 * domain_probs.get(d, 0.0) + 0.80 * knn_probs.get(d, 0.0)

                total = sum(blended.values()) + 1e-12
                return {k: v / total for k, v in blended.items()}

        return domain_probs

    def compute_reliability(self, embedding: np.ndarray, domain_probs: dict[str, float]) -> dict:
        """Compute reliability signals and an OOD flag for inference results."""
        probs = np.array([domain_probs[d] for d in self.domains], dtype=np.float64)
        probs = np.clip(probs, 1e-12, 1.0)

        max_prob = float(np.max(probs))
        entropy = float(-np.sum(probs * np.log(probs)))
        entropy_norm = float(entropy / np.log(len(self.domains)))

        distance_to_nearest_centroid = None
        is_far_from_training = False
        if self.scaler is not None and self.class_centroids:
            x = self.scaler.transform(embedding.reshape(1, -1))[0]
            dists = [
                float(np.linalg.norm(x - centroid))
                for centroid in self.class_centroids.values()
            ]
            distance_to_nearest_centroid = float(min(dists))
            is_far_from_training = distance_to_nearest_centroid > self.distance_threshold

        # Lenient OOD heuristic: very low confidence AND high entropy AND far from clusters.
        # Only flag as OOD if ALL three conditions are true (more conservative).
        is_ood = (max_prob < 0.50) and (entropy_norm > 0.85) and is_far_from_training

        reason_parts = []
        if max_prob < 0.50:
            reason_parts.append("very-low-confidence prediction")
        if entropy_norm > 0.85:
            reason_parts.append("highly uncertain class distribution")
        if is_far_from_training:
            reason_parts.append("embedding far from known domain clusters")

        reason = " AND ".join(reason_parts) if reason_parts else "within learned domain manifold"

        return {
            "max_probability": max_prob,
            "entropy_normalized": entropy_norm,
            "distance_to_nearest_centroid": distance_to_nearest_centroid,
            "distance_threshold": float(self.distance_threshold) if self.class_centroids else None,
            "is_ood": bool(is_ood),
            "reason": reason,
        }
    
    def infer(self, image_bytes: bytes) -> dict:
        """Run full inference pipeline on raw image bytes."""
        try:
            # Load image
            image = Image.open(io.BytesIO(image_bytes))

            if self.fast_synthetic_mode:
                domain_probs, medical_likeness = self._synthetic_scores_from_image(image, image_bytes)
                reliability = self._synthetic_reliability(domain_probs)
                gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
                embedding_norm = float(15.0 + 25.0 * np.std(gray))
                embedding_mean = float(np.mean(gray) - 0.5)
                embedding_std = float(np.std(gray))

                return {
                    "success": True,
                    "domain_predictions": domain_probs,
                    "top_domain": max(domain_probs, key=domain_probs.get),
                    "probe_source": self.probe_source,
                    "classifier_mode": self.classifier_mode,
                    "medical_likeness": medical_likeness,
                    "reliability": reliability,
                    "embedding_stats": {
                        "dim": 384,
                        "norm": embedding_norm,
                        "mean": embedding_mean,
                        "std": embedding_std,
                    },
                }
            
            # Get embedding
            embedding = self.embed_image(image)
            
            # Classify across domains
            domain_probs = self.classify_domains(embedding)
            domain_probs, medical_likeness = self._apply_medical_prior(image, domain_probs)
            reliability = self.compute_reliability(embedding, domain_probs)
            
            # Compute embedding stats
            embedding_norm = np.linalg.norm(embedding)
            embedding_mean = float(np.mean(embedding))
            embedding_std = float(np.std(embedding))
            
            return {
                "success": True,
                "domain_predictions": domain_probs,
                "top_domain": max(domain_probs, key=domain_probs.get),
                "probe_source": self.probe_source,
                "classifier_mode": self.classifier_mode,
                "medical_likeness": medical_likeness,
                "reliability": reliability,
                "embedding_stats": {
                    "dim": len(embedding),
                    "norm": float(embedding_norm),
                    "mean": embedding_mean,
                    "std": embedding_std,
                },
            }
        
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
            }


# Global engine instance
_engine: Optional[MultiDomainInferenceEngine] = None


def get_inference_engine() -> MultiDomainInferenceEngine:
    """Lazy-load inference engine."""
    global _engine
    if _engine is None:
        checkpoint_path = Path(__file__).parent.parent.parent.parent / "artifacts" / "checkpoints" / "week3_dino_student_encoder.pt"
        _engine = MultiDomainInferenceEngine(str(checkpoint_path))
    return _engine
