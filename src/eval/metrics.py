from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score


def clustering_metrics(embeddings: np.ndarray, labels: np.ndarray, k: int) -> Dict[str, float]:
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    clusters = kmeans.fit_predict(embeddings)
    return {
        "nmi": float(normalized_mutual_info_score(labels, clusters)),
        "ari": float(adjusted_rand_score(labels, clusters)),
        "silhouette": float(silhouette_score(embeddings, labels)),
    }
