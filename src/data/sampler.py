from __future__ import annotations

import itertools
import random
from collections import defaultdict
from typing import Dict, Iterator, List

from torch.utils.data import Sampler


class DomainBalancedBatchSampler(Sampler[List[int]]):
    def __init__(self, domain_indices: Dict[int, List[int]], batch_size: int):
        if batch_size < len(domain_indices):
            raise ValueError("batch_size must be >= number of domains")
        self.domain_indices = domain_indices
        self.batch_size = batch_size
        self.domains = sorted(domain_indices.keys())
        self.samples_per_domain = batch_size // len(self.domains)
        self.remainder = batch_size % len(self.domains)

        self.max_batches = min(len(v) for v in domain_indices.values()) // max(1, self.samples_per_domain)

    def __iter__(self) -> Iterator[List[int]]:
        shuffled = {k: random.sample(v, len(v)) for k, v in self.domain_indices.items()}
        cursors = defaultdict(int)

        for _ in range(self.max_batches):
            batch = []
            for domain in self.domains:
                take = self.samples_per_domain + (1 if domain < self.remainder else 0)
                start = cursors[domain]
                end = start + take
                batch.extend(shuffled[domain][start:end])
                cursors[domain] = end
            random.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return self.max_batches


def build_domain_index_map(dataset) -> Dict[int, List[int]]:
    mapping: Dict[int, List[int]] = defaultdict(list)
    for idx, (domain_idx, _) in enumerate(dataset.index_map):
        mapping[domain_idx].append(idx)
    return dict(mapping)
