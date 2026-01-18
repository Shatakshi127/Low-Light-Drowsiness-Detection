import numpy as np
from collections import Counter


def compute_class_weights(labels):
    counts = Counter(labels)
    total = sum(counts.values())
    weights = {cls: total / count for cls, count in counts.items()}
    return weights


def oversample_indices(labels):
    counts = Counter(labels)
    max_count = max(counts.values())

    indices = []
    for cls, count in counts.items():
        cls_indices = [i for i, l in enumerate(labels) if l == cls]
        indices.extend(
            np.random.choice(cls_indices, max_count, replace=True)
        )

    return indices
