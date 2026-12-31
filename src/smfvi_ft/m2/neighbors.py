"""Check the compiled Annoy backend used by both stages of SpaMosaic."""
from __future__ import annotations
from functools import lru_cache
import numpy as np

from .protocol import digest, require


@lru_cache(maxsize=1)
def check_neighbors():
    """Validate native search results without using any study data or global RNG state."""
    from spamosaic.utils import nn_approx
    probe = np.random.default_rng(448).normal(size=(180, 32)).astype(np.float32)
    trials = {}
    for metric, power in (("manhattan", 1), ("euclidean", 2)):
        ids, d = nn_approx(probe[:25], probe, norm=False, knn=10, metric=metric,
                           n_trees=10, include_distances=True)
        require(ids.shape == d.shape == (25, 10), f"Annoy {metric} returned incomplete neighbor lists")
        require(np.array_equal(ids[:, 0], np.arange(25)) and
                all(len(np.unique(row)) == 10 for row in ids), "Annoy failed self-retrieval")
        true = np.linalg.norm(probe[ids] - probe[:25, None, :], ord=power, axis=2)
        require(np.isfinite(d).all() and np.allclose(true, d, atol=1e-6, rtol=1e-5),
                "Annoy distances disagree with coordinates")
        trials[metric] = ids.astype(np.int32)
    return digest(trials)
