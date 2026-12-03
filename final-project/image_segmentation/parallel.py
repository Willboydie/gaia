"""Optional multi-threading shared by the segmentation stages."""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_POOL = None


def parallel(fns, threaded: bool = True) -> list:
    """[f() for f in fns], on a shared thread pool if threaded (OpenCV/NumPy
    release the GIL, so independent stages overlap on multi-core CPUs)."""
    global _POOL
    if not threaded or len(fns) < 2:
        return [f() for f in fns]
    if _POOL is None:
        _POOL = ThreadPoolExecutor(os.cpu_count() or 2)
    return list(_POOL.map(lambda f: f(), fns))


def run_jobs(jobs, rng, threaded: bool = True) -> list:
    """Run candidate generators job(rng) -> list and concatenate the results.
    Each job gets its own child RNG, so output is identical threaded or not."""
    rngs = [np.random.default_rng(s) for s in rng.integers(2**63, size=len(jobs))]
    out = parallel([lambda j=j, r=r: j(r) for j, r in zip(jobs, rngs)], threaded)
    return [e for c in out for e in c]