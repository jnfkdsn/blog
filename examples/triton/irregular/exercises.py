"""Two local tasks. Keep the public signatures; implement only the TODOs."""


def combine_assignments(z, inverse, weights):
    """z: [T*k,D], inverse: [T*k], weights: [T,k], CPU tensors.

    Return [T,D]. inverse[t*k+s] locates this assignment in z.
    Accumulate in weights.dtype. T may be zero; k >= 1.
    """
    raise NotImplementedError("TODO: restore token/slot order and combine")


def worker_tasks(worker, workers, total_tasks):
    """Return this worker's ascending task IDs for static cyclic allocation.

    0 <= worker < workers; workers > 0; total_tasks >= 0.
    """
    raise NotImplementedError("TODO: enumerate this worker's tasks")
