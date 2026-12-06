import numpy as np

from matlab_compat import top_eigenvector
from optimise_race_kernels import optimise_race_kernels


def fit_race_kernels(Gtr, y, classes, max_iter=1500):
    """One kernel per class from each class's top mode, then optimise_race_kernels (as the scripts' fit_kernels)."""
    V0 = np.column_stack([top_eigenvector(Gtr[:, y == c] @ Gtr[:, y == c].conj().T) for c in classes])
    return optimise_race_kernels(Gtr, y, V0, max_iter)
