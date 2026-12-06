import numpy as np


def class_indices(labels, classes, n_max):
    """CLASS_INDICES  Indices (0-based) of the first n_max images of each class, class by class."""
    labels = np.asarray(labels).ravel()
    idx = []
    for c in np.atleast_1d(classes):
        k = np.flatnonzero(labels == c)
        idx.append(k[:int(min(n_max, k.size))])
    return np.concatenate(idx)
