import numpy as np

from class_indices import class_indices


def mnist_gray(D, ii):
    """Images ii (0-based) of an MNIST set as 784 x n gray levels in [0, 1], and their labels."""
    X = D.images[:, :, ii].reshape(784, -1, order='F').astype(float)
    if X.max() > 1:
        X = X / 255
    return X, D.labels.ravel()[ii]


def mnist_subset(D, classes, n):
    """First n images of each class, as 784 x images gray levels in [0, 1]: X, y, indices (0-based)."""
    idx = class_indices(D.labels.ravel(), classes, n)
    X, y = mnist_gray(D, idx)
    return X, y, idx
