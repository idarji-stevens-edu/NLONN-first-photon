import numpy as np


def digit_fields(X, geo):
    """DIGIT_FIELDS  Signal fields A exp(i pi v) of MNIST digits X (28 x 28 x n), Eq. (1)."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 2:
        X = X[:, :, None]
    if X.max() > 1:
        X = X / 255
    r = slice(geo.off, geo.off + 28 * geo.nsub)
    ph = np.zeros((geo.G, geo.G, X.shape[2]), order='F')
    ph[r, r, :] = X.repeat(geo.nsub, axis=0).repeat(geo.nsub, axis=1)
    return geo.amp[:, :, None] * np.exp(1j * np.pi * ph)
