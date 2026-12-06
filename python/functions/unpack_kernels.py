import numpy as np


def unpack_kernels(x, d, K):
    """UNPACK_KERNELS  Optimiser vector [Re C; Im C; log w] -> unit-norm kernels C (d x K) and dwells w."""
    C = x[:d * K].reshape(d, K, order='F') + 1j * x[d * K:2 * d * K].reshape(d, K, order='F')
    C = C / np.maximum(np.linalg.norm(C, axis=0), np.finfo(float).tiny)
    return C, np.exp(x[2 * d * K:])
