import numpy as np

from kernel_rates import kernel_rates
from unpack_kernels import unpack_kernels


def design_accuracy(x, d, K, M, Y, beta):
    """DESIGN_ACCURACY  Training accuracy of a design, Eq. (B1): hard, and with the soft decision of Eq. (B2).
    Y: digits x 10 one-hot labels (classes 0-9); dec: class each kernel names."""
    tiny = np.finfo(float).tiny
    C, w = unpack_kernels(x, d, K)
    Q = w[:, None] * kernel_rates(C, M)
    P = Q / np.maximum(Q.sum(axis=0), tiny)            # P(first click from kernel j | digit)
    L = (P @ Y) / np.maximum(Y.sum(axis=0), 1)         # K x 10: class means of P
    dec = np.argmax(L, axis=1)
    acc_hard = np.mean(np.sum(P * ((dec[:, None] == np.arange(10)[None, :]) @ Y.T), axis=0))
    Z = beta * L / np.maximum(L.max(axis=1, keepdims=True), tiny)
    Z = np.exp(Z - Z.max(axis=1, keepdims=True)); Z = Z / Z.sum(axis=1, keepdims=True)   # soft decision
    acc_soft = np.mean(np.sum(P * (Z @ Y.T), axis=0))
    return acc_hard, acc_soft, dec
