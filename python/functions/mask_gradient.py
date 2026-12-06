import numpy as np

from mask_accuracy import F32, inverse_rates


def mask_gradient(w, Z, Y):
    """MASK_GRADIENT  Accuracy behind mask w and its gradient in w (rule held at its argmax)."""
    n = Z.shape[1]
    w32 = np.asarray(w, dtype=float).astype(F32)
    ip = inverse_rates(w32 @ Z); ip32 = ip.astype(F32)
    S = Z @ (Y * ip).T.astype(F32)
    d = np.argmax(S, axis=1)
    hit = Y[d, :]
    a = np.sum((w32[:, None] * Z) * hit, axis=0, dtype=F32)
    f = float(np.sum(a * ip32, dtype=F32)) / n
    gr = (np.sum(Z * hit * ip32, axis=1, dtype=F32) - Z @ (a * (ip ** 2).astype(F32))).astype(float) / n
    return f, gr
