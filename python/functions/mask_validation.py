import numpy as np

from mask_accuracy import F32, inverse_rates, mask_accuracy


def mask_validation(w, Zd, Yd, Zv, Yv):
    """MASK_VALIDATION  Accuracy on the validation half with the rule from the design half."""
    d = np.argmax(mask_accuracy(w, Zd, Yd)[1], axis=1)
    w32 = np.asarray(w, dtype=float).astype(F32)
    ip = inverse_rates(w32 @ Zv)
    hit = Yv[d, :]                                    # does pixel k name image i's class
    a = np.sum((w32[:, None] * Zv) * hit, axis=0, dtype=F32)
    return float(np.sum(a * ip.astype(F32), dtype=F32)) / Zv.shape[1]
