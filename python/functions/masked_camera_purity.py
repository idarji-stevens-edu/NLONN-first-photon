import numpy as np


def masked_camera_purity(Ztr, ytr, Zte, yte, targets):
    """MASKED_CAMERA_PURITY  Camera behind a mask that keeps the purest pixels (Appendix A).
    Purity of a pixel: share of the training photons on it that come from its most common class.
    For each target mean acceptance, the smallest purity-ordered set reaching it is kept; the camera
    decides from the first photon that passes, by the class its pixel names (rule from training).
    Z: pixels x images photon distributions. A[t, i]: accuracy of test image i at target t.
    Returns A, n_pix, purity and the purity order (0-based)."""
    tiny = np.finfo(float).tiny
    n_tr = len(ytr)
    Pj = np.column_stack([Ztr[:, ytr == c].sum(axis=1).astype(float) / n_tr for c in range(10)])
    Px = Pj.sum(axis=1)
    purity = Pj.max(axis=1) / np.maximum(Px, tiny)
    order = np.argsort(-purity, kind='stable')
    acc_cum = np.cumsum(Px[order])                   # mean training acceptance of the first k pixels
    A = np.zeros((len(targets), len(yte))); n_pix = np.zeros(len(targets), dtype=int)
    Y = np.asarray(yte)[None, :] == np.arange(10)[:, None]
    for t in range(len(targets)):
        hit = np.flatnonzero(acc_cum >= targets[t] - 1e-12)
        k = hit[0] + 1 if hit.size else order.size
        keep = order[:k]; n_pix[t] = k
        Qtr = Ztr[keep, :].astype(float); p = Qtr.sum(axis=0); Qtr = Qtr / np.maximum(p, tiny); Qtr[:, p <= 0] = 0
        Qte = np.asarray(Zte[keep, :]); p = Qte.sum(axis=0); Qte = Qte / np.maximum(p, tiny); Qte[:, p <= 0] = 0
        P1 = np.column_stack([Qtr[:, ytr == c].sum(axis=1) for c in range(10)])
        d1 = np.argmax(P1, axis=1)
        A[t, :] = np.sum(Qte * Y[d1, :], axis=0)
    return A, n_pix, purity, order
