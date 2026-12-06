import numpy as np

from mask_accuracy import F32, mask_accuracy
from mask_best_move import mask_best_move
from mask_gradient import mask_gradient
from mask_validation import mask_validation


def masked_camera_trained(Z, y):
    """MASKED_CAMERA_TRAINED  Camera behind a trained per-pixel transmission mask (Appendix A).
    The training images are split into a design and a validation half (alternating within each class).
    1. Binary pixel sets: from the purity-ordered set at several mean acceptances, add or remove the
       single pixel that most raises the design accuracy, keeping the set best on validation.
    2. Transmissions: projected Adam on the design accuracy from the best set, w in [0, 1] with
       max w = 1, keeping the step best on validation.
    w: transmission of each pixel; d: class each pixel names (NaN where w = 0), from all training images."""
    starts = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
    Z = np.asarray(Z, dtype=F32); y = np.asarray(y).ravel(); classes = np.unique(y); n_p = Z.shape[0]
    Y = y[None, :] == classes[:, None]
    h = np.zeros(y.size, dtype=bool)
    for c in classes:
        ii = np.flatnonzero(y == c); h[ii[0::2]] = True
    Zd = Z[:, h]; Yd = Y[:, h]; Zv = Z[:, ~h]; Yv = Y[:, ~h]

    # 1. binary sets
    Pj = (Zd @ Yd.T.astype(F32)) / F32(Zd.shape[1]); Px = np.sum(Pj, axis=1, dtype=F32)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = Pj.max(axis=1) / np.maximum(Px, F32(np.finfo(float).tiny))
    order = np.argsort(-np.where(np.isnan(r), np.inf, r), kind='stable')   # NaN first, as MATLAB's 'descend'
    acc_cum = np.cumsum(Px[order], dtype=F32)
    best_val = -np.inf
    for s in starts:
        hit = np.flatnonzero(acc_cum.astype(float) >= s - 1e-12)   # MATLAB compares single with double in double
        k = hit[0] + 1 if hit.size else n_p
        A = np.zeros(n_p, dtype=bool); A[order[:k]] = True
        fd = mask_accuracy(A.astype(float), Zd, Yd)[0]; fv = mask_validation(A.astype(float), Zd, Yd, Zv, Yv)
        A_best = A.copy(); v_best = fv
        for it in range(300):
            fa, ua, fr, ur = mask_best_move(A, Zd, Yd)
            if max(fa, fr) <= fd + 1e-12:
                break
            if fa >= fr:
                A[ua] = True; fd = fa
            else:
                A[ur] = False; fd = fr
            fv = mask_validation(A.astype(float), Zd, Yd, Zv, Yv)
            if fv > v_best:
                v_best = fv; A_best = A.copy()
        if v_best > best_val:
            best_val = v_best; best_A = A_best
    w = best_A.astype(float)

    # 2. continuous transmissions
    m1 = np.zeros(n_p); m2 = np.zeros(n_p); w_best = w.copy(); v_best = best_val; since = 0
    for t in range(1, 1501):
        gr = mask_gradient(w, Zd, Yd)[1]
        m1 = 0.9 * m1 + (1 - 0.9) * gr; m2 = 0.999 * m2 + (1 - 0.999) * gr ** 2
        w = w + 0.02 * (m1 / (1 - 0.9 ** t)) / (np.sqrt(m2 / (1 - 0.999 ** t)) + 1e-12)
        w = np.maximum(w, 0); w = w / w.max()
        fv = mask_validation(w, Zd, Yd, Zv, Yv)
        if fv > v_best + 1e-12:
            v_best = fv; w_best = w.copy(); since = 0
        else:
            since += 1
        if since >= 300:
            break
    w = w_best; w[w < 1e-6] = 0

    # rule from all training images
    dk = np.argmax(mask_accuracy(w, Z, Y)[1], axis=1)
    d = classes[dk].astype(float); d[w == 0] = np.nan
    return w, d
