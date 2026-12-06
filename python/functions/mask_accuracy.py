import numpy as np

F32 = np.float32


def inverse_rates(p):
    """ip = zeros(size(p)); ip(p > 0) = 1 ./ p(p > 0) with p single: single quotients in a double array."""
    ip = np.zeros(p.shape)
    ip[p > 0] = (F32(1) / p[p > 0]).astype(float)
    return ip


def mask_accuracy(w, Z, Y):
    """MASK_ACCURACY  Accuracy of a camera behind transmission mask w, with its best per-pixel rule.
    Z: pixels x images (single); Y: classes x images one-hot; S[k, c] = sum over class c of w_k Z[k, i] / p_i.
    Arithmetic in single where MATLAB mixes single and double, as masked_camera_trained.m."""
    w32 = np.asarray(w, dtype=float).astype(F32)
    p = w32 @ Z
    ip = inverse_rates(p)
    S = ((w32[:, None] * Z) @ (Y * ip).T.astype(F32)).astype(float)
    return np.sum(S.max(axis=1)) / Z.shape[1], S
