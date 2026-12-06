import numpy as np

F32 = np.float32


def mask_best_move(A, Z, Y):
    """MASK_BEST_MOVE  Accuracy after the best single-pixel addition to, and removal from, the set A.
    All candidates are evaluated at once. Returns f_add, u_add, f_rem, u_rem (pixels 0-based; u_rem None
    when nothing can be removed)."""
    n = Z.shape[1]; n_c = Y.shape[0]; a = np.flatnonzero(A); p = np.sum(Z[a, :], axis=0, dtype=F32)
    # additions
    U = np.flatnonzero(~A & np.any(Z > 0, axis=1))
    Sa = np.zeros((a.size, U.size, n_c)); su = np.zeros((U.size, n_c))
    for c in range(n_c):
        ii = Y[c, :]; ZU = Z[np.ix_(U, ii)]; W = F32(1) / (p[ii][None, :] + ZU)
        Sa[:, :, c] = Z[np.ix_(a, ii)] @ W.T; su[:, c] = np.sum(ZU * W, axis=1, dtype=F32)
    f = (Sa.max(axis=2).sum(axis=0) + su.max(axis=1)) / n
    j = np.argmax(f); f_add = f[j]; u_add = U[j]
    # removals
    if a.size <= 1:
        return f_add, u_add, -np.inf, None
    S = np.zeros((a.size, a.size, n_c))
    for c in range(n_c):
        ii = Y[c, :]; Za = Z[np.ix_(a, ii)]; pr = p[ii][None, :] - Za
        ok = pr.astype(float) > 1e-15
        W = np.zeros(pr.shape); W[ok] = (F32(1) / pr[ok]).astype(float)
        S[:, :, c] = Za @ W.T.astype(F32)               # kept pixel x removed pixel
    M = S.max(axis=2); np.fill_diagonal(M, 0)
    f = M.sum(axis=0) / n; j = np.argmax(f)
    return f_add, u_add, f[j], a[j]
