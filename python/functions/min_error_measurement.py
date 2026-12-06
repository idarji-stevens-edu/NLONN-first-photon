import numpy as np


def _herm_eig(A):
    return np.linalg.eigh((A + A.conj().T) / 2)


def min_error_measurement(rho, p):
    """MIN_ERROR_MEASUREMENT  Minimum-error measurement of the states rho[:, :, c] with priors p (Helstrom).
    Gradient ascent on E_c = X_c' X_c over isometries X, started from the pretty-good measurement."""
    d = rho.shape[0]; n_c = rho.shape[2]
    W = np.stack([p[c] * (rho[:, :, c] + rho[:, :, c].conj().T) / 2 for c in range(n_c)], axis=2)

    # restrict to the support of the total state
    s, U = _herm_eig(W.sum(axis=2))
    V = U[:, s > 1e-10 * s.max()]; r = V.shape[1]
    Wr = np.stack([(lambda A: (A + A.conj().T) / 2)(V.conj().T @ W[:, :, c] @ V) for c in range(n_c)], axis=2)

    # pretty-good measurement as the start
    s, U = _herm_eig(Wr.sum(axis=2))
    ok = s > np.spacing(s.max()) * s.size; q = np.zeros(s.size); q[ok] = s[ok] ** -0.5
    S_half = U @ np.diag(q) @ U.conj().T; S_half = (S_half + S_half.conj().T) / 2
    X = np.zeros((n_c * r, r), dtype=complex)
    for c in range(n_c):
        s, U = _herm_eig(S_half @ Wr[:, :, c] @ S_half)
        ok = s > np.spacing(s.max()) * s.size; q = np.zeros(s.size); q[ok] = np.sqrt(s[ok])
        B = U @ np.diag(q) @ U.conj().T; X[c * r:(c + 1) * r, :] = (B + B.conj().T) / 2
    U, _, Vh = np.linalg.svd(X, full_matrices=False); X = U @ Vh

    def value(X):
        return sum(np.real(np.trace(X[c * r:(c + 1) * r] @ Wr[:, :, c] @ X[c * r:(c + 1) * r].conj().T)) for c in range(n_c))
    F = value(X)

    # gradient ascent on the isometries, with a backtracking step
    t = 1.0
    for it in range(500):
        G = np.vstack([X[c * r:(c + 1) * r] @ Wr[:, :, c] for c in range(n_c)])
        H = X.conj().T @ G; G = G - X @ (H + H.conj().T) / 2            # tangent direction
        if np.linalg.norm(G) < 1e-14:
            break
        accepted = False
        for ls in range(40):
            U, _, Vh = np.linalg.svd(X + t * G, full_matrices=False); Xn = U @ Vh
            Fn = value(Xn)
            if Fn > F:
                accepted = True; break
            t = t / 2
        if not accepted:
            break
        rel = (Fn - F) / max(1, abs(F))
        X = Xn; F = Fn; t = t * 1.5
        if rel < 1e-12:
            break
    E = np.zeros((d, d, n_c), dtype=complex)
    for c in range(n_c):
        Xc = X[c * r:(c + 1) * r]; A = Xc.conj().T @ Xc
        E[:, :, c] = V @ ((A + A.conj().T) / 2) @ V.conj().T
    return E
