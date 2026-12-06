import numpy as np


def optimise_race_kernels(G, label, V0, max_iter):
    """OPTIMISE_RACE_KERNELS  One kernel per class maximising the mean first-click probability, Eq. (5).
    G: modes x images projections g(x); V0: modes x classes start. Gradient ascent with a
    backtracking step, columns kept at unit norm. history: objective after each step."""
    label = np.asarray(label).ravel(); cls = np.unique(label)
    tgt = np.searchsorted(cls, label)                  # cls is sorted (np.unique)
    V = V0 / np.linalg.norm(V0, axis=0)
    F = race_objective(V, G, tgt)[0]
    t = 1.0; history = [F]
    for it in range(max_iter):
        Gr = race_objective(V, G, tgt)[1]
        Gr = Gr - V * np.real(np.sum(np.conj(V) * Gr, axis=0))          # keep columns unit norm
        if np.linalg.norm(Gr) < 1e-14:
            break
        ok = False
        for ls in range(40):
            Vn = V + t * Gr; Vn = Vn / np.linalg.norm(Vn, axis=0)
            Fn = race_objective(Vn, G, tgt)[0]
            if Fn > F:
                ok = True; break
            t = t / 2
        if not ok:
            break
        rel = (Fn - F) / max(F, np.finfo(float).eps)
        V = Vn; F = Fn; t = t * 1.5
        history.append(F)
        if rel < 1e-10:
            break
    return V, np.array(history)


def race_objective(V, G, tgt):
    """Mean probability that the first click names the true class, and its gradient in conj(V)."""
    A = V.conj().T @ G; P = np.abs(A) ** 2; den = P.sum(axis=0); n = G.shape[1]
    cols = np.arange(n)
    num = P[tgt, cols]
    F = np.mean(num / den)
    Wt = np.tile(-(num / den ** 2), (P.shape[0], 1))
    Wt[tgt, cols] += 1 / den
    return F, (G @ (np.conj(A) * Wt).T) / n
