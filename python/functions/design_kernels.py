import numpy as np
import scipy.optimize

from design_accuracy import design_accuracy
from matlab_compat import RandStream
from min_error_measurement import min_error_measurement
from normalise_responses import normalise_responses
from unpack_kernels import unpack_kernels


def design_kernels(M, label, K, n_starts, seed, floor_level):
    """DESIGN_KERNELS  Design K kernels and dwells on measured response matrices (Appendix B, Candidates).
    M: d x d x n per-digit response matrices; label: classes 0-9
    Starts: the single modes, the min-error measurement's rank-one parts, random superpositions.
    Each start is optimised by BFGS (MATLAB: fminunc, quasi-Newton) on the soft accuracy (beta 30, then 100);
    the design with the best hard training accuracy is returned.
    history: [beta, hard accuracy, soft accuracy] after every iteration of the returned start.
    The random starts use numpy's normal draws, not MATLAB's, so designs differ from MATLAB's."""
    d = M.shape[0]
    M = normalise_responses(M, floor_level)
    Y = (np.asarray(label).ravel()[:, None] == np.arange(10)[None, :]).astype(float)
    rs = RandStream(seed)

    def random_kernels(k):
        Cr = rs.randn(d, k) + 1j * rs.randn(d, k)
        return Cr / np.linalg.norm(Cr, axis=0) if k else Cr

    # start 1: the single modes (plus random superpositions if K > d)
    starts = [(np.hstack([np.eye(d), random_kernels(K - d)]), np.ones(K))]

    # start 2: the min-error measurement on the class-mean matrices, split into rank-one parts
    cl = np.flatnonzero(Y.any(axis=0)); rho = np.zeros((d, d, cl.size), dtype=complex)
    for q, c in enumerate(cl):
        Mc = M[:, :, Y[:, c] > 0].mean(axis=2); rho[:, :, q] = Mc / np.real(np.trace(Mc))
    E = min_error_measurement(rho, Y[:, cl].sum(axis=0) / Y.shape[0])
    V = []; lam = []
    for c in range(E.shape[2]):
        e, U = np.linalg.eigh((E[:, :, c] + E[:, :, c].conj().T) / 2); k = e > 1e-9
        V.append(U[:, k]); lam.append(e[k])
    V = np.hstack(V); lam = np.concatenate(lam)
    o = np.argsort(-lam, kind='stable'); lam = lam[o]; V = V[:, o]
    if V.shape[1] >= K:
        starts.append((V[:, :K], lam[:K]))
    else:                                            # too few parts: pad with random superpositions
        starts.append((np.hstack([V, random_kernels(K - V.shape[1])]),
                       np.concatenate([lam, lam.mean() * np.ones(K - V.shape[1])])))

    # further starts: random superpositions
    while len(starts) < n_starts:
        starts.append((random_kernels(K), np.ones(K)))

    # optimise each start
    acc = -np.inf
    for C0, w0 in starts:
        x = np.concatenate([np.real(C0).ravel(order='F'), np.imag(C0).ravel(order='F'), np.log(np.maximum(w0, 1e-6))])
        hist_s = []
        for beta in (30, 100):
            X = [x]
            with np.errstate(over='ignore', invalid='ignore'):   # long trial steps overflow exp(log w), as in MATLAB
                x = scipy.optimize.minimize(lambda xx: -design_accuracy(xx, d, K, M, Y, beta)[1], x, method='BFGS',
                                            callback=lambda xk: X.append(xk.copy()),
                                            options=dict(maxiter=300, gtol=1e-6, xrtol=1e-6)).x
            hist_s += [[beta, *design_accuracy(xk, d, K, M, Y, beta)[:2]] for xk in X]
        a, _, dec_s = design_accuracy(x, d, K, M, Y, 100)
        if a > acc:
            acc = a; dec = dec_s; history = np.array(hist_s)
            C, w = unpack_kernels(x, d, K)
    return C, w, dec, acc, history
