import numpy as np
import scipy.sparse


def lit_pixel_basis(lit, map_, g, B):
    """Block basis of the lit MNIST pixels on the model grid, as ideal_nlonn.m: each lit pixel's block of the
    signal illumination g, plus the rest of the beam. lit: 784 booleans; map_: MNIST pixel (1-784, 0 outside)
    at each grid point. Returns K = Bk' conj(B) / norm(B(:, 1)), the block weights w = |Bk' g|^2, the lit
    pixels (0-based) and st(X), the normalised signal states of images X (784 x n) in this basis.
    (In MATLAB this is written out inline in each script; here it is one function.)"""
    blk = np.flatnonzero(lit); nb = blk.size
    pos = np.full(785, nb); pos[blk + 1] = np.arange(nb)
    col = pos[map_.astype(int)]                       # block of each grid point (nb: rest of the beam)
    norms = np.sqrt(np.bincount(col, weights=g ** 2, minlength=nb + 1))
    Bk = scipy.sparse.csc_matrix((g / norms[col], (np.arange(map_.size), col)), shape=(map_.size, nb + 1))
    w = np.abs(Bk.T @ g) ** 2
    K = np.asarray(Bk.T @ np.conj(B)) / np.linalg.norm(B[:, 0])

    def st(Xq):
        A = np.vstack([np.sqrt(w[:-1])[:, None] * np.exp(1j * np.pi * Xq[blk, :]),
                       np.sqrt(w[-1]) * np.ones((1, Xq.shape[1]))])
        return A / np.linalg.norm(A, axis=0)
    return K, w, blk, st


def pixel_map(p):
    """MNIST pixel (1-784, 0 outside) at each point of the model grid, column-major as MATLAB's map(:)."""
    from matlab_compat import imresize_nearest
    N = p.N; sz = int(round(784 * 10.4e-6 / p.pitch)); pre = (N - sz) // 2
    m = np.zeros((N, N)); m[pre:pre + sz, pre:pre + sz] = imresize_nearest(np.arange(1, 785).reshape(28, 28, order='F').astype(float), (sz, sz))
    return m.ravel(order='F')


def signal_illumination(p):
    g = np.exp(-(p.X ** 2 + p.Y ** 2) / p.signal_w0 ** 2).ravel(order='F')
    return g / np.linalg.norm(g)
