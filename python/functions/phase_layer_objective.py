import numpy as np
import scipy.fft


def phase_layer_objective(a, y, mask, d, geo, kind):
    """PHASE_LAYER_OBJECTIVE  J = mean probability that the photon lands on a pixel of its own class,
    Eq. (A2), and its gradient in the phase mask, Eq. (A3).
    kind 'lens': mask theta at the object plane; 'fourier': mask phi at the Fourier plane."""
    N = geo.N; G = geo.G; n = a.shape[2]
    W = (np.asarray(d).ravel()[:, None] == np.asarray(y).ravel()[None, :]).reshape(N, N, n, order='F')   # own class
    fft2 = lambda v: scipy.fft.fft2(v, s=(N, N), axes=(0, 1), workers=-1)       # noqa: E731
    ifft2 = lambda v: scipy.fft.ifft2(v, axes=(0, 1), workers=-1)               # noqa: E731
    if kind == 'lens':
        f = a * np.exp(1j * mask)[:, :, None]
        F = fft2(f); I = np.abs(F) ** 2
        S = I.sum(axis=(0, 1))                       # does not depend on theta (Parseval)
        J = np.mean((W * I).sum(axis=(0, 1)) / S)
        gF = N ** 2 * ifft2(W * F)[:G, :G, :]        # back to the phase layer
        g = np.sum(-2 * np.imag(f * np.conj(gF)) / S, axis=2) / n
    else:
        HF = np.exp(1j * mask)[:, :, None] * fft2(a)
        u = ifft2(HF); I = np.abs(u) ** 2
        T = I.sum(axis=(0, 1))
        Ji = (W * I).sum(axis=(0, 1)) / T; J = np.mean(Ji)
        B = fft2((W - Ji) * u) / N ** 2              # back to the Fourier plane
        g = np.sum(-2 * np.imag(np.conj(B) * HF) / T, axis=2) / n
    return J, g
