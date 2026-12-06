import numpy as np
import scipy.fft


def camera_distributions(a, mask, geo, kind):
    """CAMERA_DISTRIBUTIONS  Where the photon lands on the camera (N^2 x n, columns sum to 1).
    kind 'lens'    : phase mask at the object plane, then a lens, camera at the Fourier plane
    kind 'fourier' : 4f system, phase mask at the Fourier plane, camera at the image plane
    mask: phase (rad), G x G for 'lens', N x N in FFT order for 'fourier'. Pixels are in FFT order."""
    N = geo.N
    if kind == 'lens':
        I = np.abs(scipy.fft.fft2(a * np.exp(1j * mask)[:, :, None], s=(N, N), axes=(0, 1), workers=-1)) ** 2
        P = I.reshape(N * N, -1, order='F')
        return P / P.sum(axis=0)
    F = scipy.fft.fft2(a, s=(N, N), axes=(0, 1), workers=-1)
    I = np.abs(scipy.fft.ifft2(np.exp(1j * mask)[:, :, None] * F, axes=(0, 1), workers=-1)) ** 2
    return (I / I.sum(axis=(0, 1))).reshape(N * N, -1, order='F')
