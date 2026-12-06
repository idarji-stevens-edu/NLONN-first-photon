import numpy as np

from camera_distributions import camera_distributions
from digit_fields import digit_fields


def fourier_camera(X, ii, geo):
    """Fourier-plane photon distributions (pixels x images, centred order, single), as masked_cameras.m.
    (In MATLAB the local function cam of the full_training_* scripts.)"""
    N = geo.N; Z = np.zeros((N ** 2, len(ii)), dtype=np.float32); zG = np.zeros((geo.G, geo.G))
    for s in range(0, len(ii), 1000):
        q = slice(s, min(s + 1000, len(ii)))
        P = camera_distributions(digit_fields(X[:, :, ii[q]], geo), zG, geo, 'lens')
        Z[:, q] = np.fft.fftshift(P.reshape(N, N, -1, order='F'), axes=(0, 1)).reshape(N ** 2, -1, order='F')
    return Z
