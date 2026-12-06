from math import factorial

import numpy as np

from hermite import hermite


def crystal_kernels(p):
    """CRYSTAL_KERNELS  Kernel kappa_mn of each pump mode HG_mn on the signal modulator plane, Eq. (2).
    The pump mode and the fibre mode are focused into the crystal; at each depth z their product is
    propagated back at the signal wavelength and Fourier transformed to the modulator plane, and the
    slices are summed with e^{i dk z}. Separable in x and y.
    B: N^2 x K^2 (column b = m + K n, pixels in MATLAB's column-major order), idx[b] = [m, n]."""
    K = p.basis_order; N = p.N

    # mode indices and the peak of each uploaded mask (the modulator writes amplitude <= 1)
    idx = np.zeros((K ** 2, 2), dtype=int); peak = np.zeros(K ** 2); b = 0
    env = np.exp(-(p.X ** 2 + p.Y ** 2) / p.pump_w0 ** 2)
    for n in range(K):
        for m in range(K):
            idx[b] = [m, n]
            mask = hermite(m, np.sqrt(2) * p.X / p.pump_w0) * hermite(n, np.sqrt(2) * p.Y / p.pump_w0) * env
            peak[b] = np.abs(mask).max(); b += 1

    # geometry: the realised pump field is the mask times the illumination
    w_real = 1 / np.sqrt(1 / p.pump_w0 ** 2 + 1 / p.w_ill ** 2)
    w_Fp = p.lambda_p * p.lens_f / (np.pi * w_real)              # pump modes at the focus
    zR_p = np.pi * w_Fp ** 2 * p.n_p / p.lambda_p                # beams spread at lambda/n inside the crystal
    w_coll = p.lambda_f * p.coupler_f / (np.pi * p.fiber_mfd / 2)
    w_fc = p.lambda_f * p.lens_f2 / (np.pi * w_coll)             # fibre mode imaged into the crystal (~45 um)
    zR_f = np.pi * w_fc ** 2 * p.n_f / p.lambda_f
    k_s = 2 * np.pi * p.n_s / p.lambda_s

    # H_m(sqrt2 x / w0) exp(-x^2/w_real^2) expanded in H_j(sqrt2 x / w_real) exp(-x^2/w_real^2)
    gam = w_real / p.pump_w0; A = np.zeros((K, K))
    for m in range(K):
        for kk in range(m // 2 + 1):
            j = m - 2 * kk
            A[j, m] = gam ** (m - 2 * kk) * (gam ** 2 - 1) ** kk * factorial(m) / (factorial(kk) * factorial(j))

    # grids
    dz = p.L / p.n_z; z = (-p.L / 2 + dz / 2) + np.arange(p.n_z) * dz
    du = 2 * p.u_halfwidth / p.u_points; u = np.arange(-p.u_points // 2, p.u_points // 2) * du
    x = p.pitch * np.linspace(-N / 2 + 1, N / 2, N)
    W = du * np.exp(-1j * 2 * np.pi * np.outer(x, u) / (p.lambda_s * p.lens_f))   # focal plane -> modulator
    kx = 2 * np.pi * np.fft.ifftshift(np.arange(-p.u_points // 2, p.u_points // 2)) / (p.u_points * du)

    # z integral
    B = np.zeros((N * N, K ** 2), dtype=complex)
    phase_j = (-1j) ** np.arange(K)
    for zi in z:
        phi = hg_beam(0, u, zi, w_fc, zR_f, p.lambda_f / p.n_f)                   # fibre mode
        Hp = np.column_stack([phase_j[j] * hg_beam(j, u, zi, w_Fp, zR_p, p.lambda_p / p.n_p) for j in range(K)])
        q = np.conj(phi)[:, None] * (Hp @ A)
        if zi != 0:                                                              # back to the focus
            q = np.fft.ifft(np.exp(-1j * kx ** 2 * zi / (2 * k_s))[:, None] * np.fft.fft(q, axis=0), axis=0)
        kap = W @ q                                                              # N x K
        B += dz * np.exp(1j * p.delta_k * zi) * (kap[:, idx[:, 1]][:, None, :] * kap[:, idx[:, 0]][None, :, :]).reshape(
            N * N, K ** 2, order='F')
    return B / peak, idx


def hg_beam(j, u, z, w0, zR, lam):
    """One transverse dimension of a Hermite-Gaussian beam at distance z from its waist (Gouy phase included)."""
    w = w0 * np.sqrt(1 + (z / zR) ** 2)
    curv = 2 * np.pi / lam * z / (2 * (z ** 2 + zR ** 2))
    return (np.sqrt(w0 / w) * hermite(j, np.sqrt(2) * u / w) * np.exp(-u ** 2 / w ** 2) * np.exp(1j * curv * u ** 2)
            * np.exp(-1j * (j + 0.5) * np.arctan2(z, zR)))
