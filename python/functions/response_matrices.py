import numpy as np


def response_matrices(tomo):
    """RESPONSE_MATRICES  Per-digit d x d response matrices from the tomography (Appendix B, Eq. B3).
    Diagonal: the single-mode rates. Off-diagonal: the fringe of each mode pair over its phase steps,
    R = A + B cos(phi) + C sin(phi), gives M_ab = s_ab^2 (B + iC) / (2 r)."""
    d = tomo.mode_mn.shape[0]; n = tomo.rate.shape[1]
    M = np.zeros((d, d, n), dtype=complex)
    single = np.array([k == 'single' for k in tomo.mask_kind])
    for a in range(1, d + 1):
        t = np.flatnonzero(single & (tomo.mask_mode_a == a))
        M[a - 1, a - 1, :] = tomo.rate[t, :]
    ph = np.asarray(tomo.pair_phases_deg, dtype=float).ravel() * np.pi / 180
    X = np.column_stack([np.ones(ph.size), np.cos(tomo.phase_factor * ph), np.sin(tomo.phase_factor * ph)])
    for a in range(1, d + 1):
        for b in range(a + 1, d + 1):
            t = np.flatnonzero(~single & (tomo.mask_mode_a == a) & (tomo.mask_mode_b == b))
            if t.size == 0:
                continue
            t = t[np.argsort(tomo.mask_phase_deg[t], kind='stable')]
            fit = np.linalg.lstsq(X, tomo.rate[t, :], rcond=None)[0]   # A, B, C for every digit
            v = tomo.mask_scale[t[0]] ** 2 / (2 * tomo.pair_scale) * (fit[1] + 1j * fit[2])
            M[a - 1, b - 1, :] = v
            M[b - 1, a - 1, :] = np.conj(v)
    return M
