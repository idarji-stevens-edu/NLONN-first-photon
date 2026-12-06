import numpy as np


def normalise_responses(M, floor_level):
    """NORMALISE_RESPONSES  Positive part, unit trace, plus a floor on every kernel's rate."""
    d = M.shape[0]; M = M.copy()
    for i in range(M.shape[2]):
        Mi = (M[:, :, i] + M[:, :, i].conj().T) / 2
        ev, V = np.linalg.eigh(Mi)
        Mi = V @ np.diag(np.maximum(ev, 0)) @ V.conj().T
        M[:, :, i] = Mi / max(np.real(np.trace(Mi)), np.finfo(float).tiny) + floor_level * np.eye(d)
    return M
