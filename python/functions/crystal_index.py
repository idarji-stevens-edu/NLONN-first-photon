import numpy as np


def crystal_index(lam, T):
    """CRYSTAL_INDEX  Extraordinary index of 5 % MgO:PPLN at wavelength lam (m) and temperature T (C) [Gayer2008]."""
    a = [5.756, 0.0983, 0.202, 189.32, 12.52, 1.32e-2]
    b = [2.86e-6, 4.7e-8, 6.113e-8, 1.516e-4]
    f = (T - 24.5) * (T + 570.82); L2 = (lam * 1e6) ** 2
    return np.sqrt(a[0] + b[0] * f + (a[1] + b[1] * f) / (L2 - (a[2] + b[2] * f) ** 2)
                   + (a[3] + b[3] * f) / (L2 - a[4] ** 2) - a[5] * L2)
