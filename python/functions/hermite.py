from math import factorial

import numpy as np


def hermite(n, x):
    """HERMITE  Physicists' Hermite polynomial H_n(x)."""
    y = 0
    for m in range(n // 2 + 1):
        y = y + (((-1) ** m) / (factorial(m) * factorial(n - 2 * m)) * ((2 * np.asarray(x)) ** (n - 2 * m)))
    return factorial(n) * y
