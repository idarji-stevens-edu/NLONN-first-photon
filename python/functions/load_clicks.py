import os

import numpy as np

from matlab_compat import load_mat


def load_clicks(folder, n_kernels):
    """LOAD_CLICKS  Recorded test clicks of the trained kernels, in seconds.
    clicks[j][i]: click times of kernel j on test image i (s from the acquisition's start)."""
    clicks = []
    kernel_class = np.zeros(n_kernels)
    for j in range(n_kernels):
        f = load_mat(os.path.join(folder, 'clicks_k%d.mat' % (j + 1)))
        clicks.append([np.atleast_1d(t).astype(float) * 1e-12 for t in f.pat_ps])
        kernel_class[j] = f.kernel_class
    return clicks, kernel_class
