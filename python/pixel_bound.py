"""Bound for detectors that record only which pixel the photon reaches, Eq. (A1) (Appendix A)
Raw MNIST test set, photon probability proportional to brightness (Fischbacher & Sbaiz).
Port of code/pixel_bound.m (prints only)."""
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from matlab_compat import load_mat, mat2str  # noqa: E402

mn = load_mat(os.path.join('..', 'data', 'mnist', 'MNIST.mat'), 'test')
X = mn.test.images.reshape(784, -1, order='F')
y = mn.test.labels.ravel()

for c in (np.arange(10), np.array([2, 4, 7])):
    keep = np.isin(y, c)
    W = X[:, keep] / X[:, keep].sum(axis=0)              # each image's photon distribution
    P = np.column_stack([W[:, y[keep] == cq].sum(axis=1) / np.count_nonzero(keep) for cq in c])   # P(c, k)
    print('Classes %s: bound sum_k max_c P(c, k) = %.2f %% (%d test images)' % (
        mat2str(c), 100 * P.max(axis=1).sum(), np.count_nonzero(keep)))
