"""Choice of the class subset (Sec. V B): cross-validation on a ten-class tomography
A ten-class tomography (4 modes, 20 training digits per class) was ranked over all 582 subsets of
3-5 classes at acquisition time; the subsets below are that ranking's six best plus {0 2 4 7}.
Here kernels are designed on the training folds' response matrices and scored on each held-out
digit's own matrix (4 class-balanced folds). No rendering error enters.
Port of code/class_subset_choice.m (prints only). The designs use numpy's random starts and scipy's BFGS in
place of MATLAB's randn and fminunc, so the accuracies differ slightly from MATLAB's (see README)."""
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from design_kernels import design_kernels  # noqa: E402
from kernel_rates import kernel_rates  # noqa: E402
from matlab_compat import load_mat  # noqa: E402
from normalise_responses import normalise_responses  # noqa: E402
from response_matrices import response_matrices  # noqa: E402

tomo = load_mat(os.path.join('..', 'data', 'subset_choice', 'tomography.mat'))
M = response_matrices(tomo); y = tomo.label; d = M.shape[0]
subsets = [[0, 2, 4, 6], [2, 4, 6, 7, 9], [0, 2, 4, 6, 7], [0, 2, 4, 6, 9], [2, 4, 7], [0, 2, 6, 7, 9], [0, 2, 4, 7]]
# post-selected Fourier-plane camera on each subset (model screen, MNIST test digits)
camera_ps = np.array([37.1, 30.9, 31.5, 31.4, 46.5, 31.9, 37.8])
n_folds = 4

acc = np.zeros(len(subsets))
for u, cs in enumerate(subsets):
    m = np.flatnonzero(np.isin(y, cs)); ys = y[m]; Ms = M[:, :, m]; n = m.size
    fold = np.zeros(n)
    for c in cs:
        k = np.flatnonzero(ys == c); fold[k] = np.arange(k.size) % n_folds + 1
    p = np.zeros(n)
    for f in range(1, n_folds + 1):
        tr = fold != f; te = fold == f
        C, w, dec = design_kernels(Ms[:, :, tr], ys[tr], d, 4, 1, 0)[:3]
        Q = w[:, None] * kernel_rates(C, normalise_responses(Ms[:, :, te], 0))   # held-out digits' own rates
        P = Q / np.maximum(Q.sum(axis=0), np.finfo(float).tiny)
        p[te] = np.sum(P * (dec[:, None] == ys[te][None, :]), axis=0)
    acc[u] = p.mean()
    print('{%s}: designed %.1f %% (chance %.1f %%), post-selected camera %.1f %%, margin %+.1f pp' % (
        '  '.join(map(str, cs)), 100 * acc[u], 100 / len(cs), camera_ps[u], 100 * acc[u] - camera_ps[u]), flush=True)
best = int(np.argmax(100 * acc - camera_ps))
print('Largest margin over the camera: {%s}' % '  '.join(map(str, subsets[best])))
