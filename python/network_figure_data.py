"""Data for Fig. 1: one test image of the main result, its kernels, recorded clicks and rates
The image is a typical correct decision that shows clicks under every kernel: true class 2 or 7,
its first click names it, its kernel has the largest rate, every kernel clicks at least twice in
the first 600 us, and its repeated-trial accuracy is nearest the median of its class.
Port of code/network_figure_data.m; writes ../results_python/network_figure.mat."""
import os
import sys

import numpy as np
import scipy.io

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from first_click_race import first_click_race  # noqa: E402
from load_clicks import load_clicks  # noqa: E402
from matlab_compat import load_mat, mat2str  # noqa: E402

res = os.path.join('..', 'results_python'); os.makedirs(res, exist_ok=True)
folder = os.path.join('..', 'data', 'three_class_order3')
test = load_mat(os.path.join(folder, 'test.mat'))
lib = load_mat(os.path.join(folder, 'library.mat'))
mn = load_mat(os.path.join('..', 'data', 'mnist', 'MNIST.mat'), 'test')
clicks, kernel_class = load_clicks(folder, 3)
y = test.label; n = y.size; t_int = test.t_int; tmax = 600e-6
first, trial_acc, _ = first_click_race(clicks, kernel_class, y, 100e-6, t_int)

# %% Choose the image
n_all = np.array([[np.sum((t >= 0) & (t < t_int)) for t in clicks[q]] for q in range(3)])
n_early = np.array([[np.sum((t >= 0) & (t < tmax)) for t in clicks[q]] for q in range(3)])
brightest = np.argmax(n_all, axis=0)
best = np.inf; i = None
for c in (2, 7):
    cand = np.flatnonzero((y == c) & (first == c) & (kernel_class[brightest] == c) & np.all(n_early >= 2, axis=0))
    med = np.nanmedian(trial_acc[y == c])
    if cand.size:
        k = int(np.argmin(np.abs(trial_acc[cand] - med))); dist = abs(trial_acc[cand[k]] - med)
        if dist < best:
            best = dist; i = cand[k]

# %% Save what the figure draws
sm = test.selected_mask.astype(int) - 1
cc = lib.mask_coeffs[:, sm]                          # kernels' HG coefficients (modes x 3)
dec = kernel_class.reshape(-1, 1); w = np.ones((3, 1))   # equal dwells
modes = lib.mode_mn
mnist_index = test.mnist_index[i]
img = mn.test.images[:, :, int(mnist_index) - 1].astype(float)
t1, t2, t3 = (np.sort(clicks[q][i]).reshape(1, -1) for q in range(3))
rates = np.array([[np.sum(t < t_int) for t in (t1, t2, t3)]]) / t_int   # counts/s
print('Test image %d (MNIST test %d), class %d: first click names %d, trials %.3f, rates %s counts/s' % (
    i + 1, mnist_index, y[i], first[i], trial_acc[i], mat2str(np.round(rates))))
scipy.io.savemat(os.path.join(res, 'network_figure.mat'), dict(
    cc=cc, w=w, dec=dec, img=img, t1=t1, t2=t2, t3=t3, modes=modes, mnist_index=float(mnist_index), rates=rates))
