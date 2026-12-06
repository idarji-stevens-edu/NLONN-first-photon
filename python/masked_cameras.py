"""Cameras that lose photons: behind a purity-ranked mask and a trained mask (Appendix A)
Fourier-plane camera on the full 164 x 164 grid; rules from 3000 training images per class.
Port of code/masked_cameras.m; writes ../results_python/."""
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from camera_distributions import camera_distributions  # noqa: E402
from class_indices import class_indices  # noqa: E402
from digit_fields import digit_fields  # noqa: E402
from masked_camera_purity import masked_camera_purity  # noqa: E402
from masked_camera_trained import masked_camera_trained  # noqa: E402
from matlab_compat import load_mat, write_table  # noqa: E402
from signal_geometry import signal_geometry  # noqa: E402

res = os.path.join('..', 'results_python'); os.makedirs(res, exist_ok=True)
mn = load_mat(os.path.join('..', 'data', 'mnist', 'MNIST.mat'))
test = load_mat(os.path.join('..', 'data', 'three_class_order3', 'test.mat'))
classes = test.classes
ytr = mn.training.labels.ravel(); yte = mn.test.labels.ravel()
idx = test.mnist_index.astype(int) - 1; y = test.label
geo = signal_geometry(); N = geo.N; zG = np.zeros((geo.G, geo.G))
targets = np.logspace(-3, 0, 31)                     # mean acceptances tried


def centred(P):
    return np.fft.fftshift(P.reshape(N, N, -1, order='F'), axes=(0, 1)).reshape(N ** 2, -1, order='F')


# %% Photon distributions (centred pixel order)
itr = class_indices(ytr, classes, 3000); y_tr = ytr[itr]
Ztr = np.zeros((N ** 2, itr.size), dtype=np.float32)
for s in range(0, itr.size, 2000):
    q = slice(s, min(s + 2000, itr.size))
    Ztr[:, q] = centred(camera_distributions(digit_fields(mn.training.images[:, :, itr[q]], geo), zG, geo, 'lens'))
Zte = centred(camera_distributions(digit_fields(mn.test.images[:, :, idx], geo), zG, geo, 'lens'))
ite = class_indices(yte, classes, np.inf); iout = ite[~np.isin(ite, idx)]      # other test images of the subset
Zout = centred(camera_distributions(digit_fields(mn.test.images[:, :, iout], geo), zG, geo, 'lens'))

# %% Purity-ranked mask; acceptance chosen on the other test images of the subset
A, n_pix, purity, order = masked_camera_purity(Ztr, y_tr, Zte, y, targets)
A_out = masked_camera_purity(Ztr, y_tr, Zout, yte[iout], targets)[0]
k = int(np.argmax(A_out.mean(axis=1)))
keep = order[:n_pix[k]]
pass_ = Zte[keep, :].sum(axis=0)
brightest = int(np.argmax(Ztr.astype(float).sum(axis=1)))
print('Purity-ranked mask: %d pixels of purity %.2f-%.2f, passing %.2f %% of the photons: %.1f %%' % (
    n_pix[k], purity[keep].min(), purity[keep].max(), 100 * pass_.mean(), 100 * A[k].mean()))
print('Brightest pixel (centre of the focal spot): purity %.2f; a pixel without class information: %.2f' % (
    purity[brightest], 1 / classes.size))
acc_purity = A[k]

# %% Trained transmission mask
w, d = masked_camera_trained(Ztr.astype(float), y_tr)
d[np.isnan(d)] = -1
pass_ = np.sum(w[:, None] * Zte, axis=0)
acc_trained = np.sum(w[:, None] * Zte * (d[:, None] == y[None, :]), axis=0) / np.maximum(pass_, np.finfo(float).tiny)
acc_trained[pass_ <= 0] = 0
print('Trained mask: %d pixels transmitting, passing %.3f %% of the photons: %.1f %%' % (
    np.count_nonzero(w > 0), 100 * pass_.mean(), 100 * acc_trained.mean()))

# %% Save per-image accuracies
write_table(os.path.join(res, 'masked_camera_images.csv'), [
    ('mnist_index', test.mnist_index), ('label', y), ('purity_mask', acc_purity), ('trained_mask', acc_trained)])
