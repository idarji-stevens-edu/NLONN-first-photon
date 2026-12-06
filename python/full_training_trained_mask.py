"""Trained absorbing mask fitted on all training images
As the trained-mask part of masked_cameras.py (masked_camera_trained unchanged), with all 18,065
training images of digits 2, 4, 7 instead of 3,000 per class; scored on the 450 and all 3,042 test images.
Needs about 5 GB of memory. Port of code/full_training_trained_mask.m; writes ../results_python/full_training/trained_mask_all.csv."""
import os
import sys
import time

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from class_indices import class_indices  # noqa: E402
from fourier_camera import fourier_camera  # noqa: E402
from masked_camera_trained import masked_camera_trained  # noqa: E402
from matlab_compat import ismember_pos, load_mat, write_table  # noqa: E402
from signal_geometry import signal_geometry  # noqa: E402

out = os.path.join('..', 'results_python', 'full_training'); os.makedirs(out, exist_ok=True)
t0 = time.time()
mn = load_mat(os.path.join('..', 'data', 'mnist', 'MNIST.mat'))
test = load_mat(os.path.join('..', 'data', 'three_class_order3', 'test.mat'))
classes = test.classes.ravel()
ytr = mn.training.labels.ravel(); yte = mn.test.labels.ravel()
idx = test.mnist_index.astype(int) - 1
geo = signal_geometry()
iall = class_indices(ytr, classes, np.inf); ite = class_indices(yte, classes, np.inf)
pos = ismember_pos(idx, ite); assert iall.size == 18065 and np.all(pos >= 0)

Ztr = fourier_camera(mn.training.images, iall, geo); y_tr = ytr[iall]
Zte = fourier_camera(mn.test.images, ite, geo).astype(float); y_te = yte[ite]
del mn
w, d = masked_camera_trained(Ztr, y_tr)
del Ztr
d[np.isnan(d)] = -1
pass_ = np.sum(w[:, None] * Zte, axis=0)
acc = np.sum(w[:, None] * Zte * (d[:, None] == y_te[None, :]), axis=0) / np.maximum(pass_, np.finfo(float).tiny); acc[pass_ <= 0] = 0
print('Trained mask, all %d training images: %d pixels transmitting | 450 test %.2f %% at %.4f %% passing | all %d test %.2f %% at %.4f %% passing' % (
    iall.size, np.count_nonzero(w > 0), 100 * acc[pos].mean(), 100 * pass_[pos].mean(), ite.size, 100 * acc.mean(), 100 * pass_.mean()))
write_table(os.path.join(out, 'trained_mask_all.csv'), [
    ('line', ['trained_mask']), ('accuracy_450', [100 * acc[pos].mean()]), ('accuracy_all', [100 * acc.mean()]),
    ('passing_450', [100 * pass_[pos].mean()]), ('passing_all', [100 * pass_.mean()]), ('n_pixels', [np.count_nonzero(w > 0)])])
print('Done in %.1f min' % ((time.time() - t0) / 60))
