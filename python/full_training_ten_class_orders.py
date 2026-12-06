"""Ideal NLONN on ten classes versus mode order, trained on all 60,000 training images
As full_training_ideal.py part (1), for all ten MNIST classes: one kernel per class, HG modes of order <= k
(k = 0-10, 1-66 modes), 1,500 iterations. Scored on the 250 test images measured with the ten-class NLONN
(data/ten_class_order2/test.mat) and on all 10,000 MNIST test images. Order 2 (six modes) is the basis of the
ten-class measurement and reproduces the ideal six-mode row of full_training_ten_class.py.
Port of code/full_training_ten_class_orders.m; writes ../results_python/full_training/ideal_nlonn_ten_class_orders_all.csv."""
import os
import sys
import time

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from class_indices import class_indices  # noqa: E402
from crystal_kernels import crystal_kernels  # noqa: E402
from first_click_prob import first_click_prob  # noqa: E402
from fit_race_kernels import fit_race_kernels  # noqa: E402
from lit_pixel_basis import lit_pixel_basis, pixel_map, signal_illumination  # noqa: E402
from matlab_compat import ismember_pos, load_mat, std, write_table  # noqa: E402
from mnist_gray import mnist_gray  # noqa: E402
from model_params import model_params  # noqa: E402

out = os.path.join('..', 'results_python', 'full_training'); os.makedirs(out, exist_ok=True)
t0 = time.time()
mn = load_mat(os.path.join('..', 'data', 'mnist', 'MNIST.mat'))
test = load_mat(os.path.join('..', 'data', 'ten_class_order2', 'test.mat'))
classes = np.arange(10.)
ytr = mn.training.labels.ravel(); yte = mn.test.labels.ravel()
idx = test.mnist_index.astype(int) - 1; label = test.label.ravel()
assert np.array_equal(yte[idx], label)
iall = class_indices(ytr, classes, np.inf); ite = class_indices(yte, classes, np.inf)
assert iall.size == 60000 and ite.size == 10000
pos = ismember_pos(idx, ite); assert np.all(pos >= 0)
se = lambda a: 100 * std(a) / np.sqrt(a.size)   # noqa: E731

pm = model_params()
B, midx = crystal_kernels(pm)
map_ = pixel_map(pm); g = signal_illumination(pm)
Xte, y_te = mnist_gray(mn.test, ite)
Xtr, y_tr = mnist_gray(mn.training, iall)
# lit-pixel basis as ideal_nlonn.py (pixels lit in the training or test images)
K, _, _, st = lit_pixel_basis(np.any(Xte > 0, axis=1) | np.any(Xtr > 0, axis=1), map_, g, B)
Ate = st(Xte); del Xte
Gall = np.zeros((K.shape[1], iall.size), dtype=complex)        # projections onto all modes, in batches
for b in range(0, iall.size, 5000):
    Gall[:, b:b + 5000] = K.conj().T @ st(Xtr[:, b:b + 5000])
del Xtr

ks = list(range(11)); z = np.zeros(len(ks))
n_modes = z.copy(); acc250 = z.copy(); se250 = z.copy(); accall = z.copy(); acctr = z.copy(); click250 = z.copy(); clickall = z.copy()
for t, k in enumerate(ks):
    c = np.flatnonzero(midx.sum(axis=1) <= k); n_modes[t] = c.size
    Gtr = Gall[c, :]; Gte = K[:, c].conj().T @ Ate
    if c.size == 1:
        acc250[t] = accall[t] = acctr[t] = 1 / 10
        click250[t] = np.mean(np.abs(Gte[:, pos]) ** 2); clickall[t] = np.mean(np.abs(Gte) ** 2); continue
    V = fit_race_kernels(Gtr, y_tr, classes)[0]
    Pt = np.abs(V.conj().T @ Gte) ** 2; pc = first_click_prob(Pt, y_te, classes)
    acctr[t] = np.mean(first_click_prob(np.abs(V.conj().T @ Gtr) ** 2, y_tr, classes))
    acc250[t] = pc[pos].mean(); se250[t] = se(pc[pos]) / 100; accall[t] = pc.mean()
    click250[t] = np.mean(Pt[:, pos].sum(axis=0)); clickall[t] = np.mean(Pt.sum(axis=0))
    print('Ten classes, all training, order <= %2d (%2d modes): training %.2f %% | 250 test %.2f +- %.2f %% | all 10000 test %.2f %% | click %.4f %% (250), %.4f %% (all) | %.1f min' % (
        k, n_modes[t], 100 * acctr[t], 100 * acc250[t], 100 * se250[t], 100 * accall[t], 100 * click250[t], 100 * clickall[t],
        (time.time() - t0) / 60), flush=True)
write_table(os.path.join(out, 'ideal_nlonn_ten_class_orders_all.csv'), [
    ('max_order', ks), ('n_modes', n_modes), ('train_acc', 100 * acctr), ('accuracy_250', 100 * acc250), ('se_250', 100 * se250),
    ('accuracy_all', 100 * accall), ('click_250', click250), ('click_all', clickall)])
print('Done in %.1f min' % ((time.time() - t0) / 60))
