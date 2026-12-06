"""Ideal NLONN on the NLONN's own split
Ten modes (order <= 3) trained on the 150 NLONN training digits, scored on the 450 test images and on
all 3,042 test images of digits 2, 4, 7, with its photon-number curve on the 450.
Port of code/nlonn_split_ideal.m; writes ../results_python/nlonn_split/."""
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
from matlab_compat import RandStream, discretize, ismember_pos, load_mat, read_table, std, write_table  # noqa: E402
from mnist_gray import mnist_gray  # noqa: E402
from model_params import model_params  # noqa: E402

out = os.path.join('..', 'results_python', 'nlonn_split'); os.makedirs(out, exist_ok=True)
t0 = time.time()
mn = load_mat(os.path.join('..', 'data', 'mnist', 'MNIST.mat'))
test = load_mat(os.path.join('..', 'data', 'three_class_order3', 'test.mat'))
lib = load_mat(os.path.join('..', 'data', 'three_class_order3', 'library.mat'))
tom = load_mat(os.path.join('..', 'data', 'three_class_order3', 'tomography.mat'))
classes = test.classes.ravel()
ytr = mn.training.labels.ravel(); yte = mn.test.labels.ravel()
idx = test.mnist_index.astype(int) - 1; label = test.label.ravel()
itr = np.unique(np.concatenate([tom.mnist_index, lib.mnist_index]).astype(int) - 1)
assert itr.size == 150
ite = class_indices(yte, classes, np.inf)

pm = model_params()
B, midx = crystal_kernels(pm)
map_ = pixel_map(pm); g = signal_illumination(pm)
Xte, yte3 = mnist_gray(mn.test, ite)
pos = ismember_pos(idx, ite); assert np.all(pos >= 0) and np.array_equal(yte3[pos], label)

# %% Ten modes, trained on the 150 NLONN digits
Xtr, ytr3 = mnist_gray(mn.training, itr)
K, _, _, st = lit_pixel_basis(np.any(Xte > 0, axis=1) | np.any(Xtr > 0, axis=1), map_, g, B)
c = np.flatnonzero(midx.sum(axis=1) <= 3)
Gtr = K[:, c].conj().T @ st(Xtr); Gte = K[:, c].conj().T @ st(Xte)
V = fit_race_kernels(Gtr, ytr3, classes)[0]
Pt = np.abs(V.conj().T @ Gte) ** 2; pc = first_click_prob(Pt, yte3, classes)
acctr = np.mean(first_click_prob(np.abs(V.conj().T @ Gtr) ** 2, ytr3, classes))
print('150 digits, order <= 3 (%d modes): training %.2f %% | 450 test %.2f %% | all %d test %.2f %% | click %.4f %% (450)' % (
    c.size, 100 * acctr, 100 * pc[pos].mean(), yte3.size, 100 * pc.mean(), 100 * np.mean(Pt[:, pos].sum(axis=0))))
write_table(os.path.join(out, 'ideal_nlonn_150.csv'), [
    ('n_modes', c.size), ('train_acc', 100 * acctr), ('accuracy_450', 100 * pc[pos].mean()), ('accuracy_all', 100 * pc.mean()),
    ('click_450', np.mean(Pt[:, pos].sum(axis=0))), ('click_all', np.mean(Pt.sum(axis=0)))])
P_test = Pt[:, pos] / Pt[:, pos].sum(axis=0)
P_train = np.abs(V.conj().T @ Gtr) ** 2; P_train = P_train / P_train.sum(axis=0)

# %% Photon-number curve of the ideal NLONN with the 150-digit kernels (as photon_number.py, seed 7)
pk = [1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 70, 100]; n = label.size; n_rep = 2000
rs = RandStream(7)
logS = np.log(np.column_stack([P_train[:, ytr3 == cc].mean(axis=1) for cc in classes]))
acc_id = np.zeros((n, len(pk)))
for i in range(n):
    cdf = np.cumsum(P_test[:, i]); cdf = cdf / cdf[-1]
    o = discretize(rs.rand(max(pk), n_rep), np.concatenate([[0], cdf])) - 1
    for q, k in enumerate(pk):
        L = np.stack([logS[o[:k], j].sum(axis=0) for j in range(classes.size)], axis=1)
        acc_id[i, q] = np.mean(classes[np.argmax(L, axis=1)] == label[i])
M = read_table(os.path.join('..', 'results_python', 'photon_number.csv'))
assert np.array_equal(M.photons, pk)
write_table(os.path.join(out, 'photon_number_150.csv'), [
    ('photons', pk), ('nlonn', M.nlonn), ('nlonn_err', M.nlonn_err), ('ideal_nlonn', 100 * acc_id.mean(axis=0)),
    ('ideal_nlonn_err', 100 * std(acc_id, axis=0) / np.sqrt(n))])
print('Ideal NLONN (150-digit kernels) by photons %s: %s' % (
    '[' + ' '.join(map(str, pk)) + ']', '[' + ' '.join('%g' % v for v in np.round(1000 * acc_id.mean(axis=0)) / 10) + ']'))
print('Done in %.1f min' % ((time.time() - t0) / 60))
