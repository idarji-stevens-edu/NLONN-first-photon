"""Ideal NLONN trained on all training images of digits 2, 4, 7
(1) Orders 0-10, scored on the 450 test images and on all 3,042 test images of the three digits
    (Fig. 5.10), with the order-3 training history (Fig. 5.9).
(2) Photon-number curves of the order-3 model on the 450 (Fig. 5.5) and on all 3,042 (Appendix C),
    sampled as in photon_number.py (seed 7, 2,000 repeats per image), with exact values at 1 and 2 photons.
Port of code/full_training_ideal.m; writes ../results_python/full_training/."""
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

out = os.path.join('..', 'results_python', 'full_training'); os.makedirs(out, exist_ok=True)
t0 = time.time()
mn = load_mat(os.path.join('..', 'data', 'mnist', 'MNIST.mat'))
test = load_mat(os.path.join('..', 'data', 'three_class_order3', 'test.mat'))
classes = test.classes.ravel()
ytr = mn.training.labels.ravel(); yte = mn.test.labels.ravel()
idx = test.mnist_index.astype(int) - 1; label = test.label.ravel()
ite = class_indices(yte, classes, np.inf); iall = class_indices(ytr, classes, np.inf)
assert iall.size == 18065 and ite.size == 3042

pm = model_params()
B, midx = crystal_kernels(pm)
map_ = pixel_map(pm); g = signal_illumination(pm)
Xte, yte3 = mnist_gray(mn.test, ite)
pos = ismember_pos(idx, ite); assert np.all(pos >= 0) and np.array_equal(yte3[pos], label)

# %% (1) Orders 0-10
Xtr, ytr3 = mnist_gray(mn.training, iall)
K, _, _, st = lit_pixel_basis(np.any(Xte > 0, axis=1) | np.any(Xtr > 0, axis=1), map_, g, B)
Atr = st(Xtr); Ate = st(Xte)
ks = list(range(11)); z = np.zeros(len(ks))
n_modes = z.copy(); acc450 = z.copy(); accall = z.copy(); acctr = z.copy(); click450 = z.copy(); clickall = z.copy()
for t, k in enumerate(ks):
    c = np.flatnonzero(midx.sum(axis=1) <= k); n_modes[t] = c.size
    Gtr = K[:, c].conj().T @ Atr; Gte = K[:, c].conj().T @ Ate
    if c.size == 1:
        acc450[t] = accall[t] = acctr[t] = 1 / 3
        clickall[t] = np.mean(np.abs(Gte) ** 2); click450[t] = np.mean(np.abs(Gte[:, pos]) ** 2); continue
    V, hist = fit_race_kernels(Gtr, ytr3, classes)
    Pt = np.abs(V.conj().T @ Gte) ** 2; pc = first_click_prob(Pt, yte3, classes)
    acctr[t] = np.mean(first_click_prob(np.abs(V.conj().T @ Gtr) ** 2, ytr3, classes))
    acc450[t] = pc[pos].mean(); accall[t] = pc.mean()
    click450[t] = np.mean(Pt[:, pos].sum(axis=0)); clickall[t] = np.mean(Pt.sum(axis=0))
    print('All training, order <= %2d (%2d modes): training %.2f %% | 450 test %.2f %% | all %d test %.2f %% | click %.4f %% (450), %.4f %% (all)' % (
        k, n_modes[t], 100 * acctr[t], 100 * acc450[t], yte3.size, 100 * accall[t], 100 * click450[t], 100 * clickall[t]), flush=True)
    if k == 3:
        write_table(os.path.join(out, 'ideal_nlonn_training_all.csv'), [('step', np.arange(hist.size)), ('training_accuracy', hist)])
        P_all = Pt / Pt.sum(axis=0)
        P_train = np.abs(V.conj().T @ Gtr) ** 2; P_train = P_train / P_train.sum(axis=0)
write_table(os.path.join(out, 'ideal_nlonn_orders_all.csv'), [
    ('max_order', ks), ('n_modes', n_modes), ('train_acc', 100 * acctr), ('accuracy_450', 100 * acc450),
    ('accuracy_all', 100 * accall), ('click_450', click450), ('click_all', clickall)])

# %% (2) Photon-number curves of the order-3 model
pk = [1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 70, 100]; n_rep = 2000
S = np.column_stack([P_train[:, ytr3 == c].mean(axis=1) for c in classes])
logS = np.log(S)
print('Class shares S (rows: kernel naming 2, 4, 7; columns: class 2, 4, 7), all training images:'); print(np.round(S, 3))
sets = [('450', pos, label), ('all', np.arange(ite.size), yte3)]
curves = np.zeros((len(pk), 4))
for q, (name, cols, lab) in enumerate(sets):
    P = P_all[:, cols]; row = ismember_pos(lab, classes); n = lab.size
    # exact values at 1 and 2 photons
    a1 = 0; a2 = 0
    for i in range(n):
        p = P[:, i]
        for j1 in range(3):
            a1 += p[j1] * (np.argmax(logS[j1]) == row[i])
            for j2 in range(3):
                a2 += p[j1] * p[j2] * (np.argmax(logS[j1] + logS[j2]) == row[i])
    rs = RandStream(7); acc = np.zeros((n, len(pk)))
    for i in range(n):
        cdf = np.cumsum(P[:, i]); cdf = cdf / cdf[-1]
        o = discretize(rs.rand(max(pk), n_rep), np.concatenate([[0], cdf])) - 1
        for m, k in enumerate(pk):
            L = np.stack([logS[o[:k], j].sum(axis=0) for j in range(3)], axis=1)
            acc[i, m] = np.mean(np.argmax(L, axis=1) == row[i])
    curves[:, 2 * q] = 100 * acc.mean(axis=0); curves[:, 2 * q + 1] = 100 * std(acc, axis=0) / np.sqrt(n)
    print('Photon curve on %s test images: exact k=1 %.2f %%, k=2 %.2f %% | sampled %s' % (
        name, 100 * a1 / n, 100 * a2 / n, '[' + ' '.join('%g' % v for v in np.round(10 * curves[:, 2 * q]) / 10) + ']'), flush=True)
M = read_table(os.path.join('..', 'results_python', 'photon_number.csv'))
assert np.array_equal(M.photons, pk)
write_table(os.path.join(out, 'photon_number_all.csv'), [
    ('photons', pk), ('nlonn', M.nlonn), ('nlonn_err', M.nlonn_err), ('ideal_nlonn', curves[:, 0]), ('ideal_nlonn_err', curves[:, 1]),
    ('ideal_nlonn_all', curves[:, 2]), ('ideal_nlonn_all_err', curves[:, 3])])
print('Done in %.1f min' % ((time.time() - t0) / 60))
