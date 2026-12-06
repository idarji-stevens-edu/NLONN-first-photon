"""Diagnose the two-photon dip of the ideal NLONN with 150-digit kernels
Exact expected accuracies (no sampling) for k = 1, 2 using class shares S from (a) the 150 training
digits and (b) the 450 test images themselves (oracle), plus the share of exact ties at k = 2, and the same
two-photon accuracies split by kernel pair. Port of code/nlonn_split_two_photon_check.m (prints only)."""
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from class_indices import class_indices  # noqa: E402
from crystal_kernels import crystal_kernels  # noqa: E402
from fit_race_kernels import fit_race_kernels  # noqa: E402
from lit_pixel_basis import lit_pixel_basis, pixel_map, signal_illumination  # noqa: E402
from matlab_compat import ismember_pos, load_mat  # noqa: E402
from mnist_gray import mnist_gray  # noqa: E402
from model_params import model_params  # noqa: E402

mn = load_mat(os.path.join('..', 'data', 'mnist', 'MNIST.mat'))
test = load_mat(os.path.join('..', 'data', 'three_class_order3', 'test.mat'))
lib = load_mat(os.path.join('..', 'data', 'three_class_order3', 'library.mat'))
tom = load_mat(os.path.join('..', 'data', 'three_class_order3', 'tomography.mat'))
classes = test.classes.ravel()
ytr = mn.training.labels.ravel(); yte = mn.test.labels.ravel()
idx = test.mnist_index.astype(int) - 1; label = test.label.ravel()
itr = np.unique(np.concatenate([tom.mnist_index, lib.mnist_index]).astype(int) - 1)
ite = class_indices(yte, classes, np.inf)
pm = model_params(); B, midx = crystal_kernels(pm)
map_ = pixel_map(pm); g = signal_illumination(pm)
Xtr, ytr3 = mnist_gray(mn.training, itr)
Xte = mnist_gray(mn.test, ite)[0]
pos = ismember_pos(idx, ite)
K, _, _, st = lit_pixel_basis(np.any(Xte > 0, axis=1) | np.any(Xtr > 0, axis=1), map_, g, B)
c = np.flatnonzero(midx.sum(axis=1) <= 3)
Gtr = K[:, c].conj().T @ st(Xtr); Gte = K[:, c].conj().T @ st(Xte[:, pos])
V = fit_race_kernels(Gtr, ytr3, classes)[0]
Ptr = np.abs(V.conj().T @ Gtr) ** 2; Ptr = Ptr / Ptr.sum(axis=0)
Pte = np.abs(V.conj().T @ Gte) ** 2; Pte = Pte / Pte.sum(axis=0)
shares = lambda P, y: np.column_stack([P[:, y == cc].mean(axis=1) for cc in classes])   # noqa: E731
row = ismember_pos(label, classes); n = label.size
for name, S in [('150 training digits', shares(Ptr, ytr3)), ('450 test images (oracle)', shares(Pte, label))]:
    L = np.log(S)
    a1 = 0; a2 = 0; ties = 0
    for i in range(n):
        p = Pte[:, i]
        for j1 in range(3):
            a1 += p[j1] * (np.argmax(L[j1]) == row[i])
            for j2 in range(3):
                l = L[j1] + L[j2]; m = l.max(); d = np.argmax(l)
                ties += p[j1] * p[j2] * (np.sum(np.abs(l - m) < 1e-12) > 1)
                a2 += p[j1] * p[j2] * (d == row[i])
    print('Shares from %s: k=1 %.2f %% | k=2 %.2f %% | exact ties at k=2 %.2f %%' % (name, 100 * a1 / n, 100 * a2 / n, 100 * ties / n))
    print('   class shares S (rows: kernel naming 2, 4, 7; columns: class 2, 4, 7):'); print(np.round(S, 3))

# %% Two photons by kernel pair (exact, test-image probabilities)
Str = shares(Ptr, ytr3); Ste = shares(Pte, label)
same = np.sum(Pte ** 2 * (np.arange(3)[:, None] == row[None, :])) / n   # both photons from the kernel naming the true class
print('Same-kernel pairs give %.2f %% correct' % (100 * same))
coin = 0; bayes = np.zeros(2)
for p1, p2 in [(0, 1), (0, 2), (1, 2)]:
    w = 2 * Pte[p1] * Pte[p2]                        # probability of this mixed pair, per image
    inpair = np.isin(row, [p1, p2])
    coin += np.sum(w * inpair) / 2 / n               # coin flip between the two named classes
    d1 = np.argmax(np.log(Str[p1]) + np.log(Str[p2])); d2 = np.argmax(np.log(Ste[p1]) + np.log(Ste[p2]))
    bayes += np.array([np.sum(w * (row == d1)), np.sum(w * (row == d2))]) / n
    print('Pair (%d, %d): %.1f %% of pairs | true class %d %.1f %%, %d %.1f %%, other %.1f %% | decision %d (training shares), %d (test shares)' % (
        classes[p1], classes[p2], 100 * w.sum() / n, classes[p1], 100 * np.sum(w * (row == p1)) / n,
        classes[p2], 100 * np.sum(w * (row == p2)) / n, 100 * np.sum(w * ~inpair) / n, classes[d1], classes[d2]))
print('Two photons, coin flip on mixed pairs: %.2f %% | Bayes, training shares %.2f %%, test shares %.2f %%' % (
    100 * (same + coin), 100 * (same + bayes[0]), 100 * (same + bayes[1])))
