"""Ten-class comparisons trained on all training images
Scored on the 250 test images measured with the ten-class NLONN (data/ten_class_order2/test.mat) and on
all 10,000 MNIST test images:
  (1) ideal six-mode NLONN (HG modes of order <= 2), as ideal_nlonn.py task 2, with the training set varied:
      1,000 per class (check against ideal_nlonn.py), all 60,000 training images, and the NLONN's own
      ten-class training digits (tomography and library sets);
  (2) lens + Fourier-plane camera, equal-prior pixel rule from all training images
      and from the NLONN's ten-class training digits;
  (3) amplitude-encoded MAP lookup of Fischbacher & Sbaiz (photon at pixel k with probability b_k / sum b),
      equal-prior class-mean rule, ties to the first class, with the same training sets.
Training images are processed in batches. Port of code/full_training_ten_class.m;
writes ../results_python/full_training/ten_class_all.csv."""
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
from pixel_class_map import pixel_class_map  # noqa: E402
from score_images import score_images  # noqa: E402
from signal_geometry import signal_geometry  # noqa: E402

out = os.path.join('..', 'results_python', 'full_training'); os.makedirs(out, exist_ok=True)
t0 = time.time()
mn = load_mat(os.path.join('..', 'data', 'mnist', 'MNIST.mat'))
folder = os.path.join('..', 'data', 'ten_class_order2')
test = load_mat(os.path.join(folder, 'test.mat')); tom = load_mat(os.path.join(folder, 'tomography.mat'))
lib = load_mat(os.path.join(folder, 'library.mat'))
classes = np.arange(10.)
ytr = mn.training.labels.ravel(); yte = mn.test.labels.ravel()
idx = test.mnist_index.astype(int) - 1; label = test.label.ravel()
assert np.array_equal(yte[idx], label)
iall = class_indices(ytr, classes, np.inf); i1000 = class_indices(ytr, classes, 1000)
inl = np.unique(np.concatenate([tom.mnist_index, lib.mnist_index]).astype(int) - 1)
ite = class_indices(yte, classes, np.inf); pos = ismember_pos(idx, ite); assert np.all(pos >= 0)
print('%d test images measured; NLONN ten-class training digits: %d unique; all training images: %d' % (idx.size, inl.size, iall.size))
res = []
se = lambda a: 100 * std(a) / np.sqrt(a.size)   # noqa: E731

# %% (1) Ideal six-mode NLONN
pm = model_params()
B, midx = crystal_kernels(pm)
map_ = pixel_map(pm); g = signal_illumination(pm)
c = np.flatnonzero(midx.sum(axis=1) <= 2); assert c.size == 6
Xte = mnist_gray(mn.test, ite)[0]
sets = [('1000 per class', i1000), ('all training images', iall), ('NLONN ten-class training digits', inl)]
for name, ii in sets:
    # lit-pixel basis as ideal_nlonn.py (pixels lit in this training set or the test set)
    lit = np.any(Xte > 0, axis=1)
    for s in range(0, ii.size, 5000):
        lit |= np.any(mnist_gray(mn.training, ii[s:s + 5000])[0] > 0, axis=1)
    K, _, _, st = lit_pixel_basis(lit, map_, g, B); Kc = K[:, c].conj().T
    Gtr = np.zeros((c.size, ii.size), dtype=complex)
    for s in range(0, ii.size, 5000):
        Gtr[:, s:s + 5000] = Kc @ st(mnist_gray(mn.training, ii[s:s + 5000])[0])
    Gte = Kc @ st(Xte); y_tr = ytr[ii]
    V = fit_race_kernels(Gtr, y_tr, classes)[0]
    pc = first_click_prob(np.abs(V.conj().T @ Gte) ** 2, yte[ite], classes)
    acc_tr = np.mean(first_click_prob(np.abs(V.conj().T @ Gtr) ** 2, y_tr, classes))
    print('Ideal six-mode NLONN, trained on %s (%d): training %.2f %% | 250 test %.2f +- %.2f %% | all %d test %.2f %%' % (
        name, ii.size, 100 * acc_tr, 100 * pc[pos].mean(), se(pc[pos]), ite.size, 100 * pc.mean()), flush=True)
    res.append(('ideal_nlonn_six_mode', name, ii.size, 100 * pc[pos].mean(), se(pc[pos]), 100 * pc.mean()))

# %% (2) Lens + Fourier-plane camera, rule from all training images
geo = signal_geometry(); zG = np.zeros((geo.G, geo.G))
for name, ii in sets[1:]:
    d = pixel_class_map(mn.training.images, ii, ytr, zG, geo, 'lens', classes)[0]
    a = score_images(mn.test.images, ite, yte[ite], zG, d, geo, 'lens')
    print('Lens + camera, rule from %s: 250 test %.2f +- %.2f %% | all test %.2f %%' % (name, 100 * a[pos].mean(), se(a[pos]), 100 * a.mean()), flush=True)
    res.append(('lens', name, ii.size, 100 * a[pos].mean(), se(a[pos]), 100 * a.mean()))

# %% (3) Amplitude-encoded MAP lookup (Fischbacher & Sbaiz)
W = lambda Xq: Xq / Xq.sum(axis=0)              # noqa: E731  photon distribution of each image
Pte = W(Xte); y_te = yte[ite]
for name, ii in sets:
    M = np.zeros((784, classes.size)); n = np.zeros(classes.size)
    for s in range(0, ii.size, 5000):
        r = ii[s:s + 5000]; Pr = W(mnist_gray(mn.training, r)[0])
        for j in range(classes.size):
            M[:, j] += Pr[:, ytr[r] == classes[j]].sum(axis=1); n[j] += np.count_nonzero(ytr[r] == classes[j])
    k = np.argmax(M / n, axis=1)                  # equal priors; ties to the first class
    A = np.sum(Pte * (classes[k][:, None] == y_te[None, :]), axis=0)
    print('Amplitude MAP lookup, trained on %s: 250 test %.2f +- %.2f %% | all test %.2f %%' % (name, 100 * A[pos].mean(), se(A[pos]), 100 * A.mean()))
    res.append(('amplitude_map', name, ii.size, 100 * A[pos].mean(), se(A[pos]), 100 * A.mean()))

write_table(os.path.join(out, 'ten_class_all.csv'), [
    (nm, [r[j] for r in res]) for j, nm in enumerate(['model', 'training_set', 'n_train', 'accuracy_250', 'se_250', 'accuracy_all'])])
print('Done in %.1f min' % ((time.time() - t0) / 60))
