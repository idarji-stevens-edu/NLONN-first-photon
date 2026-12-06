"""The ideal NLONN: kernels drawn from the HG modes of order <= k, ideal rendering, coherent conversion
(Sec. IV B, Sec. V, Figs. 4, 5, 9b). One kernel per class, trained on 1000 digits per class.
Port of code/ideal_nlonn.m; writes ../results_python/."""
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from crystal_kernels import crystal_kernels  # noqa: E402
from first_click_prob import first_click_prob  # noqa: E402
from lit_pixel_basis import lit_pixel_basis, pixel_map, signal_illumination  # noqa: E402
from matlab_compat import ismember_pos, load_mat, mat2str, top_eigenvector, write_table  # noqa: E402
from mnist_gray import mnist_subset  # noqa: E402
from model_params import model_params  # noqa: E402
from optimise_race_kernels import optimise_race_kernels  # noqa: E402

res = os.path.join('..', 'results_python'); os.makedirs(res, exist_ok=True)
mn = load_mat(os.path.join('..', 'data', 'mnist', 'MNIST.mat'))
test = load_mat(os.path.join('..', 'data', 'three_class_order3', 'test.mat'))
p = model_params()

# %% Mode kernels kappa_mn on the signal modulator plane, Eq. (2)
B, idx = crystal_kernels(p)
print('%d HG modes (m, n <= %d)' % (idx.shape[0], idx.max()))

# %% Signal states in a basis of the digit's pixel blocks (Eq. 1 on the model grid)
map_ = pixel_map(p)                                  # MNIST pixel at each grid point (0 outside)
g = signal_illumination(p)                           # signal illumination

for task in (1, 2):
    if task == 1:
        classes = np.array([2., 4., 7.]); ks = list(range(11))
    else:
        classes = np.arange(10.); ks = [2]
    Xtr, ytr, itr = mnist_subset(mn.training, classes, 1000)
    Xte, yte, ite = mnist_subset(mn.test, classes, np.inf)

    # block basis: each lit MNIST pixel, plus the rest of the beam; HG00 at full efficiency, others at their ratio
    K, w, blk, st = lit_pixel_basis(np.any(Xte > 0, axis=1) | np.any(Xtr > 0, axis=1), map_, g, B)
    Atr = st(Xtr); Ate = st(Xte)

    acc = np.zeros(len(ks)); click = np.zeros(len(ks)); n_modes = np.zeros(len(ks), dtype=int)
    for t, k in enumerate(ks):
        c = np.flatnonzero(idx.sum(axis=1) <= k); n_modes[t] = c.size
        Gtr = K[:, c].conj().T @ Atr; Gte = K[:, c].conj().T @ Ate   # projections g(x) onto the modes
        if c.size == 1:                                               # one mode: every kernel is HG00
            acc[t] = 1 / classes.size; click[t] = np.mean(np.abs(Gte) ** 2); continue
        V0 = np.column_stack([top_eigenvector(Gtr[:, ytr == cj] @ Gtr[:, ytr == cj].conj().T) for cj in classes])
        V, history = optimise_race_kernels(Gtr, ytr, V0, 1500)        # start: each class's top mode
        Pt = np.abs(V.conj().T @ Gte) ** 2; click[t] = np.mean(Pt.sum(axis=0))
        pc = first_click_prob(Pt, yte, classes); acc[t] = pc.mean()
        print('Classes %s, order <= %2d (%2d modes): %.1f %% on %d test images, %.3f %% of photons converted' % (
            mat2str(classes), k, n_modes[t], 100 * acc[t], yte.size, 100 * click[t]))
        if task == 1 and k == 3:
            pos = ismember_pos(test.mnist_index.astype(int) - 1, ite)
            print('   on the 450 test images of the experiment: %.1f %%' % (100 * pc[pos].mean()))
            write_table(os.path.join(res, 'ideal_nlonn_training.csv'), [
                ('step', np.arange(history.size)), ('training_accuracy', history)])
    if task == 1:
        write_table(os.path.join(res, 'ideal_nlonn_orders.csv'), [
            ('max_order', ks), ('n_modes', n_modes), ('accuracy', 100 * acc), ('click_fraction', click)])
