import numpy as np

from crystal_kernels import crystal_kernels
from lit_pixel_basis import lit_pixel_basis, pixel_map, signal_illumination
from matlab_compat import ismember_pos, top_eigenvector
from mnist_gray import mnist_subset
from model_params import model_params
from optimise_race_kernels import optimise_race_kernels


def ideal_kernel_probs(mn, classes, mnist_index, max_order, n_train=1000):
    """IDEAL_KERNEL_PROBS  Kernel probabilities of the ideal NLONN (as ideal_nlonn.m, one mode set).
    One kernel per class, trained on n_train digits per class (inf: all) within the HG modes of order
    <= max_order. P_test: kernels x images for the test digits mnist_index (1-based); P_train: the same for the
    training digits (labels y_train). Columns are normalized: the share of detected photons per kernel."""
    p = model_params()
    B, idx = crystal_kernels(p)
    map_ = pixel_map(p); g = signal_illumination(p)
    Xtr, y_train, _ = mnist_subset(mn.training, classes, n_train)
    Xte, _, ite = mnist_subset(mn.test, classes, np.inf)
    K, _, _, st = lit_pixel_basis(np.any(Xte > 0, axis=1) | np.any(Xtr > 0, axis=1), map_, g, B)
    c = np.flatnonzero(idx.sum(axis=1) <= max_order)
    Gtr = K[:, c].conj().T @ st(Xtr); Gte = K[:, c].conj().T @ st(Xte)
    V0 = np.column_stack([top_eigenvector(Gtr[:, y_train == cj] @ Gtr[:, y_train == cj].conj().T) for cj in classes])
    V = optimise_race_kernels(Gtr, y_train, V0, 1500)[0]
    pos = ismember_pos(np.asarray(mnist_index).astype(int) - 1, ite)
    P_test = np.abs(V.conj().T @ Gte[:, pos]) ** 2; P_test = P_test / P_test.sum(axis=0)
    P_train = np.abs(V.conj().T @ Gtr) ** 2; P_train = P_train / P_train.sum(axis=0)
    return P_test, P_train, y_train
