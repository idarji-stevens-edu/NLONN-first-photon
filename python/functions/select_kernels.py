import numpy as np

from choose_kernels import choose_kernels
from first_click_prob import first_click_prob
from matlab_compat import std


def select_kernels(rate, label, classes):
    """SELECT_KERNELS  Choose one kernel per class and estimate its accuracy by nested 5-fold CV.
    rate[m, i]: measured rate of library mask m on training digit i
    The choice is repeated inside each training fold and scored on the held-out fold."""
    n_folds = 5
    fold = np.zeros(len(label))
    for c in classes:
        k = np.flatnonzero(label == c); fold[k] = np.arange(k.size) % n_folds + 1   # class-balanced folds
    p_cv = np.full(len(label), np.nan)
    for f in range(1, n_folds + 1):
        tr = fold != f; te = fold == f
        s = choose_kernels(rate[:, tr], label[tr], classes)
        p_cv[te] = first_click_prob(rate[np.ix_(s, te)], label[te], classes)
    idx = choose_kernels(rate, label, classes)
    acc_train = np.mean(first_click_prob(rate[idx, :], label, classes))
    return idx, acc_train, np.mean(p_cv), std(p_cv) / np.sqrt(p_cv.size)
