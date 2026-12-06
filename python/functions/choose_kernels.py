import numpy as np

from first_click_prob import first_click_prob


def choose_kernels(rate, label, classes):
    """CHOOSE_KERNELS  One mask per class from measured rates (Appendix B, Selection).
    Each class slot starts from the mask with the largest lead for that class; then each slot in
    turn takes the mask that most raises the training accuracy (up to 6 sweeps). Returns 0-based rows."""
    tiny = np.finfo(float).tiny
    rate = np.maximum(rate, 0)
    n_m, n_c = rate.shape[0], len(classes)
    class_mean = np.column_stack([rate[:, label == c].mean(axis=1) for c in classes])
    share = class_mean / np.maximum(class_mean.sum(axis=0), tiny)       # each class's profile over masks
    lead = share / np.maximum(share.sum(axis=1, keepdims=True), tiny)   # a mask's lead for each class
    idx = np.zeros(n_c, dtype=int)
    for c in range(n_c):
        free = np.array([m for m in range(n_m) if m not in idx[:c]])
        idx[c] = free[np.argmax(lead[free, c])]
    best = np.mean(first_click_prob(rate[idx, :], label, classes))
    for sweep in range(6):
        moved = False
        for c in range(n_c):
            for m in np.setdiff1d(np.arange(n_m), idx):
                trial = idx.copy(); trial[c] = m
                a = np.mean(first_click_prob(rate[trial, :], label, classes))
                if a > best + 1e-12:
                    best = a; idx = trial; moved = True
        if not moved:
            break
    return idx
