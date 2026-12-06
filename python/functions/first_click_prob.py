import numpy as np


def first_click_prob(rate, label, classes):
    """FIRST_CLICK_PROB  Probability that the first click names the true class, Eq. (5).
    rate[j, i]: rate of kernel j (naming classes[j]) on image i; equal dwells."""
    rate = np.maximum(rate, 0)
    P = rate / np.maximum(rate.sum(axis=0), np.finfo(float).tiny)
    row = np.argmax(np.asarray(label).ravel()[:, None] == np.asarray(classes).ravel()[None, :], axis=1)
    return P[row, np.arange(row.size)]
