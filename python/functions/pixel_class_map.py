import numpy as np

from camera_distributions import camera_distributions
from digit_fields import digit_fields


def pixel_class_map(X, idx, label, mask, geo, kind, classes):
    """PIXEL_CLASS_MAP  Equal-prior MAP class of each camera pixel, from the images X[:, :, idx].
    label: labels of X; S: pixels x classes, summed photon probability per class."""
    classes = np.asarray(classes)
    S = np.zeros((geo.N ** 2, classes.size))
    for s in range(0, len(idx), 1000):
        i = idx[s:s + 1000]
        P = camera_distributions(digit_fields(X[:, :, i], geo), mask, geo, kind)
        for q in range(classes.size):
            S[:, q] += P[:, label[i] == classes[q]].sum(axis=1)
    n = np.array([np.count_nonzero(label[idx] == c) for c in classes])
    return classes[np.argmax(S / n, axis=1)], S
