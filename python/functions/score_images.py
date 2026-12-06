import numpy as np

from camera_distributions import camera_distributions
from digit_fields import digit_fields


def score_images(X, idx, y, mask, d, geo, kind):
    """SCORE_IMAGES  Probability that each image's photon lands on a pixel of its own class (map d).
    y: labels of the images X[:, :, idx]."""
    acc = np.zeros(len(idx))
    for s in range(0, len(idx), 1000):
        q = slice(s, min(s + 1000, len(idx)))
        P = camera_distributions(digit_fields(X[:, :, idx[q]], geo), mask, geo, kind)
        acc[q] = np.sum(P * (np.asarray(d).ravel()[:, None] == np.asarray(y)[q][None, :]), axis=0)
    return acc
