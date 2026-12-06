"""NLONN against the amplitude-encoding lookup and the Fourier-plane phase layer, paired on the 450 test images
Per-image NLONN accuracy (single shot: the recorded class is right; repeated trials: trial accuracy) minus the
comparator's, mean +- 1 standard error over the 450 images, as comparison_margins.py.
Amplitude-encoding lookup as amplitude_map_baseline.py: a pixel's class has the largest mean photon probability over
all training images of digits 2, 4, 7 (equal priors, ties to the first class), or the largest summed probability over
the 450 test images themselves (test-set fit). Fourier-plane phase layer: per-image results of
fourier_plane_phase_layer.py (run it and three_class_order3.py first).
Port of code/full_training_margins.m; writes ../results_python/full_training/margins.csv."""
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from matlab_compat import load_mat, read_table, std, write_table  # noqa: E402

out = os.path.join('..', 'results_python', 'full_training'); os.makedirs(out, exist_ok=True)
res = os.path.join('..', 'results_python')
nl = read_table(os.path.join(res, 'three_class_order3_images.csv'))
fp = read_table(os.path.join(res, 'fourier_plane_layer_images.csv'))
assert np.array_equal(nl.mnist_index, fp.mnist_index), 'different test images'

mn = load_mat(os.path.join('..', 'data', 'mnist', 'MNIST.mat'))
test = load_mat(os.path.join('..', 'data', 'three_class_order3', 'test.mat'))
classes = test.classes.ravel()
Xtr = mn.training.images.reshape(784, -1, order='F'); ytr = mn.training.labels.ravel()
Xte = mn.test.images.reshape(784, -1, order='F'); yte = mn.test.labels.ravel()
k_tr = np.isin(ytr, classes)
Wtr = Xtr[:, k_tr] / Xtr[:, k_tr].sum(axis=0); y3 = ytr[k_tr]          # each image's photon distribution over pixels
i450 = nl.mnist_index.astype(int) - 1
W450 = Xte[:, i450] / Xte[:, i450].sum(axis=0); y450 = yte[i450]
assert np.array_equal(y450, nl.label), 'labels disagree with MNIST'
score = lambda d: np.sum(W450 * (d[:, None] == y450[None, :]), axis=0)   # noqa: E731  per-image probability correct

m = np.column_stack([Wtr[:, y3 == c].mean(axis=1) for c in classes])
map_all = score(classes[np.argmax(m, axis=1)])                     # trained on all training images
map_fit = score(classes[np.argmax(W450 @ (y450[:, None] == classes[None, :]).astype(float), axis=1)])   # fitted on the 450

single = (nl.single_shot_class == nl.label).astype(float)
trials = nl.trial_accuracy
se = lambda v: std(v) / np.sqrt(v.size)   # noqa: E731
names = ['amplitude_map_all_training', 'amplitude_map_fit_450', 'fourier_plane_layer']
cols = np.zeros((3, 5))
for k, c in enumerate([map_all, map_fit, fp.fourier_plane_layer]):
    cols[k] = 100 * np.array([c.mean(), np.mean(single - c), se(single - c), np.mean(trials - c), se(trials - c)])
    print('%-27s %6.2f %% | NLONN - line: single shot %+5.1f +- %.1f pp, trials %+5.1f +- %.1f pp' % (names[k], *cols[k]))
write_table(os.path.join(out, 'margins.csv'), [('line', names)] + [
    (nm, cols[:, j]) for j, nm in enumerate(['accuracy', 'single_shot_margin', 'single_shot_se', 'trials_margin', 'trials_se'])])
