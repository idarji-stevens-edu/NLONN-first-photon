"""The paper's remaining full-training numbers (Sec. IV B; Appendices A, C)
Numbers of the models trained on all 18,065 training images that the full_training_* scripts do not print:
  (1) the NLONN's margins over the fixed pi filter, paired on the 450 test images, +- 1 standard error, and over
      the two masked cameras (difference of the mean accuracies);
  (2) the best defocus of the fixed-filter scan on the 450 test images;
  (3) the purity of the camera's brightest pixel;
  (4) the ideal NLONN's exact kernel probabilities classified by their 15 nearest training digits.
Reads the CSV files of three_class_order3.py, full_training_cameras.py and full_training_trained_mask.py.
Port of code/paper_margins.m (prints only)."""
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from class_indices import class_indices  # noqa: E402
from first_click_prob import first_click_prob  # noqa: E402
from ideal_kernel_probs import ideal_kernel_probs  # noqa: E402
from matlab_compat import ismember_pos, load_mat, read_table, std  # noqa: E402
from pixel_class_map import pixel_class_map  # noqa: E402
from score_images import score_images  # noqa: E402
from signal_geometry import signal_geometry  # noqa: E402

res = os.path.join('..', 'results_python')
mn = load_mat(os.path.join('..', 'data', 'mnist', 'MNIST.mat'))
test = load_mat(os.path.join('..', 'data', 'three_class_order3', 'test.mat'))
classes = test.classes.ravel()
ytr = mn.training.labels.ravel(); idx = test.mnist_index.ravel().astype(int) - 1; y = test.label.ravel()
iall = class_indices(ytr, classes, np.inf); assert iall.size == 18065
geo = signal_geometry(); N = geo.N

# %% (1) Margins
nl = read_table(os.path.join(res, 'three_class_order3_images.csv'))
assert np.array_equal(nl.mnist_index, test.mnist_index.ravel()), 'different test images'
single = (nl.single_shot_class == nl.label).astype(float); trials = nl.trial_accuracy
se = lambda v: std(v) / np.sqrt(v.size)   # noqa: E731
plate = np.zeros((N, N)); plate[geo.kr <= geo.spot_px] = np.pi   # the filter full_training_cameras.py chooses
plate = np.fft.ifftshift(plate)
d = pixel_class_map(mn.training.images, iall, ytr, plate, geo, 'fourier', classes)[0]
a = score_images(mn.test.images, idx, y, plate, d, geo, 'fourier')
print('Fixed pi filter %.2f %% | NLONN - filter: single shot %+.1f +- %.1f pp, trials %+.1f +- %.1f pp' % (
    100 * a.mean(), 100 * np.mean(single - a), 100 * se(single - a), 100 * np.mean(trials - a), 100 * se(trials - a)), flush=True)
cam = read_table(os.path.join(res, 'full_training', 'cameras_all.csv'))
tm = read_table(os.path.join(res, 'full_training', 'trained_mask_all.csv'))
masked = np.array([cam.accuracy_450[cam.line.index('purity_mask')], tm.accuracy_450[0]])
print('Masked cameras %.1f / %.1f %% | NLONN - camera, single shot: %+.1f / %+.1f pp' % (
    *masked, *(100 * single.mean() - masked)), flush=True)

# %% (2) Best defocus, chosen on the training images
betas = [0.25, 0.5, 1, 2, 4]; tr = np.zeros(5); te = np.zeros(5)
for s, beta in enumerate(betas):
    m = beta * np.pi * geo.r2w
    d, Ss = pixel_class_map(mn.training.images, iall, ytr, m, geo, 'lens', classes)
    tr[s] = Ss[np.arange(N ** 2), ismember_pos(d, classes)].sum() / iall.size
    te[s] = score_images(mn.test.images, idx, y, m, d, geo, 'lens').mean()
s = int(np.argmax(tr))
print('Best defocus on training: beta = %.2f: %.1f %%' % (betas[s], 100 * te[s]), flush=True)

# %% (3) Brightest pixel: share of its training photons from its most common class
S = pixel_class_map(mn.training.images, iall, ytr, np.zeros((geo.G, geo.G)), geo, 'lens', classes)[1]
k = int(np.argmax(S.sum(axis=1)))
print('Brightest pixel (centre of the focal spot): purity %.2f' % (S[k].max() / S[k].sum()), flush=True)

# %% (4) Ceiling of three outcomes, ideal NLONN (as photon_number.py, trained on all training images)
P_test, P_train, y_train = ideal_kernel_probs(mn, classes, test.mnist_index.ravel(), 3, np.inf)
D = ((P_test.T[:, None, :] - P_train.T[None, :, :]) ** 2).sum(axis=2)       # as fitcknn: 15 neighbours, majority
nn = np.argsort(D, axis=1, kind='stable')[:, :15]                           # vote, ties to the smallest class
votes = (y_train[nn][:, :, None] == classes[None, None, :]).sum(axis=1)
p = classes[np.argmax(votes, axis=1)]
print('Ideal NLONN, exact kernel probabilities: first click %.2f %%, 15 nearest training digits %.1f %%' % (
    100 * first_click_prob(P_test, y, classes).mean(), 100 * np.mean(p == y)))
