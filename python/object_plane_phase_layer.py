"""Phase layer trained at the object plane, then a lens and a camera (Appendix A, Fig. 6)
Alternates Adam steps on the phases (Eqs. A2, A3) with refitting the pixel-to-class map.
Port of code/object_plane_phase_layer.m; writes ../results_python/. The random stream is MATLAB's up to
the gradient check's normal draws (randn), which numpy cannot reproduce; the training order after it
therefore differs from MATLAB's (see README)."""
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from class_indices import class_indices  # noqa: E402
from digit_fields import digit_fields  # noqa: E402
from matlab_compat import RandStream, load_mat, write_table  # noqa: E402
from phase_layer_objective import phase_layer_objective  # noqa: E402
from pixel_class_map import pixel_class_map  # noqa: E402
from score_images import score_images  # noqa: E402
from signal_geometry import signal_geometry  # noqa: E402

res = os.path.join('..', 'results_python'); os.makedirs(res, exist_ok=True)
mn = load_mat(os.path.join('..', 'data', 'mnist', 'MNIST.mat'))
test = load_mat(os.path.join('..', 'data', 'three_class_order3', 'test.mat'))
classes = test.classes
ytr = mn.training.labels.ravel(); yte = mn.test.labels.ravel()
X = mn.training.images
geo = signal_geometry(); G = geo.G
rs = RandStream(1)
n_epochs = 30; batch = 256; lr = 0.05

# %% Training and validation images (90 / 10 % of the subset's training set)
itr = class_indices(ytr, classes, np.inf)
itr = itr[rs.randperm(itr.size)]
n_val = int(round(0.1 * itr.size)); ival = itr[:n_val]; itr = itr[n_val:]
print('%d training, %d validation images; %d x %d phases' % (itr.size, n_val, G, G))

# %% Check the gradient against finite differences
th = np.zeros((G, G))
d = pixel_class_map(X, itr[:600], ytr, th, geo, 'lens', classes)[0]
a = digit_fields(X[:, :, itr[:8]], geo); y8 = ytr[itr[:8]]
th_t = 0.3 * rs.randn(G, G)
J0, g0 = phase_layer_objective(a, y8, th_t, d, geo, 'lens')
lit = np.flatnonzero((geo.amp > 0.3 * geo.amp.max()).ravel(order='F'))   # pixels in the illuminated region
h = 1e-5; err = 0
for t in range(6):
    p = lit[rs.randi(lit.size) - 1]; dt = np.zeros(G * G); dt[p] = h; dt = dt.reshape(G, G, order='F')
    Jp = phase_layer_objective(a, y8, th_t + dt, d, geo, 'lens')[0]
    Jm = phase_layer_objective(a, y8, th_t - dt, d, geo, 'lens')[0]
    gp = g0.ravel(order='F')[p]
    err = max(err, abs((Jp - Jm) / (2 * h) - gp) / max(abs(gp), 1e-12))
print('Gradient vs finite differences: max relative error %.1e' % err)


def evaluate(th, d):
    return [np.mean(score_images(X, ii, ytr[ii], th, d, geo, 'lens')) for ii in (itr, ival)]


# %% Train
d = pixel_class_map(X, itr, ytr, th, geo, 'lens', classes)[0]   # theta = 0: the lens and camera
m1 = np.zeros((G, G)); m2 = np.zeros((G, G)); step = 0
hist = np.zeros((n_epochs + 1, 3))
hist[0] = [0, *evaluate(th, d)]
best_val = -np.inf
for ep in range(1, n_epochs + 1):
    order = itr[rs.randperm(itr.size)]
    for s in range(0, order.size, batch):
        i = order[s:s + batch]
        g = phase_layer_objective(digit_fields(X[:, :, i], geo), ytr[i], th, d, geo, 'lens')[1]
        step += 1
        m1 = 0.9 * m1 + 0.1 * g; m2 = 0.999 * m2 + 0.001 * g ** 2              # Adam, ascent
        th = th + lr * (m1 / (1 - 0.9 ** step)) / (np.sqrt(m2 / (1 - 0.999 ** step)) + 1e-12)
    d = pixel_class_map(X, itr, ytr, th, geo, 'lens', classes)[0]
    hist[ep] = [ep, *evaluate(th, d)]
    if hist[ep, 2] > best_val:
        best_val = hist[ep, 2]; best_th = th.copy(); best_d = d; best_ep = ep
    print('Epoch %2d: training %.2f %%, validation %.2f %%' % (ep, 100 * hist[ep, 1], 100 * hist[ep, 2]), flush=True)

# %% Test: the epoch best on validation
acc = score_images(mn.test.images, test.mnist_index.astype(int) - 1, test.label, best_th, best_d, geo, 'lens')
ite = class_indices(yte, classes, np.inf)
acc_all = np.mean(score_images(mn.test.images, ite, yte[ite], best_th, best_d, geo, 'lens'))
print('Kept epoch %d: %.1f %% on the 450 test images, %.1f %% on all %d test images of the subset' % (
    best_ep, 100 * acc.mean(), 100 * acc_all, ite.size))
write_table(os.path.join(res, 'object_plane_layer_images.csv'), [
    ('mnist_index', test.mnist_index), ('label', test.label), ('object_plane_layer', acc)])
write_table(os.path.join(res, 'object_plane_layer_training.csv'), [
    ('epoch', hist[:, 0]), ('training', hist[:, 1]), ('validation', hist[:, 2])])
