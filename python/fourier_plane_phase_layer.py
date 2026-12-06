"""Phase layer trained at the Fourier plane of a 4f system, camera at the image plane (Appendix A, Fig. 6)
A trained convolution. Starts from the best fixed filter (pi plate of one Fourier spot).
Port of code/fourier_plane_phase_layer.m; writes ../results_python/. The random stream is MATLAB's up to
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
geo = signal_geometry(); N = geo.N
rs = RandStream(1)
n_epochs = 30; batch = 256; lr = 0.05

# %% Training and validation images (90 / 10 % of the subset's training set)
itr = class_indices(ytr, classes, np.inf)
itr = itr[rs.randperm(itr.size)]
n_val = int(round(0.1 * itr.size)); ival = itr[:n_val]; itr = itr[n_val:]
print('%d training, %d validation images; %d x %d phases' % (itr.size, n_val, N, N))

# %% Start: pi plate on the zero order, radius one Fourier spot
plate = np.zeros((N, N)); plate[geo.kr <= geo.spot_px] = np.pi
phi = np.fft.ifftshift(plate)

# %% Check the gradient against finite differences
d = pixel_class_map(X, itr[:600], ytr, phi, geo, 'fourier', classes)[0]
a = digit_fields(X[:, :, itr[:8]], geo); y8 = ytr[itr[:8]]
phi_t = phi + 0.3 * rs.randn(N, N)
J0, g0 = phase_layer_objective(a, y8, phi_t, d, geo, 'fourier')
low = np.flatnonzero((geo.kr_u <= 12).ravel(order='F'))   # Fourier pixels near the centre
h = 1e-5; err = 0
for t in range(6):
    q = low[rs.randi(low.size) - 1]; dt = np.zeros(N * N); dt[q] = h; dt = dt.reshape(N, N, order='F')
    Jp = phase_layer_objective(a, y8, phi_t + dt, d, geo, 'fourier')[0]
    Jm = phase_layer_objective(a, y8, phi_t - dt, d, geo, 'fourier')[0]
    gq = g0.ravel(order='F')[q]
    err = max(err, abs((Jp - Jm) / (2 * h) - gq) / max(abs(gq), 1e-12))
print('Gradient vs finite differences: max relative error %.1e' % err)


def evaluate(phi, d):
    return [np.mean(score_images(X, ii, ytr[ii], phi, d, geo, 'fourier')) for ii in (itr, ival)]


# %% Train
d = pixel_class_map(X, itr, ytr, phi, geo, 'fourier', classes)[0]
m1 = np.zeros((N, N)); m2 = np.zeros((N, N)); step = 0
hist = np.zeros((n_epochs + 1, 3))
hist[0] = [0, *evaluate(phi, d)]
best_val = hist[0, 2]; best_phi = phi.copy(); best_d = d; best_ep = 0
for ep in range(1, n_epochs + 1):
    order = itr[rs.randperm(itr.size)]
    for s in range(0, order.size, batch):
        i = order[s:s + batch]
        g = phase_layer_objective(digit_fields(X[:, :, i], geo), ytr[i], phi, d, geo, 'fourier')[1]
        step += 1
        m1 = 0.9 * m1 + 0.1 * g; m2 = 0.999 * m2 + 0.001 * g ** 2              # Adam, ascent
        phi = phi + lr * (m1 / (1 - 0.9 ** step)) / (np.sqrt(m2 / (1 - 0.999 ** step)) + 1e-12)
    d = pixel_class_map(X, itr, ytr, phi, geo, 'fourier', classes)[0]
    hist[ep] = [ep, *evaluate(phi, d)]
    if hist[ep, 2] > best_val:
        best_val = hist[ep, 2]; best_phi = phi.copy(); best_d = d; best_ep = ep
    print('Epoch %2d: training %.2f %%, validation %.2f %%' % (ep, 100 * hist[ep, 1], 100 * hist[ep, 2]), flush=True)

# %% Test: the epoch best on validation
acc = score_images(mn.test.images, test.mnist_index.astype(int) - 1, test.label, best_phi, best_d, geo, 'fourier')
ite = class_indices(yte, classes, np.inf)
acc_all = np.mean(score_images(mn.test.images, ite, yte[ite], best_phi, best_d, geo, 'fourier'))
print('Kept epoch %d: %.1f %% on the 450 test images, %.1f %% on all %d test images of the subset' % (
    best_ep, 100 * acc.mean(), 100 * acc_all, ite.size))
write_table(os.path.join(res, 'fourier_plane_layer_images.csv'), [
    ('mnist_index', test.mnist_index), ('label', test.label), ('fourier_plane_layer', acc)])
write_table(os.path.join(res, 'fourier_plane_layer_training.csv'), [
    ('epoch', hist[:, 0]), ('training', hist[:, 1]), ('validation', hist[:, 2])])
