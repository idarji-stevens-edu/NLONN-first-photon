"""Lens camera, fixed phase plate and purity-ranked mask trained on all training images
As lens_camera_and_fixed_filters.py and masked_cameras.py, with every rule fitted on all 18,065 training
images of digits 2, 4, 7 (the preprint chose the plate and the masks on 3,000 per class), and each
model scored on the 450 test images and on all 3,042 test images of the three digits.
The purity mask's acceptance is chosen on the training images; the preprint's choice on the other
test images is also printed. Photon distributions are accumulated in batches.
Port of code/full_training_cameras.m; writes ../results_python/full_training/cameras_all.csv."""
import os
import sys
import time

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from class_indices import class_indices  # noqa: E402
from fourier_camera import fourier_camera  # noqa: E402
from matlab_compat import ismember_pos, load_mat, write_table  # noqa: E402
from pixel_class_map import pixel_class_map  # noqa: E402
from score_images import score_images  # noqa: E402
from signal_geometry import signal_geometry  # noqa: E402

out = os.path.join('..', 'results_python', 'full_training'); os.makedirs(out, exist_ok=True)
t0 = time.time()
mn = load_mat(os.path.join('..', 'data', 'mnist', 'MNIST.mat'))
test = load_mat(os.path.join('..', 'data', 'three_class_order3', 'test.mat'))
classes = test.classes.ravel()
ytr = mn.training.labels.ravel(); yte = mn.test.labels.ravel()
idx = test.mnist_index.astype(int) - 1
geo = signal_geometry(); N = geo.N; zG = np.zeros((geo.G, geo.G))
iall = class_indices(ytr, classes, np.inf); ite = class_indices(yte, classes, np.inf)
pos = ismember_pos(idx, ite); assert iall.size == 18065 and np.all(pos >= 0)
res = []

# %% Lens + Fourier-plane camera
d = pixel_class_map(mn.training.images, iall, ytr, zG, geo, 'lens', classes)[0]
a = score_images(mn.test.images, ite, yte[ite], zG, d, geo, 'lens')
print('Lens + camera: 450 test %.2f %% | all %d test %.2f %%' % (100 * a[pos].mean(), ite.size, 100 * a.mean()), flush=True)
res.append(('lens', 100 * a[pos].mean(), 100 * a.mean(), 'rule from all training images'))

# %% Seventeen fixed phase filters, chosen by training accuracy on all training images
kind = []; pa = []; pb = []
for beta in [0.25, 0.5, 1, 2, 4]:
    kind.append('defocus'); pa.append(beta); pb.append(0)
for rho in [0.5, 1, 2, 4]:
    for phi in [np.pi / 2, -np.pi / 2, np.pi]:
        kind.append('zernike'); pa.append(phi); pb.append(rho)
acc_train = np.zeros(17); masks = []; cams = []; maps = []
for s in range(17):
    if kind[s] == 'defocus':
        masks.append(pa[s] * np.pi * geo.r2w); cams.append('lens')
    else:
        plate = np.zeros((N, N)); plate[geo.kr <= pb[s] * geo.spot_px] = pa[s]; masks.append(np.fft.ifftshift(plate)); cams.append('fourier')
    ds, Ss = pixel_class_map(mn.training.images, iall, ytr, masks[s], geo, cams[s], classes); maps.append(ds)
    acc_train[s] = Ss[np.arange(N ** 2), ismember_pos(ds, classes)].sum() / iall.size
    print('   %-8s %5.2f, %3.1f: training %.2f %%' % (kind[s], pa[s] / np.pi ** (kind[s] == 'zernike'), pb[s], 100 * acc_train[s]), flush=True)
best = int(np.argmax(acc_train))
a = score_images(mn.test.images, ite, yte[ite], masks[best], maps[best], geo, cams[best])
note = '%s %.2f (phi/pi), %.1f (rho)' % (kind[best], pa[best] / np.pi ** (kind[best] == 'zernike'), pb[best])
print('Best fixed filter on training: %s: 450 test %.2f %% | all test %.2f %%' % (note, 100 * a[pos].mean(), 100 * a.mean()))
res.append(('fixed_filter', 100 * a[pos].mean(), 100 * a.mean(), note))


# %% Purity-ranked mask: check against the preprint at 3,000 per class, then all training images
def score(Q, d, y):
    """Accuracy of each image given that its photon passes the mask."""
    p = Q.sum(axis=0); Q = Q / np.maximum(p, np.finfo(float).tiny); Q[:, p <= 0] = 0
    return np.sum(Q * (d[:, None] == y[None, :]), axis=0)


def purity_mask(X, itr, ytr, Zte, yte, pos, iout, targets, geo):
    """Same rule as masked_camera_purity, accumulated over batches of training images."""
    nt = len(targets); n_tr = itr.size; classes = np.unique(ytr); tiny = np.finfo(float).tiny
    Pj = np.zeros((geo.N ** 2, classes.size))
    for s in range(0, n_tr, 1000):
        q = slice(s, s + 1000); Z = fourier_camera(X, itr[q], geo).astype(float)
        for c in range(classes.size):
            Pj[:, c] += Z[:, ytr[q] == classes[c]].sum(axis=1)
    Pj = Pj / n_tr; Px = Pj.sum(axis=1)
    purity = Pj.max(axis=1) / np.maximum(Px, tiny)
    order = np.argsort(-purity, kind='stable'); acc_cum = np.cumsum(Px[order])
    keep = []; n_pix = np.zeros(nt, dtype=int); pur = np.zeros((nt, 2))
    for t in range(nt):
        hit = np.flatnonzero(acc_cum >= targets[t] - 1e-12); k = hit[0] + 1 if hit.size else order.size
        keep.append(order[:k]); n_pix[t] = k; pur[t] = [purity[keep[t]].min(), purity[keep[t]].max()]
    # rule: class with the largest summed normalised training distribution on each kept pixel
    P1 = [np.zeros((n_pix[t], classes.size)) for t in range(nt)]
    for s in range(0, n_tr, 1000):
        q = slice(s, s + 1000); Z = fourier_camera(X, itr[q], geo).astype(float)
        for t in range(nt):
            Q = Z[keep[t], :]; p = Q.sum(axis=0); Q = Q / np.maximum(p, tiny); Q[:, p <= 0] = 0
            for c in range(classes.size):
                P1[t][:, c] += Q[:, ytr[q] == classes[c]].sum(axis=1)
    d1 = [classes[np.argmax(P1[t], axis=1)] for t in range(nt)]
    # training accuracy (acceptance choice) and test accuracy
    Atr = np.zeros(nt)
    for s in range(0, n_tr, 1000):
        q = slice(s, s + 1000); Z = fourier_camera(X, itr[q], geo).astype(float)
        for t in range(nt):
            Atr[t] += score(Z[keep[t], :], d1[t], ytr[q]).sum()
    Atr = Atr / n_tr
    A450 = np.zeros(nt); Aall = np.zeros(nt); Aout = np.zeros(nt); accept = np.zeros(nt)
    for t in range(nt):
        a = score(Zte[keep[t], :].astype(float), d1[t], yte)
        A450[t] = a[pos].mean(); Aall[t] = a.mean(); Aout[t] = a[iout].mean()
        accept[t] = np.mean(Zte[np.ix_(keep[t], pos)].sum(axis=0, dtype=np.float32))
    return A450, Aall, Aout, Atr, n_pix, pur, accept


targets = np.logspace(-3, 0, 31)
Zte = fourier_camera(mn.test.images, ite, geo)               # all 3,042 test images, centred pixel order
iout = np.setdiff1d(np.arange(ite.size), pos)                 # test images outside the 450
for setting in (1, 2):
    itr = class_indices(ytr, classes, 3000) if setting == 1 else iall
    A450, Aall, Aout, Atr, n_pix, pur, accept = purity_mask(mn.training.images, itr, ytr[itr], Zte, yte[ite], pos, iout, targets, geo)
    kt = int(np.argmax(Atr)); ko = int(np.argmax(Aout))
    print('Purity mask, %d training images: acceptance chosen on training: %d pixels (purity %.2f-%.2f), %.2f %% passing, 450 test %.2f %%, all test %.2f %%' % (
        itr.size, n_pix[kt], pur[kt, 0], pur[kt, 1], 100 * accept[kt], 100 * A450[kt], 100 * Aall[kt]))
    print('    acceptance chosen on the other test images (preprint): %d pixels (purity %.2f-%.2f), %.2f %% passing, 450 test %.2f %%' % (
        n_pix[ko], pur[ko, 0], pur[ko, 1], 100 * accept[ko], 100 * A450[ko]), flush=True)
    if setting == 2:
        res.append(('purity_mask', 100 * A450[kt], 100 * Aall[kt], '%d pixels, purity %.2f-%.2f, %.2f %% passing (450), acceptance chosen on training' % (
            n_pix[kt], pur[kt, 0], pur[kt, 1], 100 * accept[kt])))
write_table(os.path.join(out, 'cameras_all.csv'), [
    ('line', [r[0] for r in res]), ('accuracy_450', [r[1] for r in res]), ('accuracy_all', [r[2] for r in res]), ('note', [r[3] for r in res])])
print('Done in %.1f min' % ((time.time() - t0) / 60))
