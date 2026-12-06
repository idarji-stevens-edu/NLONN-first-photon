"""Lens and camera, and fixed phase filters, on the 450 test images (Appendix A)
Port of code/lens_camera_and_fixed_filters.m; writes ../results_python/."""
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from camera_distributions import camera_distributions  # noqa: E402
from class_indices import class_indices  # noqa: E402
from digit_fields import digit_fields  # noqa: E402
from matlab_compat import ismember_pos, load_mat, write_table  # noqa: E402
from pixel_class_map import pixel_class_map  # noqa: E402
from score_images import score_images  # noqa: E402
from signal_geometry import signal_geometry  # noqa: E402

res = os.path.join('..', 'results_python'); os.makedirs(res, exist_ok=True)
mn = load_mat(os.path.join('..', 'data', 'mnist', 'MNIST.mat'))
test = load_mat(os.path.join('..', 'data', 'three_class_order3', 'test.mat'))
classes = test.classes
ytr = mn.training.labels.ravel(); yte = mn.test.labels.ravel()
idx = test.mnist_index.astype(int) - 1; y = test.label     # the 450 test images
geo = signal_geometry(); N = geo.N; zG = np.zeros((geo.G, geo.G))


def centred(P):
    return np.fft.fftshift(P.reshape(N, N, -1, order='F'), axes=(0, 1))


# %% Lens + Fourier-plane camera, rule from all training images of the three classes
itr = class_indices(ytr, classes, np.inf)
d = pixel_class_map(mn.training.images, itr, ytr, zG, geo, 'lens', classes)[0]
acc_lens = score_images(mn.test.images, idx, y, zG, d, geo, 'lens')
print('Lens + camera (full %d x %d grid): %.1f %%' % (N, N, 100 * acc_lens.mean()))

# %% Variants: a 64 x 64 crop with an outer bin and raw class sums; a rule from all test images
B = 64; c0 = N // 2 + 1; r = c0 - B // 2 + np.arange(B) - 1
S_crop = np.zeros((B ** 2 + 1, classes.size))
for s in range(0, itr.size, 2000):
    i = itr[s:s + 2000]
    P = centred(camera_distributions(digit_fields(mn.training.images[:, :, i], geo), zG, geo, 'lens'))
    Pc = P[np.ix_(r, r)].reshape(B ** 2, -1, order='F'); Pc = np.vstack([Pc, 1 - Pc.sum(axis=0)])
    for q in range(classes.size):
        S_crop[:, q] += Pc[:, ytr[i] == classes[q]].sum(axis=1)
d_crop = classes[np.argmax(S_crop, axis=1)]
P = centred(camera_distributions(digit_fields(mn.test.images[:, :, idx], geo), zG, geo, 'lens'))
Pc = P[np.ix_(r, r)].reshape(B ** 2, -1, order='F'); Pc = np.vstack([Pc, 1 - Pc.sum(axis=0)])
print('Variant: 64 x 64 crop + outer bin, raw class sums: %.1f %%' % (
    100 * np.mean(np.sum(Pc * (d_crop[:, None] == y[None, :]), axis=0))))
ite = class_indices(yte, classes, np.inf)
d_test = pixel_class_map(mn.test.images, ite, yte, zG, geo, 'lens', classes)[0]
print('Variant: rule fitted on all %d test images of the subset: %.1f %%' % (
    ite.size, 100 * score_images(mn.test.images, idx, y, zG, d_test, geo, 'lens').mean()))

# %% Seventeen fixed phase filters, chosen on 3000 training images per class
# defocus at the signal modulator, theta = beta pi (r/w)^2, camera at the Fourier plane;
# Zernike plate of phase phi on a disk of rho Fourier spots, camera at the image plane
i1 = class_indices(ytr, classes, 3000)
kind = []; a = []; b = []
for beta in [0.25, 0.5, 1, 2, 4]:
    kind.append('defocus'); a.append(beta); b.append(0)
for rho in [0.5, 1, 2, 4]:
    for phi in [np.pi / 2, -np.pi / 2, np.pi]:
        kind.append('zernike'); a.append(phi); b.append(rho)
acc_train = np.zeros(17); acc_test = np.zeros((17, idx.size))
for s in range(17):
    if kind[s] == 'defocus':
        mask = a[s] * np.pi * geo.r2w; cam = 'lens'
    else:
        plate = np.zeros((N, N)); plate[geo.kr <= b[s] * geo.spot_px] = a[s]; mask = np.fft.ifftshift(plate); cam = 'fourier'
    ds, Ss = pixel_class_map(mn.training.images, i1, ytr, mask, geo, cam, classes)
    q = ismember_pos(ds, classes)
    acc_train[s] = Ss[np.arange(N ** 2), q].sum() / i1.size        # training accuracy from the sums
    acc_test[s, :] = score_images(mn.test.images, idx, y, mask, ds, geo, cam)
    print('   %-8s %5.2f, %3.1f: training %.2f %% | test %.2f %%' % (
        kind[s], a[s] / np.pi ** (kind[s] == 'zernike'), b[s], 100 * acc_train[s], 100 * acc_test[s].mean()))
best = int(np.argmax(acc_train))
dfc = [s for s in range(17) if kind[s] == 'defocus']; best_defocus = dfc[int(np.argmax(acc_train[dfc]))]
print('Best fixed filter on training: %s phi = %.2f pi, rho = %.1f spots: %.1f %%' % (
    kind[best], a[best] / np.pi, b[best], 100 * acc_test[best].mean()))
print('Best defocus on training: beta = %.2f: %.1f %%' % (a[best_defocus], 100 * acc_test[best_defocus].mean()))

# %% Save per-image accuracies
write_table(os.path.join(res, 'lens_and_fixed_filter_images.csv'), [
    ('mnist_index', test.mnist_index), ('label', y), ('lens_camera', acc_lens), ('fixed_filter', acc_test[best])])
