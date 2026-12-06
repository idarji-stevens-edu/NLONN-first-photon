"""Like-to-like comparisons on the NLONN's own split
Every Fig. 5.7 comparator rebuilt from the NLONN's own training digits: the 150 library digits
(50 per class; they include all 120 tomography digits), scored on the same 450 test images.
Port of code/nlonn_split_comparison.m; writes ../results_python/nlonn_split/comparison.csv."""
import os
import sys
import time

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from camera_distributions import camera_distributions  # noqa: E402
from class_indices import class_indices  # noqa: E402
from crystal_kernels import crystal_kernels  # noqa: E402
from digit_fields import digit_fields  # noqa: E402
from first_click_prob import first_click_prob  # noqa: E402
from fit_race_kernels import fit_race_kernels  # noqa: E402
from lit_pixel_basis import lit_pixel_basis, pixel_map, signal_illumination  # noqa: E402
from masked_camera_purity import masked_camera_purity  # noqa: E402
from masked_camera_trained import masked_camera_trained  # noqa: E402
from matlab_compat import RandStream, ismember_pos, load_mat, mat2str, write_table  # noqa: E402
from mnist_gray import mnist_gray  # noqa: E402
from model_params import model_params  # noqa: E402
from phase_layer_objective import phase_layer_objective  # noqa: E402
from pixel_class_map import pixel_class_map  # noqa: E402
from score_images import score_images  # noqa: E402
from signal_geometry import signal_geometry  # noqa: E402

out = os.path.join('..', 'results_python', 'nlonn_split'); os.makedirs(out, exist_ok=True)
t0 = time.time()

mn = load_mat(os.path.join('..', 'data', 'mnist', 'MNIST.mat'))
test = load_mat(os.path.join('..', 'data', 'three_class_order3', 'test.mat'))
lib = load_mat(os.path.join('..', 'data', 'three_class_order3', 'library.mat'))
tom = load_mat(os.path.join('..', 'data', 'three_class_order3', 'tomography.mat'))
classes = test.classes.ravel()
ytr = mn.training.labels.ravel(); yte = mn.test.labels.ravel()
idx = test.mnist_index.astype(int) - 1; y = test.label.ravel()
assert np.array_equal(yte[idx], y), 'test labels disagree with MNIST'
itr = np.unique(np.concatenate([tom.mnist_index, lib.mnist_index]).astype(int) - 1)
assert np.array_equal(ytr[lib.mnist_index.astype(int) - 1], lib.label), 'library labels disagree with MNIST'
assert itr.size == 150 and np.all(np.isin(tom.mnist_index, lib.mnist_index))
print('NLONN training digits: %d unique (per class %s); test images: %d' % (
    itr.size, mat2str([np.count_nonzero(ytr[itr] == c) for c in classes]), idx.size))
X = mn.training.images; geo = signal_geometry(); N = geo.N; G = geo.G; zG = np.zeros((G, G))
R = []   # rows: line, training accuracy, test accuracy (450), note

# %% Lens + Fourier-plane camera
d = pixel_class_map(X, itr, ytr, zG, geo, 'lens', classes)[0]
a_tr = score_images(X, itr, ytr[itr], zG, d, geo, 'lens').mean()
a_te = score_images(mn.test.images, idx, y, zG, d, geo, 'lens').mean()
print('Lens + camera: training %.2f %% | test %.2f %%' % (100 * a_tr, 100 * a_te))
R.append(('lens', a_tr, a_te, 'pixel rule from the 150 digits'))
iall = class_indices(ytr, classes, np.inf)
d_all = pixel_class_map(X, iall, ytr, zG, geo, 'lens', classes)[0]
print('   check, rule from all %d training images: %.2f %% (reported 41.3 %%)' % (
    iall.size, 100 * score_images(mn.test.images, idx, y, zG, d_all, geo, 'lens').mean()), flush=True)


# %% Seventeen fixed phase filters, chosen on the 150 digits
def fixed_filter(kind, a, b, geo):
    if kind == 'defocus':
        return a * np.pi * geo.r2w, 'lens'
    plate = np.zeros((geo.N, geo.N)); plate[geo.kr <= b * geo.spot_px] = a
    return np.fft.ifftshift(plate), 'fourier'


kind = []; a = []; b = []
for beta in [0.25, 0.5, 1, 2, 4]:
    kind.append('defocus'); a.append(beta); b.append(0)
for rho in [0.5, 1, 2, 4]:
    for phi in [np.pi / 2, -np.pi / 2, np.pi]:
        kind.append('zernike'); a.append(phi); b.append(rho)
acc_train = np.zeros(17); acc_test = np.zeros(17)
for s in range(17):
    mask, cam = fixed_filter(kind[s], a[s], b[s], geo)
    ds = pixel_class_map(X, itr, ytr, mask, geo, cam, classes)[0]
    acc_train[s] = score_images(X, itr, ytr[itr], mask, ds, geo, cam).mean()
    acc_test[s] = score_images(mn.test.images, idx, y, mask, ds, geo, cam).mean()
best = int(np.argmax(acc_train))
label_best = '%s %.2f, %.1f' % (kind[best], a[best] / np.pi ** (kind[best] == 'zernike'), b[best])
print('Fixed filter chosen on the 150 digits: %s: training %.2f %% | test %.2f %%' % (label_best, 100 * acc_train[best], 100 * acc_test[best]))
R.append(('fixed_filter', acc_train[best], acc_test[best], '%s chosen on the 150 digits' % label_best))


# %% Trained phase layers: original schedule (30 epochs x 64 Adam steps, lr 0.05, map refit each epoch),
# full-batch steps on the training digits; epoch count chosen by stratified 5-fold cross-validation
def train_layer(X, itr, ival, ytr, geo, classes, cam, th, n_ep, spe, lr):
    """Alternating Adam on the phases (full batch of the training digits) and refitting the pixel map."""
    a = digit_fields(X[:, :, itr], geo); ya = ytr[itr]
    d = pixel_class_map(X, itr, ytr, th, geo, cam, classes)[0]

    def evalset(ii):
        return np.nan if ii.size == 0 else score_images(X, ii, ytr[ii], th, d, geo, cam).mean()
    m1 = np.zeros(th.shape); m2 = np.zeros(th.shape); step = 0
    hist = np.zeros((n_ep + 1, 3)); hist[0] = [0, evalset(itr), evalset(ival)]
    for ep in range(1, n_ep + 1):
        for s in range(spe):
            gr = phase_layer_objective(a, ya, th, d, geo, cam)[1]; step += 1
            m1 = 0.9 * m1 + 0.1 * gr; m2 = 0.999 * m2 + 0.001 * gr ** 2
            th = th + lr * (m1 / (1 - 0.9 ** step)) / (np.sqrt(m2 / (1 - 0.999 ** step)) + 1e-12)
        d = pixel_class_map(X, itr, ytr, th, geo, cam, classes)[0]
        hist[ep] = [ep, evalset(itr), evalset(ival)]
    return th, d, hist


n_ep = 30; spe = 64; lr = 0.05
rs = RandStream(1)
fold = np.zeros(itr.size)
for c in classes:
    k = np.flatnonzero(ytr[itr] == c); k = k[rs.randperm(k.size)]; fold[k] = np.arange(k.size) % 5 + 1
plate = np.zeros((N, N)); plate[geo.kr <= geo.spot_px] = np.pi
layers = [('object_plane_layer', 'lens', zG), ('fourier_plane_layer', 'fourier', np.fft.ifftshift(plate))]
for name, cam, m0 in layers:
    V = np.zeros((5, n_ep + 1))
    for f in range(1, 6):
        V[f - 1] = train_layer(X, itr[fold != f], itr[fold == f], ytr, geo, classes, cam, m0, n_ep, spe, lr)[2][:, 2]
    e_best = int(np.argmax(V.mean(axis=0)))
    th, d, h = train_layer(X, itr, np.array([], dtype=int), ytr, geo, classes, cam, m0, e_best, spe, lr)
    a_te = score_images(mn.test.images, idx, y, th, d, geo, cam).mean()
    print('%s: CV validation by epoch %s' % (name, mat2str(np.round(1000 * V.mean(axis=0)) / 10)))
    print('%s: %d epochs (CV): training %.2f %% | test %.2f %%' % (name, e_best, 100 * h[-1, 1], 100 * a_te), flush=True)
    R.append((name, h[-1, 1], a_te, '%d epochs chosen by 5-fold CV' % e_best))
    th30, d30, h30 = train_layer(X, itr, np.array([], dtype=int), ytr, geo, classes, cam, m0, n_ep, spe, lr)
    a30 = score_images(mn.test.images, idx, y, th30, d30, geo, cam).mean()
    print('   %s without early stopping (30 epochs): training %.2f %% | test %.2f %%' % (name, 100 * h30[-1, 1], 100 * a30), flush=True)
    R.append((name + '_30ep', h30[-1, 1], a30, 'all 30 epochs, no early stopping'))


# %% Absorbing masks (Fourier-plane camera), rules from the 150 digits
def centred(P):
    return np.fft.fftshift(P.reshape(N, N, -1, order='F'), axes=(0, 1)).reshape(N ** 2, -1, order='F')


Ztr = centred(camera_distributions(digit_fields(X[:, :, itr], geo), zG, geo, 'lens'))
Zte = centred(camera_distributions(digit_fields(mn.test.images[:, :, idx], geo), zG, geo, 'lens'))
ite = class_indices(yte, classes, np.inf); iout = ite[~np.isin(ite, idx)]
Zout = centred(camera_distributions(digit_fields(mn.test.images[:, :, iout], geo), zG, geo, 'lens'))
targets = np.logspace(-3, 0, 31)
A, n_pix = masked_camera_purity(Ztr.astype(np.float32), ytr[itr], Zte, y, targets)[:2]
A_out = masked_camera_purity(Ztr.astype(np.float32), ytr[itr], Zout, yte[iout], targets)[0]
k = int(np.argmax(A_out.mean(axis=1)))
Z1 = Ztr.astype(np.float32).astype(float); y1 = ytr[itr]
Pj = np.column_stack([Z1[:, y1 == c].sum(axis=1) / y1.size for c in range(10)])
order = np.argsort(-(Pj.max(axis=1) / np.maximum(Pj.sum(axis=1), np.finfo(float).tiny)), kind='stable')
keep = order[:n_pix[k]]
pass_ = Zte[keep, :].sum(axis=0).mean()
print('Purity-ranked mask: %d pixels, %.2f %% acceptance: test %.2f %%' % (n_pix[k], 100 * pass_, 100 * A[k].mean()))
R.append(('purity_mask', np.nan, A[k].mean(), '%d pixels, %.2f %% mean acceptance' % (n_pix[k], 100 * pass_)))
w, dm = masked_camera_trained(Ztr, ytr[itr])
dm[np.isnan(dm)] = -1; p = np.sum(w[:, None] * Zte, axis=0)
at = np.sum(w[:, None] * Zte * (dm[:, None] == y[None, :]), axis=0) / np.maximum(p, np.finfo(float).tiny); at[p <= 0] = 0
print('Trained mask: %d pixels, %.4f %% acceptance: test %.2f %%' % (np.count_nonzero(w > 0), 100 * p.mean(), 100 * at.mean()), flush=True)
R.append(('trained_mask', np.nan, at.mean(), '%d pixels, %.4f %% mean acceptance' % (np.count_nonzero(w > 0), 100 * p.mean())))

# %% Ideal NLONN (ten modes, order <= 3), trained on the 150 digits; check with 1000 per class
pm = model_params()
B, midx = crystal_kernels(pm)
map_ = pixel_map(pm); g = signal_illumination(pm)
Xte, yte3 = mnist_gray(mn.test, ite)
i1000 = class_indices(ytr, classes, 1000)
for ii, name in [(itr, '150 NLONN digits'), (i1000, '1000 per class (check, reported 75.6 %)')]:
    Xtr, ytr3 = mnist_gray(mn.training, ii)
    K, _, _, st = lit_pixel_basis(np.any(Xte > 0, axis=1) | np.any(Xtr > 0, axis=1), map_, g, B)
    c = np.flatnonzero(midx.sum(axis=1) <= 3)
    Gtr = K[:, c].conj().T @ st(Xtr); Gte = K[:, c].conj().T @ st(Xte)
    Vk = fit_race_kernels(Gtr, ytr3, classes)[0]
    ptr = first_click_prob(np.abs(Vk.conj().T @ Gtr) ** 2, ytr3, classes)
    pc = first_click_prob(np.abs(Vk.conj().T @ Gte) ** 2, yte3, classes)
    pos = ismember_pos(idx, ite)
    print('Ideal NLONN, %s: training %.2f %% | 450 test %.2f %% | all %d test %.2f %%' % (
        name, 100 * ptr.mean(), 100 * pc[pos].mean(), yte3.size, 100 * pc.mean()))
    if ii.size == 150:
        R.append(('ideal_nlonn', ptr.mean(), pc[pos].mean(), 'ten modes, trained on the 150 digits'))

write_table(os.path.join(out, 'comparison.csv'), [
    ('line', [r[0] for r in R]), ('train_acc', [100 * r[1] for r in R]), ('test_acc', [100 * r[2] for r in R]), ('note', [r[3] for r in R])])
print('Done in %.1f min' % ((time.time() - t0) / 60))
