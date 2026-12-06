"""Accuracy against the number of detected photons per decision (Appendix C, Fig. 10; ten-photon confusion matrix, Fig. 3b)
Bayesian decision on k clicks: from equal priors, each click multiplies the probability of every
class by the mean share of that class's training digits at the kernel that clicked; time slots
without a click are ignored; after k clicks the most probable class is chosen. At k = 1 this is the
first-click decision of Sec. IV A. Port of code/photon_number.m; writes ../results_python/."""
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from ideal_kernel_probs import ideal_kernel_probs  # noqa: E402
from load_clicks import load_clicks  # noqa: E402
from matlab_compat import RandStream, discretize, load_mat, mat2str, write_table  # noqa: E402

res = os.path.join('..', 'results_python'); os.makedirs(res, exist_ok=True)
folder = os.path.join('..', 'data', 'three_class_order3')
mn = load_mat(os.path.join('..', 'data', 'mnist', 'MNIST.mat'))
lib = load_mat(os.path.join(folder, 'library.mat'))
test = load_mat(os.path.join(folder, 'test.mat'))
classes = test.classes; label = test.label; n = label.size; nc = classes.size
ks = [1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 70, 100]
tau = 100e-6                                         # length of one repeated trial (s), as Sec. IV A
rs = RandStream(7)
n_rep = 2000                                         # simulated decisions per image and k


def class_shares(P, label, classes):
    """Mean share of each class's digits at each kernel (kernels x classes)."""
    return np.column_stack([P[:, label == c].mean(axis=1) for c in classes])


def trial_kernels(clicks, tau, t_int):
    """Kernel (0-based) whose click comes first in each trial of length tau (trials without a click are skipped)."""
    n_seg = int(np.floor(t_int / tau)); t_seg = np.full((len(clicks), n_seg), np.inf)
    for j, t in enumerate(clicks):
        t = np.sort(t); t = t[(t >= 0) & (t < t_int)]
        if t.size == 0:
            continue
        seg = np.floor(t / tau) + 1; keep = seg <= n_seg; t = t[keep]; seg = seg[keep]
        s, k = np.unique(seg, return_index=True); t_seg[j, s.astype(int) - 1] = t[k] - (s - 1) * tau
    o = np.argmin(t_seg, axis=0)
    return o[np.isfinite(t_seg[o, np.arange(n_seg)])]


def decide(logS, o):
    """Most probable class (0-based) of each column of clicks o (k x decisions, kernels 0-based)."""
    L = np.stack([logS[o, c].sum(axis=0) for c in range(nc)], axis=1)
    return np.argmax(L, axis=1)


# %% Measured NLONN: class shares from the 150 training digits, photons from the recorded trials
sm = test.selected_mask.astype(int) - 1
P_lib = np.maximum(lib.rate_recorded[sm, :], 0); P_lib = P_lib / P_lib.sum(axis=0)
logS = np.log(class_shares(P_lib, lib.label, classes))
clicks, kernel_class = load_clicks(folder, nc)
assert np.array_equal(kernel_class, classes), 'kernels and classes in different order'
acc = np.full((n, len(ks)), np.nan)
named10 = np.full((n, nc), np.nan)                   # share of each class named per image at k = 10 (Fig. 3b)
for i in range(n):
    o = trial_kernels([clicks[j][i] for j in range(nc)], tau, test.t_int)   # kernel of each trial's first click
    for q, k in enumerate(ks):
        nb = o.size // k
        if nb < 1:
            continue
        d = decide(logS, o[:nb * k].reshape(k, nb, order='F'))
        acc[i, q] = np.mean(classes[d] == label[i])
        if k == 10:
            named10[i] = [np.mean(d == c) for c in range(nc)]
nlonn = np.nanmean(acc, axis=0); nlonn_se = np.nanstd(acc, axis=0, ddof=1) / np.sqrt(np.sum(~np.isnan(acc), axis=0))
conf10 = np.zeros((nc, nc)); conf10_se = np.zeros((nc, nc))   # rows true class, columns class named
for c in range(nc):
    v = named10[label == classes[c]]
    conf10[c] = np.nanmean(v, axis=0); conf10_se[c] = np.nanstd(v, axis=0, ddof=1) / np.sqrt(np.sum(~np.isnan(v), axis=0))
print('Confusion at k = 10 (rows: true class, columns: named class):'); print(np.round(conf10, 3))
print('Largest standard error of an entry: %.3f' % conf10_se.max())
S = np.exp(logS); j4 = int(np.flatnonzero(classes == 4)[0])  # selectivity of the kernel naming 4 (Sec. IV A)
print('A click of the kernel naming 4 is %s times more likely from a 4 than from a %s' % (
    mat2str(np.round(S[j4, j4] / S[j4, classes != 4], 1)), mat2str(classes[classes != 4])))

# %% Ideal NLONN (ten modes of order <= 3): photons drawn from its kernel probabilities
P_test, P_train, y_train = ideal_kernel_probs(mn, classes, test.mnist_index, 3)
logS_id = np.log(class_shares(P_train, y_train, classes))
acc_id = np.zeros((n, len(ks)))
for i in range(n):
    cdf = np.cumsum(P_test[:, i]); cdf = cdf / cdf[-1]
    o = discretize(rs.rand(max(ks), n_rep), np.concatenate([[0], cdf])) - 1
    for q, k in enumerate(ks):
        acc_id[i, q] = np.mean(classes[decide(logS_id, o[:k, :])] == label[i])
ideal = acc_id.mean(axis=0); ideal_se = acc_id.std(axis=0, ddof=1) / np.sqrt(n)

print('k:            %s' % ''.join('%6d' % k for k in ks))
print('NLONN:        %s  (n = %d images)' % (''.join('%6.1f' % v for v in 100 * nlonn), np.sum(~np.isnan(acc), axis=0).min()))
print('ideal NLONN:  %s' % ''.join('%6.1f' % v for v in 100 * ideal))
i10 = ks.index(10)
print('NLONN: %.1f +- %.1f %% at k = 1, %.1f +- %.1f %% at 10, %.1f +- %.1f %% at 100' % (
    100 * nlonn[0], 100 * nlonn_se[0], 100 * nlonn[i10], 100 * nlonn_se[i10], 100 * nlonn[-1], 100 * nlonn_se[-1]))

# %% Ceiling of three outcomes: the exact kernel probabilities, classified by their 15 nearest training digits


def knn(Ptr, ytr, Pte, k=15):
    """fitcknn(Ptr', ytr, 'NumNeighbors', 15) then predict(Pte'): Euclidean distance, majority vote, ties to the
    smallest class."""
    D = ((Pte.T[:, None, :] - Ptr.T[None, :, :]) ** 2).sum(axis=2)
    nn = np.argsort(D, axis=1, kind='stable')[:, :k]
    cls = np.unique(ytr); votes = (ytr[nn][:, :, None] == cls[None, None, :]).sum(axis=1)
    return cls[np.argmax(votes, axis=1)]


row = [int(np.flatnonzero(test.test_mask == m)[0]) for m in test.selected_mask]
P_meas = np.maximum(test.rate_recorded[row, :], 0); P_meas = P_meas / P_meas.sum(axis=0)
print('Exact kernel probabilities, 15 nearest training digits: measured %.1f %%, ideal %.1f %%' % (
    100 * np.mean(knn(P_lib, lib.label, P_meas) == label), 100 * np.mean(knn(P_train, y_train, P_test) == label)))

# %% Save
write_table(os.path.join(res, 'photon_number.csv'), [
    ('photons', ks), ('nlonn', 100 * nlonn), ('nlonn_err', 100 * nlonn_se), ('ideal_nlonn', 100 * ideal),
    ('ideal_nlonn_err', 100 * ideal_se)])
write_table(os.path.join(res, 'confusion_photons10.csv'),
            [('named_%d' % c, conf10[:, q]) for q, c in enumerate(classes)], row_names=['true_%d' % c for c in classes])
