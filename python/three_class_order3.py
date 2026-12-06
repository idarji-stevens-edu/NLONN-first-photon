"""Main result: digits 2, 4, 7 with kernels from the 10 HG modes of order <= 3 (Sec. IV A)
Selection on the library, then the test decided from recorded clicks.
Port of code/three_class_order3.m; writes ../results_python/."""
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from first_click_prob import first_click_prob  # noqa: E402
from first_click_race import first_click_race  # noqa: E402
from load_clicks import load_clicks  # noqa: E402
from matlab_compat import load_mat, mat2str, std, write_table  # noqa: E402
from select_kernels import select_kernels  # noqa: E402

folder = os.path.join('..', 'data', 'three_class_order3')
res = os.path.join('..', 'results_python'); os.makedirs(res, exist_ok=True)
lib = load_mat(os.path.join(folder, 'library.mat'))
test = load_mat(os.path.join(folder, 'test.mat'))
classes = test.classes
tau = 100e-6                                         # length of one repeated trial (s)

# %% Kernel selection on the library digits (Appendix B, Selection)
# chosen among the masks the test measured, and checked against all library masks
tm = test.test_mask.astype(int) - 1; sm = test.selected_mask.astype(int) - 1
idx, acc_train, acc_cv, se_cv = select_kernels(lib.rate[tm, :], lib.label, classes)
assert np.array_equal(test.test_mask[idx], test.selected_mask), 'selection differs from the tested kernels'
idx_all = select_kernels(lib.rate, lib.label, classes)[0]
n_lib = lib.label.size
p_tr = first_click_prob(lib.rate[sm, :], lib.label, classes)
print('Library: %d masks on %d digits; the test measured %d' % (lib.rate.shape[0], n_lib, tm.size))
print('Trained kernels: masks %s naming %s; same choice among all masks: %d' % (
    mat2str(test.selected_mask), mat2str(classes), np.array_equal(idx_all + 1, test.selected_mask)))
print('Training accuracy %.1f +- %.1f %%, nested 5-fold CV %.1f +- %.1f %%' % (
    100 * acc_train, 100 * std(p_tr) / np.sqrt(n_lib), 100 * acc_cv, 100 * se_cv))

# %% Count rates in the test
r = test.rate_recorded                               # detected photons per ms
print('Test rates: %.2f to %.0f counts/ms (%.0e to %.0e photons per pulse at 100 MHz)' % (
    r.min(), r.max(), r.min() / 1e5, r.max() / 1e5))

# %% Accuracy from recorded clicks
clicks, kernel_class = load_clicks(folder, classes.size)
label = test.label; n = label.size
first, trial_acc, n_trials = first_click_race(clicks, kernel_class, label, tau, test.t_int)
single = (first == label).astype(float)              # one recorded photon per image
print('Single shot: %.1f +- %.1f %% (%d of %d images decided)' % (
    100 * single.mean(), 100 * std(single) / np.sqrt(n), np.count_nonzero(~np.isnan(first)), n))
print('Repeated trials (%.0f us): %.1f +- %.1f %%, median %g trials per image' % (
    1e6 * tau, 100 * trial_acc.mean(), 100 * std(trial_acc) / np.sqrt(n), np.median(n_trials)))

# %% Confusion matrix from the repeated trials (Fig. 3)
nc = classes.size
conf = np.zeros((nc, nc)); conf_se = np.zeros((nc, nc))   # standard error over the images of each class
for q in range(nc):
    named = first_click_race(clicks, kernel_class, np.full(n, classes[q]), tau, test.t_int)[1]   # share naming class q
    for c in range(nc):
        v = named[label == classes[c]]; conf[c, q] = v.mean(); conf_se[c, q] = std(v) / np.sqrt(v.size)
print('Confusion (rows: true class, columns: named class):'); print(np.round(conf, 3))
print('Largest standard error of an entry: %.3f' % conf_se.max())

# %% Mean rate of each kernel on each class (counts/ms)
row = [int(np.flatnonzero(test.test_mask == m)[0]) for m in test.selected_mask]
rk = test.rate_recorded[row, :]
for c in range(nc):
    print('Mean rates of the kernels naming %s on %ds: %s counts/ms' % (
        mat2str(classes), classes[c], mat2str(np.round(rk[:, label == classes[c]].mean(axis=1), 1))))

# %% Save per-image results and the confusion matrix
write_table(os.path.join(res, 'three_class_order3_images.csv'), [
    ('mnist_index', test.mnist_index), ('label', label), ('single_shot_class', first),
    ('trial_accuracy', trial_acc), ('n_trials', n_trials)])
write_table(os.path.join(res, 'three_class_order3_confusion.csv'),
            [('named_%d' % classes[q], conf[:, q]) for q in range(nc)],
            row_names=['true_%d' % c for c in classes])
