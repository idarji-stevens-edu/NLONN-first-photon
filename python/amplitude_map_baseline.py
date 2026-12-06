"""Single-photon amplitude-encoding baseline on the NLONN's split (Fischbacher & Sbaiz)
The photon reaches pixel k of the raw 28 x 28 digit with probability b_k / sum(b), and a lookup table
names the class assigned to that pixel (maximum a posteriori).
Training -> test: each pixel goes to the class with the largest mean photon probability over the
training images (equal priors, ties to the first class); an image scores the summed probability of the
pixels assigned to its class. Test-set fit: sum_k max_c P(c, k) over the scored images, as pixel_bound.m.
Port of code/amplitude_map_baseline.m; writes ../results_python/nlonn_split/amplitude_map_baseline.csv."""
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from matlab_compat import load_mat, mat2str, std  # noqa: E402

out = os.path.join('..', 'results_python', 'nlonn_split'); os.makedirs(out, exist_ok=True)
folder = os.path.join('..', 'data', 'three_class_order3')
mn = load_mat(os.path.join('..', 'data', 'mnist', 'MNIST.mat'))
tom = load_mat(os.path.join(folder, 'tomography.mat'))
lib = load_mat(os.path.join(folder, 'library.mat'))
test = load_mat(os.path.join(folder, 'test.mat'))
classes = test.classes.ravel()
Xtr = mn.training.images.reshape(784, -1, order='F'); ytr = mn.training.labels.ravel()
Xte = mn.test.images.reshape(784, -1, order='F'); yte = mn.test.labels.ravel()
Wtr = Xtr / Xtr.sum(axis=0); Wte = Xte / Xte.sum(axis=0)    # each image's photon distribution over pixels


def score(W, y, d):
    """Per-image probability of a correct decision."""
    return np.sum(W * (d[:, None] == y[None, :]), axis=0)


def fit(W, y, c):
    """sum_k max_c P(c, k)."""
    return np.sum(np.max(W @ (y[:, None] == c[None, :]).astype(float), axis=1)) / y.size


def pixel_rule(W, y, classes):
    """Class of each pixel: largest mean photon probability over the training images of each class."""
    m = np.column_stack([W[:, y == c].mean(axis=1) for c in classes])
    return classes[np.argmax(m, axis=1)]


# %% Check against Eq. (A1)
g10 = fit(Wte, yte, np.arange(10))
print('Check: ten classes, test-set fit on all %d test images = %.2f %% (expected 22.96 %%)' % (yte.size, 100 * g10))
assert abs(g10 - 0.2296) < 5e-5

# %% The NLONN's images: 150 training digits (tomography digits are among the library's) and 450 test images
ix = lambda v: v.astype(int) - 1   # noqa: E731  (1-based MNIST indices -> 0-based)
assert np.array_equal(ytr[ix(tom.mnist_index)], tom.label), 'tomography labels disagree with MNIST'
assert np.array_equal(ytr[ix(lib.mnist_index)], lib.label), 'library labels disagree with MNIST'
assert np.array_equal(yte[ix(test.mnist_index)], test.label), 'test labels disagree with MNIST'
inr = np.unique(np.concatenate([ix(tom.mnist_index), ix(lib.mnist_index)]))
assert inr.size == 150 and np.all(np.isin(tom.mnist_index, lib.mnist_index))
i450 = ix(test.mnist_index)
print('Training digits: %d unique (per class %s); test images: %d (per class %s)' % (
    inr.size, mat2str([np.count_nonzero(ytr[inr] == c) for c in classes]), i450.size,
    mat2str([np.count_nonzero(yte[i450] == c) for c in classes])))

# %% Four splits
W450 = Wte[:, i450]; y450 = yte[i450]; Wnn = Wtr[:, inr]; ynn = ytr[inr]
k_tr = np.isin(ytr, classes); k_te = np.isin(yte, classes)
W3 = Wtr[:, k_tr]; y3 = ytr[k_tr]; Wt3 = Wte[:, k_te]; yt3 = yte[k_te]
V = [('like_to_like', 'NLONN training images (150 unique) -> 450 test', Wnn, ynn, W450, y450),
     ('all_to_450', 'all 2/4/7 training images -> 450 test [plotted]', W3, y3, W450, y450),
     ('fit_450', '450 test images as training and test (test-set fit)', W450, y450, W450, y450),
     ('all_to_all', 'all 2/4/7 training images -> all 3,042 test', W3, y3, Wt3, yt3)]
with open(os.path.join(out, 'amplitude_map_baseline.csv'), 'w', newline='') as fid:
    fid.write('variant,description,n_train,n_test,test_acc,test_se,train_acc\n')
    for key, desc, Wa, ya, Wb, yb in V:
        if key == 'fit_450':
            acc = fit(Wb, yb, classes); se = np.nan; acc_tr = acc
        else:
            d = pixel_rule(Wa, ya, classes); s = score(Wb, yb, d)
            acc = s.mean(); se = std(s) / np.sqrt(s.size); acc_tr = score(Wa, ya, d).mean()
        print('%-13s %-54s training %5d, test %4d: test %6.2f %% (on its training images %6.2f %%)' % (
            key, desc, ya.size, yb.size, 100 * acc, 100 * acc_tr))
        fid.write('%s,"%s",%d,%d,%.4f,%s,%.4f\n' % (key, desc, ya.size, yb.size, 100 * acc,
                                                    'NaN' if np.isnan(se) else '%.4f' % (100 * se), 100 * acc_tr))
