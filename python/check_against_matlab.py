"""Compare every CSV (and network_figure.mat) the Python port wrote (../results_python/) with the MATLAB file of the
same name (../results/).
For each file: the largest absolute difference of each numeric column, and whether text columns agree.
A file passes when every numeric difference is within its tolerance (in the CSV's own units) and the text agrees;
files whose models are trained from random starts or by a different optimiser (see README) compare only numbers.
Usage: python check_against_matlab.py [file ...]   (default: every CSV in ../results_python/)."""
import os
import sys

import numpy as np
import scipy.io

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from matlab_compat import read_table  # noqa: E402

M_DIR = os.path.join('..', 'results'); P_DIR = os.path.join('..', 'results_python')

# Tolerance on the numbers of each file (a number, or a dict per column, unlisted columns EXACT);
# files not listed use EXACT (floating-point agreement).
EXACT = 1e-9
TOL = {
    # optimised from MATLAB's random draws (randn), which numpy cannot reproduce; tolerance in percentage points
    # (or in accuracy fractions for the *_training.csv histories)
    'object_plane_layer_images.csv': {'object_plane_layer': 0.05}, 'object_plane_layer_training.csv': 0.005,
    'fourier_plane_layer_images.csv': {'fourier_plane_layer': 0.05}, 'fourier_plane_layer_training.csv': 0.005,
    'comparison.csv': {'acc': 0.5},
    # kernel design: random starts and fminunc (MATLAB) against BFGS (scipy)
    'design_history.csv': None,
    # deterministic optimisers on floating-point sums whose order differs between MATLAB and numpy
    'ideal_nlonn_orders.csv': 1e-6, 'ideal_nlonn_training.csv': 1e-6, 'photon_number.csv': 1e-6,
    'confusion_photons10.csv': 1e-9,
    # trained mask: greedy pixel search and Adam in single precision; MATLAB's and numpy's BLAS sum in a different
    # order, so near-ties pick different pixels (per-image accuracy fractions)
    'masked_camera_images.csv': {'trained_mask': 0.05},
    'full_training/ideal_nlonn_orders_all.csv': 1e-6, 'full_training/ideal_nlonn_training_all.csv': 1e-6,
    'full_training/photon_number_all.csv': 1e-6, 'full_training/ideal_nlonn_ten_class_orders_all.csv': 1e-6,
    'full_training/ten_class_all.csv': 1e-6, 'full_training/margins.csv': 0.05,
    'full_training/trained_mask_all.csv': 0.01,
    'nlonn_split/ideal_nlonn_150.csv': 1e-6,
    'nlonn_split/photon_number_150.csv': 1e-6,
}
NUMBERS_ONLY = {'design_history.csv'}


def files():
    out = []
    for root, _, names in os.walk(P_DIR):
        for f in sorted(names):
            if f.endswith('.csv') or f.endswith('.mat'):
                out.append(os.path.relpath(os.path.join(root, f), P_DIR).replace(os.sep, '/'))
    return sorted(out)


def compare(rel):
    m_path = os.path.join(M_DIR, rel); p_path = os.path.join(P_DIR, rel)
    if not os.path.isfile(m_path):
        return False, 'no MATLAB counterpart'
    tol = TOL.get(rel, EXACT)
    if rel.endswith('.mat'):
        a = scipy.io.loadmat(m_path); b = scipy.io.loadmat(p_path)
        keys = sorted(k for k in a if not k.startswith('__'))
        if keys != sorted(k for k in b if not k.startswith('__')):
            return False, 'variables differ'
        d = {k: (np.max(np.abs(np.asarray(a[k], complex) - np.asarray(b[k], complex))) if np.shape(a[k]) == np.shape(b[k]) else np.inf)
             for k in keys}
        return all(v <= tol for v in d.values()), '; '.join('%s %.2g' % (k, v) for k, v in d.items())
    if rel in ('tomography_eigenvalues.csv', 'tomography_class_means.csv', 'tomography_modes.csv', 'design_history.csv'):
        a = np.loadtxt(m_path, delimiter=','); b = np.loadtxt(p_path, delimiter=',')
        if a.shape != b.shape:
            return tol is None, 'shape %s (MATLAB) vs %s (Python)' % (a.shape, b.shape)
        d = np.max(np.abs(a - b), axis=0)
        ok = tol is None or bool(np.all(d <= tol))
        return ok, 'max |diff| per column: ' + ' '.join('%.2g' % v for v in d)
    A = read_table(m_path); B = read_table(p_path)
    if list(vars(A)) != list(vars(B)):
        return False, 'columns differ: %s vs %s' % (list(vars(A)), list(vars(B)))
    ok = True; parts = []
    for name in vars(A):
        a = getattr(A, name); b = getattr(B, name)
        if len(a) != len(b):
            return False, '%s: %d rows (MATLAB) vs %d (Python)' % (name, len(a), len(b))
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
            same_nan = np.array_equal(np.isnan(a), np.isnan(b))
            d = np.nanmax(np.abs(a - b)) if np.any(~np.isnan(a)) else 0.0
            t = tol.get(name, EXACT) if isinstance(tol, dict) else tol
            ok &= same_nan and (t is None or d <= t)
            parts.append('%s %.2g%s' % (name, d, '' if same_nan else ' (NaN differ)'))
        else:
            same = list(map(str, a)) == list(map(str, b))
            if rel not in NUMBERS_ONLY:
                ok &= same
            parts.append('%s %s' % (name, 'same' if same else 'differs'))
    return ok, '; '.join(parts)


if __name__ == '__main__':
    todo = sys.argv[1:] or files()
    n_fail = 0
    for rel in todo:
        ok, msg = compare(rel)
        tol = TOL.get(rel, EXACT)
        n_fail += not ok
        t = 'none' if tol is None else 'cols' if isinstance(tol, dict) else '%g' % tol
        print('%-4s %-48s tol %-7s %s' % ('ok' if ok else 'FAIL', rel, t, msg))
    print('%d of %d files within tolerance' % (len(todo) - n_fail, len(todo)))
