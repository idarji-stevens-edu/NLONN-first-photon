"""Acquisitions flagged by the reference kernel (Appendix C)
An acquisition is flagged when the interpolated reference lies beyond +-15 % of the run's start.
Port of code/reference_drift_flags.m (prints only)."""
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from first_click_race import first_click_race  # noqa: E402
from load_clicks import load_clicks  # noqa: E402
from matlab_compat import load_mat  # noqa: E402

names = ['three_class_order1', 'three_class_order2', 'three_class_order3', 'ten_class_order2']
tau = 100e-6

for name in names:
    folder = os.path.join('..', 'data', name)
    ref = load_mat(os.path.join(folder, 'references.mat'))
    test = load_mat(os.path.join(folder, 'test.mat'))
    n_fail = np.count_nonzero(ref.ref_ok == 0)
    n_train = np.count_nonzero(ref.flagged_tomography) + np.count_nonzero(ref.flagged_library)
    n_tr_all = ref.flagged_tomography.size + ref.flagged_library.size

    # accuracy with and without the test images a flagged acquisition touches
    clicks, kernel_class = load_clicks(folder, test.classes.size)
    first = first_click_race(clicks, kernel_class, test.label, tau, test.t_int)[0]
    one = (first == test.label).astype(float)
    hit = np.any(np.atleast_2d(ref.flagged_test), axis=0)
    print('%s: references failed %d | test flagged %d of %d acquisitions (%d images) | training %d of %d | single shot %.2f %% -> %.2f %% without them' % (
        name, n_fail, np.count_nonzero(ref.flagged_test), ref.flagged_test.size, np.count_nonzero(hit), n_train, n_tr_all,
        100 * one.mean(), 100 * one[~hit].mean()))
