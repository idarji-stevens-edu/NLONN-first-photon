"""Accuracy against the highest pump-mode order, digits 2, 4, 7 (Sec. V A, Fig. 5)
Each experiment scored as the main result: one kernel per class, recorded clicks.
Port of code/accuracy_vs_mode_order.m; writes ../results_python/."""
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from first_click_race import first_click_race  # noqa: E402
from load_clicks import load_clicks  # noqa: E402
from matlab_compat import load_mat, std, write_table  # noqa: E402

res = os.path.join('..', 'results_python'); os.makedirs(res, exist_ok=True)
names = ['three_class_order1', 'three_class_order2', 'three_class_order3']
max_order = [1, 2, 3]
n_modes = [3, 6, 10]
tau = 100e-6

single_acc = np.zeros(3); single_se = np.zeros(3); trial_acc = np.zeros(3); trial_se = np.zeros(3)
for k in range(3):
    folder = os.path.join('..', 'data', names[k])
    test = load_mat(os.path.join(folder, 'test.mat'))
    clicks, kernel_class = load_clicks(folder, test.classes.size)
    first, acc_i, _ = first_click_race(clicks, kernel_class, test.label, tau, test.t_int)
    one = (first == test.label).astype(float); n = one.size
    single_acc[k] = 100 * one.mean();   single_se[k] = 100 * std(one) / np.sqrt(n)
    trial_acc[k] = 100 * acc_i.mean(); trial_se[k] = 100 * std(acc_i) / np.sqrt(n)
    print('Order <= %d (%d modes): single shot %.1f +- %.1f %%, repeated trials %.1f +- %.1f %% (%d images)' % (
        max_order[k], n_modes[k], single_acc[k], single_se[k], trial_acc[k], trial_se[k], n))
write_table(os.path.join(res, 'accuracy_vs_mode_order.csv'), [
    ('max_order', max_order), ('n_modes', n_modes), ('single_shot', single_acc), ('single_shot_se', single_se),
    ('trials', trial_acc), ('trials_se', trial_se)])
