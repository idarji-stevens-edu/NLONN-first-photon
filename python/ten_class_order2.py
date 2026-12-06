"""All ten digits with kernels from the 6 HG modes of order <= 2 (Sec. V B)
Port of code/ten_class_order2.m; writes ../results_python/."""
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from first_click_race import first_click_race  # noqa: E402
from load_clicks import load_clicks  # noqa: E402
from matlab_compat import load_mat, std, write_table  # noqa: E402

res = os.path.join('..', 'results_python'); os.makedirs(res, exist_ok=True)
folder = os.path.join('..', 'data', 'ten_class_order2')
test = load_mat(os.path.join(folder, 'test.mat'))
tau = 100e-6

clicks, kernel_class = load_clicks(folder, test.classes.size)
first, trial_acc, _ = first_click_race(clicks, kernel_class, test.label, tau, test.t_int)
one = (first == test.label).astype(float); n = one.size
print('Ten classes, %d test images: single shot %.1f +- %.1f %%, repeated trials %.1f +- %.1f %%' % (
    n, 100 * one.mean(), 100 * std(one) / np.sqrt(n), 100 * trial_acc.mean(), 100 * std(trial_acc) / np.sqrt(n)))
write_table(os.path.join(res, 'ten_class_order2_images.csv'), [
    ('mnist_index', test.mnist_index), ('label', test.label), ('single_shot_class', first), ('trial_accuracy', trial_acc)])
