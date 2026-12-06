"""NLONN against linear optics on the same 450 test images (Sec. IV B, Fig. 4)
Reads the per-image results of the other scripts; margins are paired per image, +- 1 standard error.
Port of code/comparison_margins.m; reads and writes ../results_python/."""
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from matlab_compat import read_table, std, write_table  # noqa: E402

res = os.path.join('..', 'results_python')
nl = read_table(os.path.join(res, 'three_class_order3_images.csv'))
lf = read_table(os.path.join(res, 'lens_and_fixed_filter_images.csv'))
op = read_table(os.path.join(res, 'object_plane_layer_images.csv'))
fp = read_table(os.path.join(res, 'fourier_plane_layer_images.csv'))
mc = read_table(os.path.join(res, 'masked_camera_images.csv'))
assert all(np.array_equal(nl.mnist_index, t.mnist_index) for t in (lf, op, fp, mc)), 'different test images'

single = (nl.single_shot_class == nl.label).astype(float)   # one recorded photon per image
trials = nl.trial_accuracy
n = single.size
se = lambda v: std(v) / np.sqrt(v.size)   # noqa: E731

names = ['lens', 'fixed_pi_filter', 'object_plane_layer', 'fourier_plane_layer', 'purity_mask', 'trained_mask']
lines = [lf.lens_camera, lf.fixed_filter, op.object_plane_layer, fp.fourier_plane_layer, mc.purity_mask, mc.trained_mask]
print('NLONN: single shot %.1f +- %.1f %%, repeated trials %.1f +- %.1f %% (%d images)' % (
    100 * single.mean(), 100 * se(single), 100 * trials.mean(), 100 * se(trials), n))
for name, c in zip(names, lines):
    print('%-20s %5.1f %% | NLONN - line: single shot %+5.1f +- %.1f pp, trials %+5.1f +- %.1f pp' % (
        name, 100 * c.mean(), 100 * np.mean(single - c), 100 * se(single - c), 100 * np.mean(trials - c), 100 * se(trials - c)))

# %% Fig. 4 data, with the ideal NLONN (ten modes, all 3042 test images; run ideal_nlonn.py first)
ideal = read_table(os.path.join(res, 'ideal_nlonn_orders.csv'))
line = names[:5] + ['nlonn_trials', 'nlonn_single_shot', 'ideal_nlonn']
acc = list(100 * np.array([c.mean() for c in lines[:5]] + [trials.mean(), single.mean()])) + \
    [float(ideal.accuracy[ideal.max_order == 3][0])]
err = [0] * 5 + [100 * se(trials), 100 * se(single), 0]
measured = [0] * 5 + [1, 1, 0]
write_table(os.path.join(res, 'comparison.csv'), [('line', line), ('acc', acc), ('err', err), ('measured', measured)])
