"""Constants of the ideal NLONN model: crystal indices, fiber-mode waist, phase mismatch (Sec. III A, Appendix B)
Port of code/crystal_model.m (prints only)."""
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from crystal_index import crystal_index  # noqa: E402
from crystal_kernels import crystal_kernels  # noqa: E402
from lit_pixel_basis import signal_illumination  # noqa: E402
from model_params import model_params  # noqa: E402

p = model_params()

# %% Refractive indices at 40 C (Sellmeier fit) and the fiber mode's waist in the crystal
print('Crystal index: %.4f pump, %.4f signal, %.4f sum frequency' % (
    crystal_index(p.lambda_p, 40), crystal_index(p.lambda_s, 40), crystal_index(p.lambda_f, 40)))
w_coll = p.lambda_f * p.coupler_f / (np.pi * p.fiber_mfd / 2)
print('Fiber mode in the crystal: waist %.1f um' % (1e6 * p.lambda_f * p.lens_f2 / (np.pi * w_coll)))

# %% Phase mismatch at which HG00 converts a blank signal best
g = signal_illumination(p)
p.basis_order = 1                                    # HG00 only


def rate_at(dk):
    p.delta_k = dk
    return abs(g @ np.conj(crystal_kernels(p)[0][:, 0])) ** 2


dk = np.arange(0, 151, 5.0); rate = np.array([rate_at(v) for v in dk])
q = int(np.argmax(rate)); fine = dk[q] - 5 + 0.5 * np.arange(21); rf = np.array([rate_at(v) for v in fine])
c = np.polyfit(fine - dk[q], rf / rf.max(), 2)       # parabola through the peak
print('HG00 rate peaks at delta_k = %.1f /m; at delta_k = 0 it is %.2f of the peak' % (
    dk[q] - c[1] / (2 * c[0]), rate[0] / rf.max()))
