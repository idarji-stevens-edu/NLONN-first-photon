"""Tomography, coherence and kernel design of the main result (Appendix B; Figs. 7, 8, 9a)
Port of code/tomography_and_design.m; writes ../results_python/. The designs use numpy's random starts and
scipy's BFGS in place of MATLAB's randn and fminunc, so the design numbers differ slightly (see README)."""
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'functions')
from design_kernels import design_kernels  # noqa: E402
from kernel_rates import kernel_rates  # noqa: E402
from matlab_compat import load_mat, mat2str, write_matrix  # noqa: E402
from normalise_responses import normalise_responses  # noqa: E402
from response_matrices import response_matrices  # noqa: E402

folder = os.path.join('..', 'data', 'three_class_order3')
tomo = load_mat(os.path.join(folder, 'tomography.mat'))
res = os.path.join('..', 'results_python'); os.makedirs(res, exist_ok=True)

# %% Response matrices of the training digits
M = response_matrices(tomo)                          # d x d x digits, Eq. (B3)
d = M.shape[0]; n = M.shape[2]; label = tomo.label
Mn = normalise_responses(M, 0)                       # positive part, unit trace
print('Tomography: %d masks on %d training digits, %d modes' % (tomo.rate.shape[0], n, d))

# %% Coherence: eigenvalues of each M_x / Tr M_x (Fig. 8)
ev = np.array([np.sort(np.real(np.linalg.eigvalsh((Mn[:, :, i] + Mn[:, :, i].conj().T) / 2)))[::-1] for i in range(n)])
print('Largest eigenvalue share: median %.3f (IQR %.3f-%.3f)' % (
    np.median(ev[:, 0]), np.percentile(ev[:, 0], 25, method='hazen'), np.percentile(ev[:, 0], 75, method='hazen')))
write_matrix(os.path.join(res, 'tomography_eigenvalues.csv'), np.column_stack([label, ev]))

# %% Class means of M_x / Tr M_x (Fig. 7)
a, b = np.meshgrid(np.arange(1, d + 1), np.arange(1, d + 1), indexing='ij')
T = []
for c in tomo.classes:
    Mc = Mn[:, :, label == c].mean(axis=2)
    T.append(np.column_stack([np.full(d ** 2, c), a.ravel(order='F'), b.ravel(order='F'),
                              np.real(Mc).ravel(order='F'), np.imag(Mc).ravel(order='F')]))
write_matrix(os.path.join(res, 'tomography_class_means.csv'), np.vstack(T))
write_matrix(os.path.join(res, 'tomography_modes.csv'), np.column_stack([np.arange(1, d + 1), tomo.mode_mn]))

# %% Kernel design at two floors (Fig. 9a)
H = []
for floor_level in (0, 0.01):
    C, w, dec, acc, history = design_kernels(M, label, 10, 4, 37, floor_level)
    print('Design with floor %.2f: predicted training accuracy %.1f %% (%d iterations)' % (floor_level, 100 * acc, history.shape[0]))
    H.append(np.column_stack([np.full(history.shape[0], floor_level), np.arange(1, history.shape[0] + 1), history]))
write_matrix(os.path.join(res, 'design_history.csv'), np.vstack(H))

# %% Measured against predicted rates of the designed library masks (Appendix B, Selection)
# class-mean rate relative to HG00: measured on the library digits, predicted from the tomography
lib = load_mat(os.path.join(folder, 'library.mat'))
test = load_mat(os.path.join(folder, 'test.mat'))
Mp = M.copy()
for i in range(n):                                   # positive part of each response matrix
    e, V = np.linalg.eigh((M[:, :, i] + M[:, :, i].conj().T) / 2)
    Mp[:, :, i] = V @ np.diag(np.maximum(e, 0)) @ V.conj().T
pred = kernel_rates(lib.mask_coeffs, Mp)             # library masks x training digits
kind = np.array(list(lib.mask_kind))
hg00 = int(np.flatnonzero((kind == 'single') & (lib.mask_mode == 1))[0])
ratio = np.zeros((lib.rate.shape[0], lib.classes.size))
for q, c in enumerate(lib.classes):
    p = pred[:, label == c].mean(axis=1); p = p / p[hg00]
    m = lib.rate[:, lib.label == c].mean(axis=1); m = m / m[hg00]
    ratio[:, q] = m / p
r = ratio[kind == 'designed', :]
print('Designed masks, measured / predicted class-mean rate (rel. HG00): %.2f-%.2f, median %.2f' % (r.min(), r.max(), np.median(r)))
for k in range(test.selected_mask.size):
    print('Kernel naming %d (mask %d): %s on classes %s' % (
        test.selected_class[k], test.selected_mask[k], mat2str(np.round(ratio[int(test.selected_mask[k]) - 1], 2)),
        mat2str(lib.classes)))
