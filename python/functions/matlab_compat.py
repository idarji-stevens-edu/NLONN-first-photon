"""MATLAB equivalents used by the Python port: random stream, nearest-neighbour resize, discretize,
.mat loading and CSV writing/reading in the format of MATLAB's writetable."""
import csv
import types

import numpy as np
import scipy.io


class RandStream:
    """RandStream('mt19937ar', 'Seed', seed). rand, randperm and randi return MATLAB's numbers exactly;
    randn does not (MATLAB draws normals by a ziggurat), so every draw after a randn differs from MATLAB's."""

    def __init__(self, seed):
        self.rs = np.random.RandomState(seed)

    def rand(self, *shape):
        return self.rs.random_sample(int(np.prod(shape))).reshape(shape, order='F')

    def randperm(self, n):
        """Random permutation of 0..n-1 (MATLAB's randperm(rs, n) minus 1)."""
        return np.argsort(self.rand(n), kind='stable')

    def randi(self, n):
        """Random integer in 1..n, as MATLAB's randi(rs, n)."""
        return int(np.ceil(n * self.rand(1)[0]))

    def randn(self, *shape):
        return self.rs.standard_normal(int(np.prod(shape))).reshape(shape, order='F')


def imresize_nearest(A, shape):
    """imresize(A, shape, 'nearest') for a 2-D array."""
    def index(n_in, n_out):
        u = np.arange(1, n_out + 1) * n_in / n_out + 0.5 * (1 - n_in / n_out)
        return np.clip(np.floor(u + 0.5).astype(int), 1, n_in) - 1
    return A[np.ix_(index(A.shape[0], shape[0]), index(A.shape[1], shape[1]))]


def discretize(x, edges):
    """discretize(x, edges): bin number (1-based) with edges[i-1] <= x < edges[i]."""
    return np.searchsorted(edges, x, side='right')


def std(x, axis=None):
    """MATLAB's std (normalised by n - 1)."""
    return np.std(x, axis=axis, ddof=1)


def top_eigenvector(A):
    """eigs(A, 1) for a Hermitian positive semidefinite A (the phase of the vector may differ)."""
    return np.linalg.eigh(A)[1][:, -1]


def _convert(v):
    if isinstance(v, scipy.io.matlab.mat_struct):
        return types.SimpleNamespace(**{f: _convert(getattr(v, f)) for f in v._fieldnames})
    if isinstance(v, np.ndarray) and v.dtype != object and v.dtype.kind in 'iub':
        return v.astype(float)
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return float(v)
    return v


def load_mat(path, *names):
    """load(path): the variables as attributes; numbers as double, as MATLAB's double()."""
    m = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False,
                         variable_names=list(names) if names else None)
    return types.SimpleNamespace(**{k: _convert(v) for k, v in m.items() if not k.startswith('__')})


def _fmt(v):
    if isinstance(v, str):
        return '"' + v.replace('"', '""') + '"' if (' ' in v or ',' in v or '"' in v) else v
    v = float(v)
    if np.isnan(v):
        return 'NaN'
    if np.isinf(v):
        return 'Inf' if v > 0 else '-Inf'
    return '%.15g' % v


def write_table(path, columns, row_names=None):
    """writetable: columns is a list of (name, values); row_names adds a first column 'Row'."""
    names = [c[0] for c in columns]
    cols = [list(c[1]) if not np.isscalar(c[1]) else [c[1]] for c in columns]
    with open(path, 'w', newline='') as f:
        f.write(','.join((['Row'] if row_names is not None else []) + names) + '\n')
        for i in range(len(cols[0])):
            row = ([row_names[i]] if row_names is not None else []) + [_fmt(c[i]) for c in cols]
            f.write(','.join(row) + '\n')


def write_matrix(path, M):
    """writematrix: numbers only, no header."""
    with open(path, 'w', newline='') as f:
        for r in np.atleast_2d(M):
            f.write(','.join(_fmt(v) for v in r) + '\n')


def read_table(path):
    """readtable: a namespace of columns, numeric where every entry parses as a number."""
    with open(path, newline='') as f:
        rows = list(csv.reader(f))
    out = {}
    for j, name in enumerate(rows[0]):
        col = [r[j] for r in rows[1:]]
        try:
            out[name] = np.array([float(v) for v in col])
        except ValueError:
            out[name] = col
    return types.SimpleNamespace(**out)


def mat2str(x):
    """mat2str for a number, vector or matrix."""
    a = np.asarray(x, dtype=float)
    if a.size == 1:
        return _fmt(a.item())
    a = np.atleast_2d(a)
    return '[' + ';'.join(' '.join(_fmt(v) for v in r) for r in a) + ']'


def ismember_pos(a, b):
    """[~, pos] = ismember(a, b), 0-based (-1 where a is not in b; the first occurrence in b)."""
    a = np.asarray(a).ravel(); b = np.asarray(b).ravel()
    first = {}
    for k, v in enumerate(b.tolist()):
        first.setdefault(v, k)
    return np.array([first.get(v, -1) for v in a.tolist()], dtype=int)
