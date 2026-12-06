import numpy as np


def kernel_rates(C, M):
    """KERNEL_RATES  Predicted rate of each kernel on each digit, q_j(i) = c_j.' M_i conj(c_j).
    C: d x K kernels; M: d x d x n."""
    return np.maximum(np.real(np.einsum('aj,abi,bj->ji', C, M, np.conj(C))), 0)
