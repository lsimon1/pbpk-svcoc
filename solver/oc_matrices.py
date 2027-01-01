"""
Orthogonal Collocation matrix builder — numerically stable implementation.

Uses barycentric Lagrange interpolation (Trefethen 2000, Spectral Methods in
MATLAB, Program 4) instead of the Vandermonde/monomial approach, which becomes
ill-conditioned (~10^180 condition number) when x[0]=0.

Produces identical mathematical results to the Mathematica formulation:
  - N1 interior Legendre-Gauss points on (0,1) plus endpoints 0 and 1
  - First-derivative matrix A and second-derivative matrix B
  - Same matrices applied to all PDE layers (scaled by 1/h and 1/h^2)
"""

import numpy as np
from scipy.special import roots_legendre


def build_oc_matrices(N1: int = 8):
    """
    Build orthogonal collocation matrices using barycentric Lagrange formula.

    Parameters
    ----------
    N1 : int
        Number of interior collocation points (Mathematica default = 8).

    Returns
    -------
    x  : ndarray (N2,)    collocation points in [0, 1]
    A  : ndarray (N2, N2) first-derivative matrix
    B  : ndarray (N2, N2) second-derivative matrix
    N2 : int              total nodes = N1 + 2
    """
    N2 = N1 + 2

    # Interior Legendre-Gauss points mapped to [0, 1]
    xi, _ = roots_legendre(N1)
    xi_01 = np.sort((xi + 1.0) / 2.0)

    # Full node set: left endpoint, N1 interior, right endpoint
    x = np.concatenate([[0.0], xi_01, [1.0]])

    # Barycentric weights: w[j] = 1 / prod_{k≠j} (x[j] - x[k])
    w = np.ones(N2)
    for j in range(N2):
        for k in range(N2):
            if k != j:
                w[j] *= (x[j] - x[k])
    w = 1.0 / w

    # First-derivative matrix (Berrut & Trefethen 2004)
    # A[i,k] = (w[k]/w[i]) / (x[i]-x[k])  for i≠k
    # A[i,i] = -sum_{k≠i} A[i,k]           (row-sum = 0 for constants)
    A = np.zeros((N2, N2))
    for i in range(N2):
        for k in range(N2):
            if i != k:
                A[i, k] = (w[k] / w[i]) / (x[i] - x[k])
        A[i, i] = -np.sum(A[i, :])

    # Second-derivative matrix (Trefethen 2000, eq. after Program 4)
    # B[i,k] = 2*A[i,k]*(A[i,i] - 1/(x[i]-x[k]))  for i≠k
    # B[i,i] = -sum_{k≠i} B[i,k]
    B = np.zeros((N2, N2))
    for i in range(N2):
        for k in range(N2):
            if i != k:
                B[i, k] = 2.0 * A[i, k] * (A[i, i] - 1.0 / (x[i] - x[k]))
        B[i, i] = -np.sum(B[i, :])

    return x, A, B, N2


def interior_slice(N2: int):
    """Return slice object for the interior nodes (excludes boundaries)."""
    return slice(1, N2 - 1)
