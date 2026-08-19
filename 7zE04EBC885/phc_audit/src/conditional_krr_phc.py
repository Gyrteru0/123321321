"""Independent implementation of PHC quotient layer vs conditional KRR.

All linear algebra is numpy float64. No torch. This is a clean-room check
of the *mapping*, not a port of MultiShellQuotientLayer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


Array = np.ndarray


# ---------------------------------------------------------------------------
# Kernels  (convention A / articles 1,2,4 / Gate-1 kernels.py)
# phi is a function of r = ||x-y||.  TPS = r^2 log r = 0.5 m log m.
# ---------------------------------------------------------------------------

def tps_phi(r: Array) -> Array:
    r = np.asarray(r, dtype=np.float64)
    m = r * r
    out = np.zeros_like(m)
    mask = m > 0.0
    out[mask] = 0.5 * m[mask] * np.log(m[mask])
    return out


def softtps_phi(r: Array, eps: float = 0.1) -> Array:
    r = np.asarray(r, dtype=np.float64)
    t = r * r + eps * eps
    return 0.5 * t * np.log(t)


def gaussian_phi(r: Array, lengthscale: float = 1.0) -> Array:
    r = np.asarray(r, dtype=np.float64)
    return np.exp(-(r * r) / (lengthscale ** 2))


def matern32_phi(r: Array, lengthscale: float = 1.0) -> Array:
    r = np.asarray(r, dtype=np.float64)
    z = np.sqrt(3.0) * r / lengthscale
    return (1.0 + z) * np.exp(-z)


KERNELS: dict[str, Callable[[Array], Array]] = {
    "tps": tps_phi,
    "softtps0.1": lambda r: softtps_phi(r, 0.1),
    "gaussian": gaussian_phi,
    "matern32": matern32_phi,
}


def pairwise_r(X: Array, Y: Array) -> Array:
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    xx = np.sum(X * X, axis=1)[:, None]
    yy = np.sum(Y * Y, axis=1)[None, :]
    d2 = np.maximum(xx + yy - 2.0 * X @ Y.T, 0.0)
    return np.sqrt(d2)


def kernel_matrix(phi: Callable[[Array], Array], X: Array, Y: Array) -> Array:
    return phi(pairwise_r(X, Y))


# ---------------------------------------------------------------------------
# Geometries
# ---------------------------------------------------------------------------

def hyperoct_centers(n: int, radii: list[float] | None = None) -> Array:
    """Apex + signed axis shells. radii=None -> single shell of radius 1."""
    if radii is None:
        radii = [1.0]
    blocks = [np.zeros((1, n))]
    eye = np.eye(n)
    for s in radii:
        blocks.append(-float(s) * eye)
        blocks.append(float(s) * eye)
    return np.vstack(blocks)


def random_centers(n: int, n_pts: int, rng: np.random.Generator) -> Array:
    C = rng.standard_normal((n_pts, n))
    C[0] = 0.0
    return C


# ---------------------------------------------------------------------------
# Affine / quotient geometry on a fixed constellation
# ---------------------------------------------------------------------------

def affine_P(C: Array) -> Array:
    """P = [1, C], shape (N, n+1)."""
    N = C.shape[0]
    P = np.ones((N, C.shape[1] + 1), dtype=np.float64)
    P[:, 1:] = C
    return P


def orthonormal_nullspace(P: Array) -> Array:
    """Q with Q^T P = 0, Q^T Q = I. Columns span null(P^T)."""
    # QR of P, then complete via SVD of (I - QQ_P)
    N, k = P.shape
    q_p, _ = np.linalg.qr(P, mode="reduced")
    # nullspace of q_p^T : SVD of (I - q_p q_p^T) or of q_p^T
    u, s, vh = np.linalg.svd(np.eye(N) - q_p @ q_p.T, full_matrices=False)
    rank = int(np.sum(s > 1e-10))
    Q = u[:, : rank]
    # re-orthonormalize
    Q, _ = np.linalg.qr(Q, mode="reduced")
    return Q


def p_of(x: Array) -> Array:
    """Affine features of query points: (B, n+1)."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    out = np.ones((x.shape[0], x.shape[1] + 1), dtype=np.float64)
    out[:, 1:] = x
    return out


@dataclass
class QuotientLayer:
    C: Array
    phi: Callable[[Array], Array]
    P: Array
    Q: Array
    K: Array
    K_Q: Array
    PTP_inv: Array
    B_P: Array  # (n+1, q) = (P^T P)^{-1} P^T K Q

    @classmethod
    def build(cls, C: Array, phi: Callable[[Array], Array]) -> "QuotientLayer":
        C = np.asarray(C, dtype=np.float64)
        P = affine_P(C)
        Q = orthonormal_nullspace(P)
        K = kernel_matrix(phi, C, C)
        K_Q = Q.T @ K @ Q
        PTP = P.T @ P
        PTP_inv = np.linalg.inv(PTP)
        B_P = PTP_inv @ (P.T @ K @ Q)
        return cls(C=C, phi=phi, P=P, Q=Q, K=K, K_Q=K_Q, PTP_inv=PTP_inv, B_P=B_P)

    @property
    def n(self) -> int:
        return self.C.shape[1]

    @property
    def N(self) -> int:
        return self.C.shape[0]

    @property
    def qdim(self) -> int:
        return self.Q.shape[1]

    def H_A(self, X: Array) -> Array:
        return p_of(X)

    def H_Z(self, X: Array) -> Array:
        """Quotient features WITH mandatory correction, before K_Q^{-1}.

        Hraw(x) = k(x,C) Q - p(x)^T (P^T P)^{-1} P^T K Q
        Predictor uses Hraw K_Q^{-1} Z.
        """
        kxc = kernel_matrix(self.phi, X, self.C)
        return kxc @ self.Q - p_of(X) @ self.B_P

    def forward(self, X: Array, A: Array, Z: Array) -> Array:
        """F(x) = p(x)^T A + Hraw(x) K_Q^{-1} Z."""
        KQinv_Z = np.linalg.solve(self.K_Q, Z)
        return self.H_A(X) @ A + self.H_Z(X) @ KQinv_Z

    def nodal_from_AZ(self, A: Array, Z: Array) -> Array:
        return self.P @ A + self.Q @ Z

    def AZ_from_nodal(self, Y: Array) -> tuple[Array, Array]:
        A = self.PTP_inv @ (self.P.T @ Y)
        Z = self.Q.T @ (Y - self.P @ A)
        return A, Z


# ---------------------------------------------------------------------------
# Empirical residual kernel of Takhanov-Assylbekov (arxiv:2605.26067)
# Π_P is L2(P) projection onto F = Π_1, P = empirical uniform on SITES.
# ---------------------------------------------------------------------------

def empirical_affine_projector(sites: Array) -> Array:
    """Π = P (P^T P)^{-1} P^T on vectors attached to `sites`."""
    P = affine_P(sites)
    return P @ np.linalg.inv(P.T @ P) @ P.T


def residual_kernel_on_sites(phi: Callable[[Array], Array], sites: Array) -> Array:
    """K_P restricted to the measure-support sites (empirical P).

    Equals (I-Π) K (I-Π).
    """
    K = kernel_matrix(phi, sites, sites)
    Pi = empirical_affine_projector(sites)
    I = np.eye(sites.shape[0])
    return (I - Pi) @ K @ (I - Pi)


def residual_kernel_offnode(
    phi: Callable[[Array], Array],
    sites: Array,
    X: Array,
    Y: Array,
) -> Array:
    """K_P(x, y) for query clouds X, Y, residualized w.r.t. empirical measure on sites.

    K_P(x,y) = K(x,y) - Π[K(x,·)](y) - Π[K(·,y)](x) + ΠΠ[K](x,y)
    with Πg(z) = p(z)^T (P^T P)^{-1} P^T g_sites.
    """
    P = affine_P(sites)
    PTP_inv = np.linalg.inv(P.T @ P)
    K_ss = kernel_matrix(phi, sites, sites)
    K_xs = kernel_matrix(phi, X, sites)
    K_ys = kernel_matrix(phi, Y, sites)
    K_xy = kernel_matrix(phi, X, Y)
    pX = p_of(X)
    pY = p_of(Y)
    # Π[K(x,·)](y) = p(y)^T (P^TP)^{-1} P^T k(sites, x)
    # as matrix over (x in X, y in Y): pY @ PTP_inv @ P.T @ K_sx = pY @ PTP_inv @ P.T @ K_xs.T
    Pi_Ky_at_X = pX @ PTP_inv @ (P.T @ K_ys.T)  # (nX, nY)
    Pi_Kx_at_Y = pY @ PTP_inv @ (P.T @ K_xs.T)  # (nY, nX)
    PiPi = pX @ PTP_inv @ (P.T @ K_ss @ P) @ PTP_inv @ pY.T
    return K_xy - Pi_Kx_at_Y.T - Pi_Ky_at_X + PiPi


def cond_krr_fit_on_sites(
    phi: Callable[[Array], Array],
    sites: Array,
    y: Array,
    lam: float,
) -> tuple[Array, Array]:
    """Exact finite-sample conditional KRR when training sites = residualization sites.

    y = P A + residual; residual solved in residual kernel with ridge lam.
    Affine unpenalized. Returns (A, alpha) with alpha in R^N, P^T alpha = 0
    in the lam=0 interpolating case (approximately for lam>0 after residualization).

    Predictor: f(x) = p(x)^T A + k_P(x, sites) beta
    where (K_P + lam I) beta = (I-Π) y, and we take beta in range(I-Π).
    """
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    P = affine_P(sites)
    A = np.linalg.solve(P.T @ P, P.T @ y)
    r = y - P @ A
    KP = residual_kernel_on_sites(phi, sites)
    # KP lives in the (I-Π) subspace; add lam on that subspace
    N = sites.shape[0]
    Pi = empirical_affine_projector(sites)
    I = np.eye(N)
    # solve on residual subspace: use KP + lam (I-Π) + jitter Π to make invertible
    # then project solution
    M = KP + lam * (I - Pi) + 1e-12 * Pi
    beta = np.linalg.solve(M, r)
    beta = (I - Pi) @ beta
    return A, beta


def cond_krr_predict(
    phi: Callable[[Array], Array],
    sites: Array,
    A: Array,
    beta: Array,
    X: Array,
) -> Array:
    KP_xs = residual_kernel_offnode(phi, sites, X, sites)
    return p_of(X) @ A + KP_xs @ beta


def phc_native_fit_on_centers(
    layer: QuotientLayer,
    y: Array,
    lam: float,
) -> tuple[Array, Array]:
    """Fit PHC on centers: A unpenalized, Z with native penalty lam Z^T K_Q^{-1} Z.

    When X_train = C this is the Q2/native estimator.
    For lam=0: interpolates Y on centers (in the range of the package).
    For lam>0: (K_Q + lam I) (K_Q^{-1} Z) = Q^T (y - P A) wait.

    Native objective on residual:
      min_Z  ||r - Hraw(C) K_Q^{-1} Z||^2 + lam Z^T K_Q^{-1} Z
    On centers: Hraw(C) = (K Q - P B_P) = (I-Π) K Q = Q K_Q
    so Hraw(C) K_Q^{-1} Z = Q Z.
    Residual r = (I-Π) y, A = (P^TP)^{-1} P^T y.
    ||Q Z - r||^2 + lam Z^T K_Q^{-1} Z
    Q^T Q = I, r = Q (Q^T y) after affine removal so r = Q Z* with Z* = Q^T y_res.
    Then (I + lam K_Q^{-1}) Z = Z*  =>  (K_Q + lam I) K_Q^{-1} Z = Z*
    => Z = K_Q (K_Q + lam I)^{-1} Z*.
    """
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    A, Zstar = layer.AZ_from_nodal(y)
    if lam == 0.0:
        return A, Zstar
    # Z = K_Q (K_Q + lam I)^{-1} Zstar
    KQ = layer.K_Q
    Z = KQ @ np.linalg.solve(KQ + lam * np.eye(KQ.shape[0]), Zstar)
    return A, Z


def min_eig_sym(M: Array) -> float:
    ev = np.linalg.eigvalsh((M + M.T) * 0.5)
    return float(ev[0])


def rel_err(a: Array, b: Array) -> float:
    num = np.linalg.norm(a - b)
    den = np.linalg.norm(b)
    return float(num / den if den > 0 else num)
