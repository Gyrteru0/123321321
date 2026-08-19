"""Algebraic and numerical checks: PHC quotient vs conditional KRR."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.conditional_krr_phc import (
    KERNELS,
    QuotientLayer,
    cond_krr_fit_on_sites,
    cond_krr_predict,
    empirical_affine_projector,
    hyperoct_centers,
    kernel_matrix,
    min_eig_sym,
    phc_native_fit_on_centers,
    random_centers,
    rel_err,
    residual_kernel_offnode,
    residual_kernel_on_sites,
)

KERNEL_NAMES = ["tps", "softtps0.1", "gaussian", "matern32"]
GEOMS = ["one_shell", "multi_narrow", "multi_wide", "random"]


def make_C(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "one_shell":
        return hyperoct_centers(n, [1.0])
    if kind == "multi_narrow":
        return hyperoct_centers(n, [0.5, 1.5])
    if kind == "multi_wide":
        return hyperoct_centers(n, [0.5, 1.1, 1.7] if n <= 6 else [0.6, 1.3, 2.0])
    if kind == "random":
        return random_centers(n, 2 * n + 3, rng)
    raise ValueError(kind)


@pytest.mark.parametrize("kname,geom", list(itertools.product(KERNEL_NAMES, GEOMS)))
def test_Q_orthogonal_to_P(kname, geom):
    rng = np.random.default_rng(0)
    C = make_C(geom, 5, rng)
    L = QuotientLayer.build(C, KERNELS[kname])
    assert np.linalg.norm(L.Q.T @ L.P) < 1e-12
    gram = L.Q.T @ L.Q
    assert rel_err(gram, np.eye(L.qdim)) < 1e-12


@pytest.mark.parametrize("kname,geom", list(itertools.product(KERNEL_NAMES, GEOMS)))
def test_KQ_positive_definite(kname, geom):
    rng = np.random.default_rng(1)
    C = make_C(geom, 5, rng)
    L = QuotientLayer.build(C, KERNELS[kname])
    evmin = min_eig_sym(L.K_Q)
    assert evmin > 1e-10, f"{kname}/{geom} min eig K_Q = {evmin}"


@pytest.mark.parametrize("kname,geom", list(itertools.product(KERNEL_NAMES, GEOMS)))
def test_residual_gram_equals_Q_KQ_QT(kname, geom):
    rng = np.random.default_rng(2)
    C = make_C(geom, 5, rng)
    L = QuotientLayer.build(C, KERNELS[kname])
    KP = residual_kernel_on_sites(KERNELS[kname], C)
    recon = L.Q @ L.K_Q @ L.Q.T
    assert rel_err(KP, recon) < 1e-10
    # residual gram PSD
    evmin = min_eig_sym(KP)
    assert evmin > -1e-10


@pytest.mark.parametrize("kname,geom", list(itertools.product(KERNEL_NAMES, GEOMS)))
def test_offnode_Hraw_equals_residual_row_times_Q(kname, geom):
    rng = np.random.default_rng(3)
    n = 5
    C = make_C(geom, n, rng)
    L = QuotientLayer.build(C, KERNELS[kname])
    X = rng.standard_normal((11, n)) * 0.4
    KP_xC = residual_kernel_offnode(KERNELS[kname], C, X, C)
    left = KP_xC @ L.Q
    right = L.H_Z(X)
    assert rel_err(left, right) < 1e-10


@pytest.mark.parametrize("kname,geom", list(itertools.product(KERNEL_NAMES, GEOMS)))
@pytest.mark.parametrize("lam", [0.0, 1e-2])
def test_XeqC_phc_equals_condkrr(kname, geom, lam):
    rng = np.random.default_rng(4)
    n = 5
    C = make_C(geom, n, rng)
    L = QuotientLayer.build(C, KERNELS[kname])
    y = rng.standard_normal((L.N, 1))
    A_phc, Z = phc_native_fit_on_centers(L, y, lam)
    A_ck, beta = cond_krr_fit_on_sites(KERNELS[kname], C, y, lam)
    X = rng.standard_normal((17, n)) * 0.55
    f_phc = L.forward(X, A_phc, Z)
    f_ck = cond_krr_predict(KERNELS[kname], C, A_ck, beta, X)
    assert rel_err(A_phc, A_ck) < 1e-8
    assert rel_err(f_phc, f_ck) < 1e-8
    # affine unpenalized: adding a polynomial to y changes only A
    pshift = L.P @ np.array([[0.3], [0.1], [-0.2], [0.05], [0.0], [0.0]][: L.P.shape[1]])
    y2 = y + pshift
    A2, Z2 = phc_native_fit_on_centers(L, y2, lam)
    assert rel_err(Z2, Z) < 1e-8


@pytest.mark.parametrize("kname", KERNEL_NAMES)
def test_XneqC_estimators_differ(kname):
    """Kill criterion: full cond-KRR on train sites is NOT the PHC center package."""
    rng = np.random.default_rng(5)
    n = 4
    C = hyperoct_centers(n, [1.0])
    L = QuotientLayer.build(C, KERNELS[kname])
    Xtr = rng.standard_normal((30, n)) * 0.7
    # target: smooth function
    ytr = np.sin(Xtr[:, :1]) + 0.3 * Xtr[:, 1:2]
    # PHC: project train labels onto package via least squares in native metric
    # Use inducing-style: not the same as cond-KRR on Xtr.
    # Cond-KRR on Xtr (sites = train):
    A_ck, beta = cond_krr_fit_on_sites(KERNELS[kname], Xtr, ytr, 1e-4)
    # PHC fit: least-squares of package to train pairs (not interpolation on C)
    HA = L.H_A(Xtr)
    HZ = L.H_Z(Xtr)  # then * KQ^{-1} Z
    # solve min || HA A + HZ u - y ||^2 + lam u^T K_Q u   with u = KQ^{-1} Z
    # skip ridge for a clear difference
    Phi = np.hstack([HA, HZ])
    coef, *_ = np.linalg.lstsq(Phi, ytr, rcond=None)
    A_phc = coef[: HA.shape[1]]
    u = coef[HA.shape[1] :]
    Z = L.K_Q @ u
    Xte = rng.standard_normal((20, n)) * 0.7
    f_phc = L.forward(Xte, A_phc, Z)
    f_ck = cond_krr_predict(KERNELS[kname], Xtr, A_ck, beta, Xte)
    gap = rel_err(f_phc, f_ck)
    assert gap > 1e-3, f"estimators unexpectedly close: {gap:.3e}"


@pytest.mark.parametrize("kname,geom", [("tps", "one_shell"), ("gaussian", "random")])
def test_augmented_saddle_matches_quotient_on_centers(kname, geom):
    rng = np.random.default_rng(6)
    C = make_C(geom, 4, rng)
    L = QuotientLayer.build(C, KERNELS[kname])
    y = rng.standard_normal((L.N, 1))
    A, Z = phc_native_fit_on_centers(L, y, 0.0)
    # nodal interpolation
    assert rel_err(L.nodal_from_AZ(A, Z), y) < 1e-10
    # off-node: augmented saddle
    N = L.N
    npoly = L.P.shape[1]
    M = np.zeros((N + npoly, N + npoly))
    M[:N, :N] = L.K
    M[:N, N:] = L.P
    M[N:, :N] = L.P.T
    rhs = np.zeros((N + npoly, 1))
    rhs[:N] = y
    sol = np.linalg.solve(M, rhs)
    lam = sol[:N]
    X = rng.standard_normal((9, L.n)) * 0.4
    f_aug = kernel_matrix(KERNELS[kname], X, C) @ lam + p_of_safe(X) @ sol[N:]
    f_q = L.forward(X, A, Z)
    assert rel_err(f_aug, f_q) < 1e-9


def p_of_safe(X):
    from src.conditional_krr_phc import p_of

    return p_of(X)


def test_native_seminorm_equality():
    rng = np.random.default_rng(7)
    C = hyperoct_centers(5, [1.0])
    L = QuotientLayer.build(C, KERNELS["tps"])
    Z = rng.standard_normal((L.qdim, 1))
    w = np.linalg.solve(np.linalg.cholesky(L.K_Q), Z)  # not quite
    # Z^T K_Q^{-1} Z
    native = float(Z.T @ np.linalg.solve(L.K_Q, Z))
    # w = K_Q^{1/2} ^{-1} Z so Z = K_Q^{1/2} w, native = w^T w
    ev, U = np.linalg.eigh(L.K_Q)
    half = U @ np.diag(np.sqrt(np.maximum(ev, 0))) @ U.T
    w = np.linalg.solve(half, Z)
    assert abs(native - float(w.T @ w)) < 1e-10


def test_gauge_b_c_does_not_change_quotient():
    """Adding -b D + c 11^T is killed by Q (Theorem 1 / Micchelli gauge)."""
    C = hyperoct_centers(4, [1.0])
    L = QuotientLayer.build(C, KERNELS["tps"])
    s = np.sum(C * C, axis=1, keepdims=True)
    D = s + s.T - 2.0 * C @ C.T
    ones = np.ones((L.N, L.N))
    K2 = L.K - 5.0 * D + 400.0 * ones
    KQ2 = L.Q.T @ K2 @ L.Q
    assert rel_err(KQ2, L.K_Q) < 1e-10
