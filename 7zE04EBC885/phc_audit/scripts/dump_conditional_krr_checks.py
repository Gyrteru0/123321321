#!/usr/bin/env python3
"""Machine-generated numeric dump of the X=C / X≠C checks."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.conditional_krr_phc import (
    KERNELS,
    QuotientLayer,
    cond_krr_fit_on_sites,
    cond_krr_predict,
    hyperoct_centers,
    phc_native_fit_on_centers,
    random_centers,
    rel_err,
    residual_kernel_offnode,
)

rows = []
rng = np.random.default_rng(0)
for kname in ["tps", "softtps0.1", "gaussian", "matern32"]:
    for geom, C in [
        ("one_shell", hyperoct_centers(5, [1.0])),
        ("multi_narrow", hyperoct_centers(5, [0.5, 1.5])),
        ("random", random_centers(5, 13, rng)),
    ]:
        L = QuotientLayer.build(C, KERNELS[kname])
        y = rng.standard_normal((L.N, 1))
        X = rng.standard_normal((20, 5)) * 0.5
        for lam in (0.0, 1e-2):
            A, Z = phc_native_fit_on_centers(L, y, lam)
            Ack, beta = cond_krr_fit_on_sites(KERNELS[kname], C, y, lam)
            f1 = L.forward(X, A, Z)
            f2 = cond_krr_predict(KERNELS[kname], C, Ack, beta, X)
            rows.append(
                {
                    "mode": "XeqC",
                    "kernel": kname,
                    "geom": geom,
                    "lam": lam,
                    "rel_pred": rel_err(f1, f2),
                    "rel_A": rel_err(A, Ack),
                    "min_eig_KQ": float(np.linalg.eigvalsh(L.K_Q)[0]),
                    "qdim": L.qdim,
                    "N": L.N,
                }
            )
        # X != C
        Xtr = rng.standard_normal((28, 5)) * 0.7
        ytr = np.sin(Xtr[:, :1]) + 0.2 * Xtr[:, 1:2]
        Ack, beta = cond_krr_fit_on_sites(KERNELS[kname], Xtr, ytr, 1e-4)
        HA, HZ = L.H_A(Xtr), L.H_Z(Xtr)
        coef, *_ = np.linalg.lstsq(np.hstack([HA, HZ]), ytr, rcond=None)
        A = coef[: HA.shape[1]]
        Z = L.K_Q @ coef[HA.shape[1] :]
        Xte = rng.standard_normal((16, 5)) * 0.7
        gap = rel_err(L.forward(Xte, A, Z), cond_krr_predict(KERNELS[kname], Xtr, Ack, beta, Xte))
        rows.append({"mode": "XneqC", "kernel": kname, "geom": geom, "rel_pred": gap})

out = Path(__file__).resolve().parents[1] / "results" / "conditional_krr_checks.json"
out.parent.mkdir(parents=True, exist_ok=True)
payload = {
    "n_rows": len(rows),
    "max_XeqC_rel": max(r["rel_pred"] for r in rows if r["mode"] == "XeqC"),
    "min_XneqC_rel": min(r["rel_pred"] for r in rows if r["mode"] == "XneqC"),
    "rows": rows,
}
out.write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps({k: payload[k] for k in ("n_rows", "max_XeqC_rel", "min_XneqC_rel")}, indent=2))
