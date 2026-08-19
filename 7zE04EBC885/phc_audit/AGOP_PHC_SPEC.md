# AGOP_PHC_SPEC

**Статус: SPEC ONLY. Full experiment NOT RUN.**

Причина: Stage 0 BLOCKED; задание запрещает full AGOP до primary nonlinear Gate.

Разрешено и сделано: алгебра определения. Unit/smoke — не запускались как AGOP pipeline (`src/agop_projection.py` не писался как trainer).

## Определение

Скалярный выход:

\[
C_{\mathrm{AGOP}}=\frac1N\sum_i \nabla_x f(x_i)\,\nabla_x f(x_i)^\top.
\]

Векторный: \((1/N)\sum_i J_f(x_i)^\top J_f(x_i)\). \(W\) = top-\(r\) собственные векторы. \(z=W^\top x\).

## Что проверить, когда будет можно

- analytic \(\nabla_x f\) vs autograd/FD для quotient forward (correction term обязателен);
- инвариантность \(C_{\mathrm{AGOP}}\) к Q2/QW (функция та же);
- protocol: fit train → AGOP train → rank на val → freeze \(W\) → retrain common init → test once.

## Kill (ещё не применялись)

Oracle subspace fail / не лучше PCA / projected не лучше raw / rank нестабилен / test effect исчезает → ветка закрывается, Stiefel не начинать.

## NOT RUN

P0–P5, \(d\in\{20,50\}\), two-layer AGOP, Stiefel.
