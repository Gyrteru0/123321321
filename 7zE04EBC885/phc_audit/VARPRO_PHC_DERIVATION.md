# VARPRO_PHC_DERIVATION

**Статус: DERIVATION ONLY. Tiny smoke NOT RUN. Full comparison NOT RUN.**

Head PHC при фиксированном hidden \(h=H_{\theta_h}(x)\) линеен по \(\theta_o=(A_o,Z_o)\):

\[
F(x)=\Phi(h)\,\theta_o,\qquad
\Phi(h)=\bigl[p(h),\; H_Z^{\mathrm{head}}(h)\bigr].
\]

Для каждого \(\theta_h\):

\[
\theta_o^\star(\theta_h)=\arg\min_{\theta_o}\ \|y-\Phi(\theta_h)\theta_o\|^2+\lambda\,\theta_o^\top R_o\theta_o.
\]

Primary \(\lambda=0\): тонкая QR/SVD, не normal equations, если \(\kappa(\Phi)\) велик. Affine и quotient блоки не смешивать в одном нерегуляризованном solve без column scaling.

## Reduced Jacobian (не detach)

Golub–Pereyra: если \(r=y-\Phi\theta_o^\star\), \(P_\Phi=\Phi(\Phi^\top\Phi+\lambda R_o)^{-1}\Phi^\top\) (при \(\lambda=0\) — ортопроектор на \(\mathrm{col}(\Phi)\)),

\[
\frac{\partial r}{\partial\theta_h}
=
-(I-P_\Phi)\,\frac{\partial(\Phi\theta_o^\star)}{\partial\theta_h}\Big|_{\theta_o\ \mathrm{held}}
-
\Phi\frac{\partial\theta_o^\star}{\partial\theta_h}.
\]

Implicit differentiation \(\theta_o^\star\):

\[
(\Phi^\top\Phi+\lambda R_o)\,d\theta_o
=
\Phi^\top dy_{\mathrm{eff}}
-\bigl((d\Phi)^\top(\Phi\theta_o^\star-y)+ \Phi^\top d\Phi\,\theta_o^\star+\lambda R_o\text{-terms}\bigr).
\]

**Нельзя:** detach \(\theta_o^\star\) и называть это exact VarPro. Это S2/alternating, не S1.

Проверка, когда будет можно: analytic vs autograd-through-stable-solve vs FD; Q2/QW parity; trial rollback восстанавливает **и** hidden, **и** head.

Kill: Jacobian parity fail / Q2≠QW / instability / нет wall-time gain / joint trust-LM лучше на equal budget / val не переносится на test.
