# CONDITIONAL_KRR_PHC_THEORY

Независимый разбор связи PHC quotient / augmented CPD и Conditional KRR
(Takhanov & Assylbekov, [arXiv:2605.26067](https://arxiv.org/abs/2605.26067)).

Код: `src/conditional_krr_phc.py`. Тесты: `tests/test_conditional_krr_phc.py` (104 asserts + 2 release).
Числа: `results/conditional_krr_checks.json`.

---

## Статусные ярлыки

### [ИЗВЕСТНО В ЛИТЕРАТУРЕ]

- Thin-plate \(\varphi(r)=r^2\log r\) (у нас convention A: \(\tfrac12 m\log m\)) — CPD порядка 2 / IRF-1; side space \(\mathcal F=\Pi_1=\mathrm{span}\{1,x_1,\ldots,x_n\}\) (Duchon 1977; Micchelli 1986; Wendland 2005).
- Native semi-norm обнуляет \(\Pi_1\). Оценщик = unpenalized affine + penalized residual (Wahba 1990).
- Residual / reduced kernel: \(K_P=((I-\Pi_P)\otimes(I-\Pi_P))[K]\) — PD, если \(P\) \(\mathcal F\)-невырожден (Meinguet 1979; Thm 2.1 в 2605.26067).
- Conditional KRR: линейная регрессия на \(\mathcal F\), затем обычный KRR с residual kernel (Thm 3.2 / Diagram 1 там же).
- Risk-редукция к KRR + «cost of conditioning» \(O((\log k)/\sqrt N)\) — **теорема статьи**, не PHC.

### [ДОКАЗАНО ДЛЯ PHC] (алгебра + численно на generic geometry)

Пусть \(C\in\mathbb R^{N\times n}\) — центры, \(P=[1,C]\), \(Q\) — ортонормированный базис \(\mathrm{null}(P^\top)\), \(K_{ij}=\varphi(\|c_i-c_j\|)\), \(K_Q=Q^\top K Q\).

**Проектор на узлах.** Если эмпирическая мера \(P_N=N^{-1}\sum_{i=1}^N \delta_{c_i}\), то \(L^2(P_N)\)-проектор на \(\Pi_1\) совпадает с евклидовым

\[
\Pi = P(P^\top P)^{-1}P^\top,\qquad I-\Pi = QQ^\top.
\]

**Residual Gram на центрах.**

\[
K_P\big|_C = (I-\Pi)K(I-\Pi) = Q K_Q Q^\top.
\]

Следствие: \(Q^\top K_P|_C Q = K_Q\). Это **не** «нужна ещё одна residualization»: Euclidean-on-centers = empirical-\(L^2\)-on-\(C\).

**Off-node residual kernel** (формула Thm 2.1 с \(P=P_N\) на \(C\)):

\[
k_P(x,C) = \bigl(k(x,C) - p(x)^\top(P^\top P)^{-1}P^\top K\bigr)(I-\Pi).
\]

Отсюда

\[
k_P(x,C)\,Q = k(x,C)Q - p(x)^\top(P^\top P)^{-1}P^\top KQ,
\]

что **тождественно** обязательному correction-feature PHC (Appendix A roadmap / задание §2). Correction нельзя опускать: \(P^\top KQ\not=0\) в общем случае.

**Режим A. \(X_{\mathrm{train}}=C\).**

Affine: \(A=(P^\top P)^{-1}P^\top y\).

Native PHC (\(\lambda\ge 0\)):

\[
Z^\star = Q^\top(y-PA),\qquad Z = K_Q(K_Q+\lambda I)^{-1}Z^\star
\]

(\(\lambda=0\Rightarrow Z=Z^\star\), интерполяция на \(C\)).

Conditional KRR на тех же сайтах: \(\beta\) решает \((K_P+\lambda(I-\Pi))\beta=(I-\Pi)y\) в \(\mathrm{range}(I-\Pi)\). Тогда \(\beta=Q(K_Q^{-1}Z)\) и

\[
f(x)=p(x)^\top A + k_P(x,C)\beta
\]

совпадает с

\[
f(x)=p(x)^\top A + \bigl[k(x,C)Q-p(x)^\top(P^\top P)^{-1}P^\top KQ\bigr]K_Q^{-1}Z.
\]

**Следствие.** При \(X_{\mathrm{train}}=C\) и \(\mathcal F=\Pi_1\) one-layer augmented/quotient PHC **есть** finite-sample conditional-KRR estimator (интерполяция / native ridge на residual). Это **finite-center interpolation claim**, не общий statistical-learning theorem на произвольном train set.

**Метрика vs model norm.**

| объект | Q2 \((A,Z)\) | QW \((A,w)\), \(Z=K_Q^{1/2}w\) |
|---|---|---|
| model native energy | \(Z^\top K_Q^{-1}Z\) | \(w^\top w\) |
| model \(R\) при \(\lambda\) | \(K_Q^{-1}\) на \(Z\) | \(I\) на \(w\) |
| optimizer metric \(M\) | \(\mathrm{diag}(P^\top P,\,K_Q^{-1})\) | \(\mathrm{diag}(P^\top P,\,I)\) |

\(M\) — демпфер GN/LM. \(\lambda R\) — штраф модели. Смешивать нельзя. Affine канал не штрафуется.

При \(\lambda>0\) Q2 и QW дают **один и тот же** \(f\), если \(Z=K_Q^{1/2}w\) (проверено через равенство native energy и через X=C fit).

**Режим B. \(X_{\mathrm{train}}\ne C\).**

Conditional KRR residualizes wrt \(L^2(P_{\mathrm{train}})\) на **train sites** и строит \(N_{\mathrm{train}}\times N_{\mathrm{train}}\) систему.

PHC остаётся пакетом на **фиксированных** \(N=|C|\) центрах (inducing-point / spline package).

Это **разные** оценщики. Численно \(\mathrm{rel}(f_{\mathrm{PHC}},f_{\mathrm{cKRR}})\ge 0.05\) на всех 4 ядрах × 3 геометриях в dump (min 0.050).

**Kill criterion сработал:** equivalence **только** при \(X=C\) (или, тривиально, если train совпал с \(C\)). Нельзя заявлять, что глубокий/батчевый PHC *есть* conditional KRR Takhanov на произвольной выборке.

### [ТОЛЬКО ЧИСЛЕННО]

- \(\max_{X=C}\mathrm{rel}(f_{\mathrm{PHC}},f_{\mathrm{cKRR}})=4.7\cdot 10^{-14}\) (24 клетки: 4 ядра × 3 геометрии × 2 \(\lambda\)).
- \(K_Q\succ 0\) на hyperoct one/narrow/wide и на **random** centers (generic control).
- Off-node \(k_P(X,C)Q = H_Z(X)\) до \(10^{-10}\).
- Gauge \(K\mapsto K-bD+c\mathbf{1}\mathbf{1}^\top\): \(Q^\top K_{b,c}Q=Q^\top K_{\mathrm{pure}}Q\).
- Augmented saddle \(\lambda\) на \(C\) совпадает с quotient off-node (TPS, Gaussian).

Геометрии не ограничены гипероктаэдром: random centers включены.

### [НЕ ПЕРЕНОСИТСЯ] из 2605.26067 на TPS/PHC

| assumption статьи | PHC / TPS |
|---|---|
| компакт \(\mathcal X\) | PHC живёт на \(\mathbb R^n\) |
| \(K\) PD, Mercer, top-\(k\) eigenfunctions как \(\mathcal F\) (§5) | TPS **не** PD; \(\mathcal F=\Pi_1\) геометрическое, не спектральное |
| residual kernel как ковариация GP | TPS — generalized covariance; proper stationary GP при точном scale-postulate невозможен |
| i.i.d. sample size \(N\to\infty\), cost \(O(N^{-1/2})\) | при \(X=C\) «sample» = узлы пакета, \(N=2nA+1\) фиксировано архитектурой, не растёт с данными |
| \(P\) \(\mathcal F\)-nondegenerate на входном распределении | на центрах — да (full-rank \(P\)); на произвольном батче PHC **не** пересчитывает \(\Pi_P\) |
| statistical risk statement для одного слоя PHC на \(X\ne C\) | **нет**. Нужна отдельная inducing/CPD теория, статья её не даёт |

Risk statement «один слой PHC имеет excess risk как KRR + \(O(N^{-1/2})\)» — **[НЕ ПЕРЕНОСИТСЯ]**, пока \(N\) не есть размер train set.

---

## Ответы на обязательные вопросы задания

1. При \(\mathcal F=\Pi_1\): да, **если** \(X_{\mathrm{train}}=C\). Иначе нет.
2. Empirical residual kernel на центрах: \(QK_QQ^\top\).
3. Дополнительная left/right residualization **не нужна**, если \(\Pi\) — тот же empirical projector. Если \(\Pi\) строить по другому \(P\) (непрерывная мера, другой train) — нужна, и это уже не PHC-пакет.
4. Off-node: формула Thm 2.1; совпадает с PHC \(H_Z\).
5. Residual-kernel predictor с \(\beta=QK_Q^{-1}Z\) совпадает с PHC nonlinear part. Да, при \(X=C\).
6. Inner products: на центрах Euclidean \(=\) empirical \(L^2(P_N)\). Native semi-inner product — на коэффициентах \(Z\), не на train \(L^2\). Это разные нормы; Q2 ставит native в **optimizer metric**, что не то же самое, что empirical \(L^2\).
7. \(X\ne C\): PHC = finite package / inducing; cKRR = full residual KRR на train. Расходятся.
8. \(\lambda\) native: \(R_Z=K_Q^{-1}\) в Q2, \(R_w=I\) в QW. Affine unpenalized.
9. Model norm = native energy. Optimizer metric \(M\) = GN/LM damping. Не путать с Mahalanobis на входе.
10. Statistical risk для одного слоя: только в режиме \(X=C\) можно *цитировать* рамку статьи (и то с оговоркой фиксированных узлов ≠ i.i.d. sample). Для рабочего PHC (\(X\ne C\), батчи) — **нет**.
11. См. таблицу [НЕ ПЕРЕНОСИТСЯ].

---

## Что это значит для «native metric benefit»

Даже идеальный Q2 не делает PHC статистически тем же объектом, что conditional KRR на данных. Q2 выравнивает **штраф пакета** с native semi-norm на созвездии. Это parameterization / regularization claim, не generalization theorem.
