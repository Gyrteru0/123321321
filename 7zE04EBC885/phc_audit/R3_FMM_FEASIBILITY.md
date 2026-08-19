# R3_FMM_FEASIBILITY

**Вердикт: NOT RUN на backend. Предварительно GO_ONLY_AFTER_LOW_DIM_PROJECTION, не GO.**

Источник: [arXiv:2608.11462](https://arxiv.org/abs/2608.11462) — **не применялся автоматически**. Полный разбор paper + implementation **не делался** (Stage 0 BLOCKED; Stage 5 после primary nonlinear).

## Что уже известно без FMM-кода

[ИЗВЕСТНО В ЛИТЕРАТУРЕ] \(r^2\log r\) — классическое ядро для FMM/fast multipole / kernel-independent FMM в **низкой** размерности (2–3). Polynomial side \(\Pi_1\) обрабатывается отдельно (как в fast TPS interpolation).

[АЛГЕБРАИЧЕСКИ ВЫВЕДЕНО] Quotient \(Q^\top KQ\) уничтожает чисто аффинный gauge. FMM должен уметь matvec \(Kv\) и \(K^\top w\) плюс проекцию на \(\mathrm{null}(P^\top)\). Если \(Q\) плотный \(N\times(N-n-1)\) при большом \(N\), это **скрытая dense assembly** → R3 фейк.

[ЧИСЛЕННО ВОСПРОИЗВЕДЕНО ранее, не в этом пакете] для hyperoct: exact R2 blocks \(O(n\cdot p)\) через 4 класса расстояний. Для PHC-созвездия FMM **скорее медленнее** exact R2, пока \(N=2nA+1\) мало (десятки–сотни).

## Вопросы задания — статус

| # | вопрос | сейчас |
|---|---|---|
| 1 | FMM matvec для \(r^2\log r\) | в литературе да, в 2D/3D; наш backend NOT RUN |
| 2 | \(\Pi_1\) side | обязательно отдельно; иначе CPD сломан |
| 3 | projected PCG vs \(Q^\top KQ\) | PCG на \((I-\Pi)K(I-\Pi)+\lambda I\) ≡ solve на \(K_Q\) |
| 4 | Matérn/Vecchia preconditioning | [СПЕКУЛЯЦИЯ] для PHC |
| 5–6 | какие gauge уничтожает quotient | линейный/константный; higher even powers нет |
| 7 | dim > 2 | типичный FMM тухнет; hyperoct R2 не тухнет |
| 8 | JVP/VJP | если только value FMM — NO_GO для training |
| 9 | multi-output reuse | должно быть |
| 10 | memory \(O(N)\) | не доказано |
| 11 | hyperoct: R2 vs FMM | **R2 предпочтителен** при текущих \(N\) |
| 12 | break-even \(N\) | NOT RUN |
| 13 | FMM после AGOP в \(r=2,3\) | единственный правдоподобный GO |

## Когда R3 «настоящий»

Не считать R3, если хоть раз собирается dense \(K\) или dense \(Q\) при рабочем \(N\), или preconditioner = full factor, или derivatives требуют dense \(K\).

**GO** только если появится no-dense backend с JVP/VJP и dim>2 **или** AGOP стабильно сажает задачу в 2–3D.

Сейчас: **GO_ONLY_AFTER_LOW_DIM_PROJECTION**, и даже это — гипотеза, не измерение.
