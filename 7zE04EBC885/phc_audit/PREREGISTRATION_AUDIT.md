# PREREGISTRATION_AUDIT

**Вердикт: REJECTED_BEFORE_RUN**

Причина: нет public `gate1b-rc1`; опубликованная спека 1B **не совпадает** с обязательным preregistration задания §8; существующие JSONL — exploratory (mixed commits, нет checkpoint fields).

Full nonlinear experiment **NOT RUN**.

---

## Сверка задания §8 vs public `NONLINEAR_GATE1B_SPEC.md` (`3e12321312`)

| пункт задания | public spec / logs | ok? |
|---|---|---|
| n ∈ {5,8} | да | да |
| targets {smooth_additive, rotated_ridge, interaction} | да | да |
| geometry narrow [0.5, 1.5] | **отсутствует** | нет |
| geometry wide n=5 [0.5,1.1,1.7,2.3] | spec использует именно это как единственную геометрию n=5 | частичное (нет пары narrow/wide) |
| wide n=8 [0.6,1.3,2.0] | да как единственная n=8 | частичное |
| input laws Gaussian **и** Uniform[-1,1] | **не зафиксированы** | нет |
| seeds 0..9 | да | да |
| RNG: data/target/init/audit_probe раздельно | не зафиксировано в spec | нет |
| rotated_ridge orientation fixed in primary | не сказано | нет |
| metrics Q1,Q2,QW | да | да |
| primary solver trust_lm | spec гоняет ещё fixed_gn и adam в той же матрице | нет как *primary-only* |
| fixed_gn diagnostic subset only | 360/780 записей — **не subset** | нет |
| raw α=1e-2 | да | да |
| normalized primary τ=1e-3 | spec: τ=1e-3; findings `1232312` считают τ=**1e-2** | конфликт |
| normalized sensitivity τ=1e-2 | не как отдельный arm в spec | нет |
| steps 25 | да | да |
| lambda_model=0 primary | поле **отсутствует** в clean jsonl | нет |
| split 600 / **1000** / **5000** | spec: 600 / **300** / **1000** | нет |
| primary endpoint: val-selected restored checkpoint, test once | нет `freeze_step`, нет `test_eval_count` | нет |
| Q2/QW lockstep (pred, mapped update, ρ, accept, α, ckpt, test) | spec требует stepwise; RC unpublished | не верифицировано на RC |
| continuation: median rel gain ≥2%, 18/24 cells, … | старый headline +0.0004 RMSE (~2% rel в одном месте, case-median крошечный) — **не** scientific claim | — |

---

## Старые логи (`1232312` / `nonlinear_gate1b_clean.jsonl`)

Прочитан файл, не агрегат.

- 780 records, 780 unique `run_id`.
- **Два commit** в одном файле: `2926ce726fda07e7a666c945db274b59fe60feb8` и `d9891b4ac4cffc9c42577db632726625eb85bda3`. Ни один не равен public HEAD `104184a…` и не равен claimed RC `cfc1121a…`.
- Нет `dirty`, `lambda_model`, `freeze_step`, `test_eval_count`, `test_rmse_final`.
- Есть `test_rmse` — **не доказано**, что это единственный forward после freeze.
- 360 `fixed_gn` — задание запрещает их в scientific headline.

[ОПРОВЕРГНУТО] как scientific evidence: использование этого JSONL для native-metric performance claim.

Findings документ сам пишет: эффект сжался до case-median +0.0004 RMSE; whitening не маркетинговать как accuracy feature. Это согласуется с заданием («gain <2% → whitening only»), но **не заменяет** новый checkpointed run.

---

## Почему не APPROVED_FOR_FULL_RUN

Даже если игнорировать unpublished RC: preregistration в задании и public spec — **разные эксперименты** (split, geometry pair, input law, τ arms, solver matrix). Запуск «как в spec» не является запуском «как в §8». Запуск «как в §8» на unpublished code — запрещён.

---

## Remediation перед любым full run

1. PRE_RUN_PASS на опубликованном RC.
2. Один markdown prereg **внутри того же SHA**, дословно фиксирующий §8.
3. Driver отказывается стартовать, если config hash ≠ prereg hash.
4. `test_eval_count` asserted == 1; любой test forward до freeze — abort.
5. `fixed_gn` только diagnostic flag, не в primary aggregate.
6. Не импортировать старые JSONL.
