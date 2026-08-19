# PRE_RUN_CLEANROOM_REPORT

**Вердикт: BLOCKED**

Подпричина: `BLOCKED_BY_UNPUBLISHED_RELEASE`.

Дата аудита: 2026-08-19. Аудитор: независимый verifier (этот пакет).

Нельзя объявлять PRE_RUN_PASS. Final factorial **не запускался**.

---

## 1. Что реально разрешилось

`git ls-remote` (свежий, без подмены hash):

| remote | HEAD / requested SHA | tag `gate1b-rc1` |
|---|---|---|
| [xolod7/polyharmonic-cascade](https://github.com/xolod7/polyharmonic-cascade) | `36946cc01496e8ae5264bec20dc90d3f123b0842` = запрошенный | нет |
| [Gyrteru0/ai134213w](https://github.com/Gyrteru0/ai134213w) | `3b1b260855a3d4d7cbdb6e33ff3ae52c4dda2feb` | нет |
| [Gyrteru0/3e12321312](https://github.com/Gyrteru0/3e12321312) | `668d9edfd66392d2d0060a2d3da0be4149ec5e1c` | нет |
| [Gyrteru0/ai44213421](https://github.com/Gyrteru0/ai44213421) | `e055a7a037db84a478ba0c4570d75be793d55c9a` | нет |
| [Gyrteru0/1232312](https://github.com/Gyrteru0/1232312) | `104184a14d747e0c971bb8eccb9e701d16a15628` | нет |
| [Gyrteru0/ai124214321](https://github.com/Gyrteru0/ai124214321) | `962ceb3a339e7eb724e3d201c7a75b33dda65c61` | нет |
| [Gyrteru0/jfifiei](https://github.com/Gyrteru0/jfifiei) | `b36485610d021f71311b73bf44f0111ccd8acb5f` | нет |
| [Gyrteru0/dfgfdgdfgdfg](https://github.com/Gyrteru0/dfgfdgdfgdfg) | `b9b143b463d2f3992bc49ac4638d0e1744dc094e` | нет |

Заявленный local RC:

- tag `gate1b-rc1` — **ни на одном public remote**
- SHA `cfc1121a17ce70975ea168d09719f1a20972cf49` — **не резолвится**, `git cat-file` на клонах даёт «could not get object info»

Подмена похожим hash **не производилась**.

Единственный tag на upstream PHC: `v1.0`/`v1.1` → `8733c5bc68884c43922a67e237b170ed03ac2aa2` (не RC).

---

## 2. Выбранный base

- **Audit package (этот репозиторий):** независимый clean-room verifier, numpy, без копирования `collective.py`.
- **Public reference для Gate 1A tests:** `ai134213w` @ `3b1b260855a3d4d7cbdb6e33ff3ae52c4dda2feb` (canonical one-layer).
- **Public nonlinear snapshot (только чтение логов/спеки):** `3e12321312` @ `668d9ed…` и `1232312` @ `104184a…`.
- **Не base для final run:** любой dirty/mixed JSONL.

---

## 3. Checklist Stage 0

| требование | статус | факт |
|---|---|---|
| tag резолвится через `ls-remote` | FAIL | `gate1b-rc1` отсутствует |
| полный SHA публично доступен | FAIL | `cfc1121a…` отсутствует |
| fresh clone | PASS (публичные SHA) | 7 репозиториев Gyrteru0 + upstream |
| project в repository root | FAIL | код вложен: `7zE09139531/phc_gate1/` и аналоги |
| `git status` clean | PASS на свежих shallow clone | porcelain пуст |
| tests воспроизводятся | PASS на public one-layer | `ai134213w` **206 passed** (pytest 9.0.3, torch 2.13.0+cpu) |
| exact environment lock | PARTIAL | `requirements.lock.txt` есть в snapshots; python в lock = 3.13.14, здесь 3.13.x + torch 2.13.0+cpu (не pin всего lock) |
| source provenance `e055a7a` резолвится | PASS | HEAD `ai44213421` |
| imported file hashes совпадают | NOT RUN | нет опубликованного RC-манифеста, с которым сверять |
| A0 helper создаёт actual A0 | PASS (static + tests) | `ParamsA0.Y`; `set_from_Y` копирует `Y`; `forward(..., R0)` зовёт `forward_R0_augmented` |
| A0/Q1 three-component parity | PASS на public suite | `test_pairA_A0_equals_Q1`: residual, mapped `ΔY`, `JΔ`, trial forward |
| Q2/QW parity при λ>0 | NOT RUN на RC | public metric tests используют `α=1e-3`, **не** model-λ; отдельного `lambda>0` Q2/QW test в RC нет |
| old metric-blind regularizer guard падает | NOT RUN | теста нет в public snapshots |
| checkpoint clone/restore не фиктивен | FAIL / absent in RC | в `nonlinear_gate1b_clean.jsonl` **нет** `freeze_step`, `test_eval_count` |
| test model-evaluation count == 1 | NOT ESTABLISHED | поле отсутствует |
| test не используется для init parity | NOT RUN на RC | |
| split hashes train/val/test | PARTIAL | `split_hash` есть; состав 6 тензоров в RC не верифицирован независимо |
| RNG streams разделены | NOT RUN на RC | |
| resume across commit/config aborts | NOT RUN | |
| run_id содержит SHA/config/split/init | PARTIAL | run_id уникальны (780/780), схема RC неизвестна |
| analysis исключает fixed-GN из headline | нарушено в старых логах | 360 `fixed_gn` записей в том же jsonl |
| old exploratory logs не смешиваются | FAIL | **два commit SHA** в одном jsonl: `2926ce72…` и `d9891b4a…` |
| preregistration + analysis в том же SHA | FAIL | RC unpublished; спека 1B ≠ assignment prereg |

---

## 4. Fresh-clone tests (публичный one-layer)

Команда:

```
cd ai134213w/7zE09139531/phc_gate1 && python3 -m pytest tests -q
```

Результат: **206 passed, 1 warning**, ~5.86 s.

Семантика ключевых тестов (прочитаны, не README):

- `test_forward_parity.py`: сравнивает R0/R1/R2/R2w/R3 на **одном** `(a,Z)`, не функцию саму с собой. Node reproduction. Identity path `A=[0;I], Z=0`.
- `test_metric_parity.py`: primal vs dual; A0↔Q1 **после** coordinate map `ΔY = P ΔA + U_q ΔZ` **и** trial forward после update; Q2↔QW через `ΔZ = K^{1/2} Δw`; отдельный тест что A0 **не** равен Q2.
- Tolerances `1e-9`–`1e-12` в fp64. Не trop широкие для этих размеров.
- `test_A0_equals_Q1_function` сравнивает два слоя, инициализированных одним `Y`, не две копии одной формулы в одном объекте.

`3e12321312` suite тоже прогнан: pytest зелёный (включая skipped). Это **не** RC.

---

## 5. Blockers (минимальный remediation)

1. Опубликовать **один** immutable tag `gate1b-rc1` на полный SHA; SHA должен резолвиться `ls-remote`.
2. Вынести project в **repository root** (или документировать единственный path и зафиксировать его в prereg).
3. Включить в тот же SHA: preregistration (как в задании §8), analysis script, environment lock, provenance `e055a7a` file hashes.
4. Checkpoint protocol с `freeze_step`, `state_hash_at_freeze`, `test_eval_count==1`.
5. Guard: resume across commit/config abort; metric-blind regularizer test **должен падать**.
6. Q2/QW parity test при `lambda_model > 0` (не только `α`).
7. Запретить смешивать commits в одном JSONL (уже нарушено в public `nonlinear_gate1b_clean.jsonl`).
8. Не использовать этот JSONL как scientific headline.

Пока пункты 1–3 не закрыты: **PRE_RUN_PASS невозможен**.

---

## 6. Что разрешено после этого вердикта

- Conditional-KRR theory + tiny synthetic (Stage 1) — **сделано в этом пакете**.
- Preregistration audit (Stage 2) без full run — **сделано: REJECTED_BEFORE_RUN**.
- AGOP / VarPro / R3 full experiments — **запрещены**.
- Final nonlinear factorial — **запрещён**.
