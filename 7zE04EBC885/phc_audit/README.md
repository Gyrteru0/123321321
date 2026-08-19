# PHC independent audit package

Независимый theory/methods verifier для Polyharmonic Cascade.

**Этот пакет не является `gate1b-rc1`.** Public RC unpublished → `PRE_RUN_PASS` невозможен.

## Вердикты

| документ | вердикт |
|---|---|
| `PRE_RUN_CLEANROOM_REPORT.md` | **BLOCKED** (`BLOCKED_BY_UNPUBLISHED_RELEASE`) |
| `PREREGISTRATION_AUDIT.md` | **REJECTED_BEFORE_RUN** |
| `CONDITIONAL_KRR_PHC_THEORY.md` | equivalence **только** при \(X_{\mathrm{train}}=C\) |
| `AGOP_PHC_SPEC.md` | SPEC, NOT RUN |
| `VARPRO_PHC_DERIVATION.md` | derivation, NOT RUN |
| `R3_FMM_FEASIBILITY.md` | NOT RUN; prelim `GO_ONLY_AFTER_LOW_DIM_PROJECTION` |
| `FINAL_STATUS.md` | буква **B** (scoped) |

## Tests

```
python3 -m pytest tests -q
```

Ожидается 106 passed (numpy; без torch). Public Gate 1A suite гоняется отдельно в клоне `ai134213w` (206 passed, torch).

## Запрещено этим SHA

Final nonlinear factorial, HIGGS, MNIST, 500 layers, attention, MoE, Stiefel, resume чужих JSONL.
