# Behaviour Contracts (DRIFT)

DRIFT schema 0.3 is the sole authoritative behaviour contract for
`radoxv/linalg`. README and module specifications explain, and never override,
approved contracts under `.drift/contracts/`.

## Contract Perimeter (5 Contracts / 56 Cases)

All contracts use the local `.drift/profiles/linalg-api@1.toml` profile,
explicit `scope.indirect = "none"`, and at most 12 cases per contract:

| Contract | Surface | Cases | Bound production & test files |
| --- | --- | --- | --- |
| [`linalg-blas.toml`](../.drift/contracts/linalg-blas.toml) | `linalg.blas` | 10 | `linalg.v`, `blas.v`, `linalg_test.v`, `linalg_laws_test.v` |
| [`linalg-factor.toml`](../.drift/contracts/linalg-factor.toml) | `linalg.factor` | 12 | `linalg.v`, `factor.v`, `solve.v`, `linalg_test.v`, `linalg_laws_test.v` |
| [`linalg-signal.toml`](../.drift/contracts/linalg-signal.toml) | `linalg.signal` | 12 | `signal/signal.v`, `signal/fft.v`, `signal/window.v`, `signal/filter.v`, `signal/resampler.v`, `signal/signal_test.v`, `signal/signal_laws_test.v` |
| [`linalg-optimize.toml`](../.drift/contracts/linalg-optimize.toml) | `linalg.optimize` | 11 | `optimize/optimize.v`, `optimize/lp.v`, `optimize/continuous.v`, `optimize/optimize_test.v`, `optimize/optimize_laws_test.v` |
| [`linalg-autodiff.toml`](../.drift/contracts/linalg-autodiff.toml) | `linalg.autodiff` | 11 | `autodiff/autodiff.v`, `autodiff/dual.v`, `autodiff/tape.v`, `autodiff/check.v`, `autodiff/autodiff_test.v`, `autodiff/autodiff_laws_test.v` |

## Claim Limits

- `verified` means every contract case produced fresh, conforming bridge
  observations under `tools/drift/tests/*_drift_test.v` without stubbing the
  SUT. It is scoped assurance, not universal correctness.
- `killed` measures sensitivity of the bridge suite to DRIFT contract mutants,
  not full implementation mutation coverage.
- Contract approval is strictly owner-controlled (`drift approve`). Agents
  never approve contracts or hand-edit `[approval]`, `*.jsonl`, or `*.meta.json`.
