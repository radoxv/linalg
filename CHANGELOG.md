# Changelog

All notable changes to `radoxv/linalg` are documented in this file.

## [Unreleased]

## 0.1.0

- Implement Phase 07 `radoxv/linalg` (`linalg`, `linalg.signal`,
  `linalg.optimize`, `linalg.autodiff`) on top of `radoxv/base`,
  `radoxv/memory`, `radoxv/kernels`, and `radoxv/tensor` with strict acyclic
  imports and dual GC / `-gc none` support (ASan/LSan/UBSan 0 leaks, `vlint`
  0 diagnostics).
- Root `linalg`: dense `f64` vector/matrix constructors, `dot` / compensated
  `dot_compensated`, overflow-safe vector/matrix norms, `gemv_into`,
  cache-blocked `gemm_into`, triangular `trsv_into`, partial-pivoting
  `LuFactor` (`determinant`, scaled `rcond_l1`), column-pivoted scaled
  Householder `QrFactor` (rank, least squares), SPD `CholeskyFactor`
  (`log_determinant`, scaled `rcond_l1`), and error-atomic `solve` / `solve_into`.
- `linalg.signal`: `Complex`, reusable radix-2/Bluestein `FftPlan` with
  overflow-safe normalized execution, periodic/symmetric `Window`, stateful
  `FirFilter`, Jury + Schur-Cohn BIBO-validated zero-alloc `IirFilter`, and
  overflow-safe polyphase FIR `Resampler`.
- `linalg.optimize`: two-phase Simplex LP (`Problem`, `Solver`, `Solution`,
  `VarId`, `SolveStatus`) with general bounds, Bland anti-cycling, and
  `base.context` cancellation/deadlines; unconstrained L-BFGS and
  box-constrained Barzilai-Borwein projected gradient (`Objective`, `minimize`).
- `linalg.autodiff`: forward-mode `Dual` with cancellation-free `sigmoid`/`tanh`
  and `pow` derivatives, bounded reverse-mode `Tape` with generation/tape-ID
  `Var` handles, optional `base.resources.Budget`, tensor `matvec_into`,
  reachability-guarded `backward`/`backward_accumulate`, and overflow-safe
  `GradientCheck`.
- Verify all 5 DRIFT behaviour contracts (56 cases + assertion mutants), native
  unit/law suites, runnable examples (`examples/basic`, `examples/signal`,
  `examples/optimize`), and Countergreen test-adequacy hardening.

