# Changelog

All notable changes to `radoxv/linalg` are documented in this file.

## [Unreleased]

## 0.2.1

- `linalg` (`blas.v`): Replace scalar `gemm_into` inner loop with L1/L2 cache-tiled
  packed `A`/`B` panels (`MC=64, KC=256, NC=256`; `GemmConfig.block_size` remains
  validated positive for compatibility) and a portable `4x4` register-blocked
  microkernel, plus fast logical-order contiguous pointer scans in `matrix_norm`
  and `gemm_into` with strided `TensorView` fallback. Preserves explicit
  `math.fma` accumulation order along `p` in `.strict` mode (0 ULP parity with
  direct FMA reference), `NanPolicy.reject`/`.propagate`, `AliasPolicy`
  disjointness, transpose flags, `alpha == 0` input validation, `beta == ±0`
  non-reading semantics, and bit-exact error atomicity.
- `linalg` (`factor.v`): Accelerate `cholesky` with unblocked pointer kernels
  for small matrices (`n < 32`, bit-identical to `0.1.1`) and right-looking
  blocked Cholesky (`nb = 32`) using 4-row unrolled TRSM and packed `4x4` SYRK
  trailing updates for larger matrices (`n >= 32`; deterministic panel-wise
  updates with exact sequential strict-FMA verification against the original
  diagonal on borderline `.strict` pivots near `piv_thresh`), preserving symmetry
  averaging within `symmetry_tol` and `err_not_positive_definite` rejection.
- `linalg.signal` (`signal/filter.v`): Add opt-in streaming overlap-save FFT
  convolution (`FftFirConfig`, `FftFirFilter`, `new_fft_fir_filter`,
  `recommended_fft_fir_size`) with half-length real-FFT packing over `FftPlan`,
  exact binary-exponent scaling for extreme magnitudes, causal direct fallback on
  non-finite blocks under `.propagate`, `process_into`, explicit `order()`-sample
  tail `flush_into`, `reset`, and idempotent `destroy()` (0 leaks under `-gc none`
  ASan/LSan/UBSan), while keeping direct `FirFilter` unchanged.
- DRIFT contracts: Add 2 dedicated `FftFirFilter` cases in
  `.drift/contracts/linalg-signal.toml` (5 contracts / 58 cases) with bound
  proof tests in `tools/drift/tests/linalg_signal_drift_test.v`.
- Version: Bump library version to `0.2.0` (`v.mod`, `linalg.version`).

## 0.1.1

- `linalg.signal` (`signal/fft.v`): Add Stockham auto-sort mixed-radix `2 / 3 / 5`
  Cooley-Tukey FFT (`radices 5, 4, 3, 2`) inside `FftPlan` for all `5-smooth`
  lengths ($N = 2^a \cdot 3^b \cdot 5^c$) while keeping the in-place radix-2
  path unchanged for powers of two and the Bluestein chirp-z fallback for
  lengths with prime factors $> 5$. Preallocates stage factors, twiddles, and
  ping-pong scratch buffers in `memory.Buffer` during `new_fft_plan` (0 heap
  allocations per successful `transform_*_into` call, idempotent `destroy()`
  under `-gc none` with 0 leaks), preserving IEEE-754 `-ffp-contract=off`
  numerics, exact binary-exponent pre-scaling for extreme magnitudes,
  sign/normalization conventions, aliasing policies, and error atomicity.
- CI & release: Update `v_deps` in `.github/workflows/ci.yml` to
  `base@v0.2.4`, `memory@v0.2.0`, `kernels@v0.3.0`, and `tensor@v0.1.1`; add
  `bridge-provenance` as an explicit prerequisite of `drift-gate` in `Makefile`;
  and enable `attach_drift_evidence: true` in `.github/workflows/release.yml`
  (shared release workflow `v1.0.5`).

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

