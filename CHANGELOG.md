# Changelog

All notable changes to `radoxv/linalg` are documented in this file.

## [Unreleased]

- Add a fail-closed Linux CI gate requiring 55% line coverage per executable library source file.
- Split LP setup, simplex phases, and solution checks into private helpers without changing solver behavior.

## 0.2.3

- Use bounded stack scratch for small callback gradients, publish tape matvec handles only after recording, and consolidate reverse-sweep scratch without changing error atomicity. Exercise independent autodiff tapes concurrently in `make tsan`.
- Upgrade the lint policy to vlint 0.5.4, DRIFT to 0.19.0, and shared workflows to v1.0.11.
- **Tooling (`vlint.toml`):** enable `vlint 0.3.6` rules `mem-spawn-stack-addr-leak = "error"` (`vlang/v#35004`) and `mem-uninit-voidptr-hazard = "warn"` (76/76 rules).

## 0.2.2
- `linalg` (`blas.v`, `factor.v`): Guard `0.0 * +Inf = NaN` thresholds in `lu`,
  `cholesky`, `qr`, and `trsv_into` under `NanPolicy.propagate` when `||A||_inf`
  overflows to `+Inf` or is `NaN`, compare Cholesky off-diagonal asymmetry in
  normalized form whenever `norm_inf`, `symmetry_tol * norm_inf`, or
  `|aij - aji|` overflows, preserve exact subnormal and huge off-diagonal
  symmetry averages in Cholesky, require finite `R` diagonals when counting QR
  rank, check QR pivot-row update finiteness under `.reject`, reject non-finite
  diagonals in `trsv_into` while retaining finite row-norm lower bounds, and
  enforce `.reject` finiteness checks on non-empty operands in `gemm_into` when
  `m == 0 || n == 0`.
- `linalg.signal` (`signal/resampler.v`, `signal/filter.v`): Replace
  `Resampler.max_output_len` remainder/borrow arithmetic with overflow-free
  64-bit binary long division so `base == max_u64` fails closed with
  `err_overflow` instead of wrapping to `0` and large downsampling ratios
  (e.g. `up = 3, down = max_int`) never spuriously overflow intermediate
  `rem * up`; scale `FftFirFilter` taps and blocks via per-sample `math.ldexp`
  rather than `math.ldexp(1.0, -e)` so IEEE-754 subnormals (`e <= -1024`) never
  overflow scaling factors to `+Inf`/`NaN`, and fall back to exact causal direct
  convolution when FFT output rescaling overflows to non-finite values while
  preserving `.reject` error atomicity (within documented block-norm-relative
  FFT tolerance for finite outputs).
- `linalg.optimize` (`optimize/lp.v`, `optimize/continuous.v`): Use compensated
  TwoProd+TwoSum accumulation (including `-rhs`) in
  `Problem.max_constraint_violation` (returning `NaN` on any `lhs` product/sum
  overflow so neither `NaN` nor `±Inf` partial sums can be masked as `0.0`) and
  fixed/shifted `rhs_adj`, validate Phase I reduced-cost finiteness, divide
  non-zero pivot-row entries directly in `simplex_pivot` with non-artificial
  subnormal/underflow/overflow rejection, and validate proposed unboundedness
  recession rays against original bounds and constraints within
  `min(feasibility_tol, 1e-14)` (clamping bounded-variable ray noise to `0.0`)
  via multi-band exponent-scaled compensated dot products (`lp_scaled_dot2`,
  `validate_lp_unbounded_ray`); evaluate L-BFGS Armijo/Wolfe directional
  derivatives on `(x_trial - x)` with scaled-slope overshoot/plateau handling
  when `pred_dot == 0.0` or `f_trial == f && f + c1 * pred_dot == f`, use
  relative Wolfe bracket width `(alpha_hi - alpha_lo) <= 1e-15 * alpha_hi`,
  remove hardcoded `alpha < 1e-16` line-search cutoffs, and guard L-BFGS
  `rho_hist`/`gamma_scale` curvature updates via `lbfgs_admit_curvature`.
- `linalg.autodiff` (`autodiff/dual.v`, `autodiff/tape.v`): Handle `p == 0.0`,
  restrict the `v / x` shortcut in `pow_base_deriv` to normal `|v|` and normal
  `|v / x|` with `(p * v) / x` fallback, preserve exact integer-exponent parity
  sign independently of `p - 1.0` rounding for `|p| >= 2^53`, evaluate log-space
  magnitudes whenever `|x|^(p - 1)` falls below `smallest_normal_f64`, and skip
  inactive zero-tangent terms in `Dual.pow` / `Dual.pow_const` (forward mode;
  use `Tape.pow_const` for constant exponents on reverse-mode tapes).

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

