# Module `linalg` Specification

Import: `import linalg`

Root module of `radoxv/linalg` (V6 `linalg` P2 surface). Provides explicit-policy
dense `f64` vector and matrix operations built directly on `tensor.Tensor[f64]`,
`tensor.TensorView[f64]`, and `tensor.TensorMutView[f64]`: BLAS Level 1/2/3
kernels (`dot`, `dot_compensated`, norms, `gemv_into`, cache-blocked `gemm_into`,
`trsv_into`), LU with partial pivoting, Householder QR with rank detection,
Cholesky $LL^T$, and direct linear and least-squares solvers without matrix
inversion.

## Error Codes (`190000..190999`)

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_invalid_policy` | `190001` | `invalid_input` | `.unset` enum or invalid `FactorConfig` / `GemmConfig` |
| `err_uninitialized` | `190002` | `invalid_input` | Zero-value or destroyed tensor, view, or factorization |
| `err_shape_mismatch` | `190003` | `invalid_input` | Wrong rank (not 1D/2D), non-square matrix, $m < n$ for QR, or incompatible dimensions |
| `err_nan_or_inf` | `190004` | `invalid_input` | Non-finite input or computed output under `kernels.NanPolicy.reject` |
| `err_overlap_denied` | `190005` | `conflict` | Destination `dst` overlaps an input view |
| `err_singular_matrix` | `190006` | `invalid_input` | Zero or sub-tolerance pivot during LU or triangular solve |
| `err_not_positive_definite` | `190007` | `invalid_input` | Matrix fails symmetry tolerance or positive-definiteness check in Cholesky |
| `err_rank_deficient` | `190008` | `invalid_input` | QR matrix has numerical rank $< n$ during full-rank solve |
| `err_overflow` | `190009` | `invalid_input` | Checked integer or byte-span overflow |
| `err_out_of_bounds` | `190010` | `invalid_input` | Index out of bounds |
| `err_allocation_failed` | `190011` | `unavailable` | Backing `memory.Buffer` or `tensor.Tensor` allocation failed |
| `err_limit_exceeded` | `190012` | `limit_exceeded` | `base.resources.Budget` exhausted/closed or dimension exceeds `max_int` |
| `err_unsupported_device` | `190013` | `unsupported` | Non-CPU `tensor.Device` view supplied |
| `err_internal` | `190014` | `internal` | Unexpected lower-layer dependency error |

## Policies & Configurations

- `pub const version = '0.2.1'`
- `pub enum NormKind { unset, l1, l2, linf, frobenius }`
- `pub enum TriangularKind { unset, lower, upper }`
- `pub enum DiagonalKind { unset, non_unit, unit }`
- `pub enum TransposeOp { unset, no_trans, trans }`
- `pub enum SolveMethod { unset, lu, cholesky, qr }`
- `pub struct FactorConfig { pub: fp_mode kernels.FpMode, nan_policy kernels.NanPolicy, pivot_tol f64, symmetry_tol f64 }`
  - `validate() !` rejects `.unset` policies and negative or non-finite tolerances.
  - `new_factor_config(fp_mode, nan_policy, pivot_tol, symmetry_tol) !FactorConfig`
  - `strict_factor_config() FactorConfig` (explicit named preset: `.strict`, `.reject`, `pivot_tol: 1e-12`, `symmetry_tol: 1e-12`).
- `pub struct GemmConfig { pub: trans_a TransposeOp, trans_b TransposeOp, alpha f64, beta f64, fp_mode kernels.FpMode, nan_policy kernels.NanPolicy, block_size int }`
  - `validate() !` rejects `.unset` enums, `block_size <= 0`, and non-finite `alpha`/`beta` under `.reject` (`block_size` is validated for backwards compatibility; `gemm_into` uses internal `MC=64, KC=256, NC=256` packed `4x4` tiles).
  - `strict_gemm_config(block_size int) !GemmConfig` (`.no_trans`, `.no_trans`, `alpha: 1.0`, `beta: 0.0`, `.strict`, `.reject`, `block_size`).

## Dense Constructors (Returning `tensor.Tensor[f64]`)

- `new_vector(data []f64) !tensor.Tensor[f64]`
- `new_vector_zeros(n i64) !tensor.Tensor[f64]`
- `new_matrix(rows i64, cols i64, data []f64, order tensor.MemoryOrder) !tensor.Tensor[f64]`
- `new_matrix_zeros(rows i64, cols i64, order tensor.MemoryOrder) !tensor.Tensor[f64]`
- `new_matrix_zeros_with_budget(rows i64, cols i64, order tensor.MemoryOrder, mut budget resources.Budget) !tensor.Tensor[f64]`
- `new_matrix_identity(n i64, order tensor.MemoryOrder) !tensor.Tensor[f64]`

## BLAS Operations (`blas.v`)

- `dot(a tensor.TensorView[f64], b tensor.TensorView[f64], mode kernels.FpMode, nan_policy kernels.NanPolicy) !f64`
- `dot_compensated(a tensor.TensorView[f64], b tensor.TensorView[f64], nan_policy kernels.NanPolicy) !f64`
- `vector_norm(v tensor.TensorView[f64], kind NormKind, nan_policy kernels.NanPolicy) !f64` (accepts `.l1`, `.l2`, `.linf`; rejects `.frobenius` with `err_invalid_policy`; overflow-safe scaled L2).
- `matrix_norm(a tensor.TensorView[f64], kind NormKind, nan_policy kernels.NanPolicy) !f64` (accepts `.l1`, `.linf`, `.frobenius`; rejects `.l2` with `err_invalid_policy`).
- `gemv_into(a tensor.TensorView[f64], x tensor.TensorView[f64], mut dst tensor.TensorMutView[f64], trans TransposeOp, alpha f64, beta f64, mode kernels.FpMode, nan_policy kernels.NanPolicy) !` (when `beta == 0.0`, existing `dst` entries are not read)
- `gemm_into(a tensor.TensorView[f64], b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64], cfg GemmConfig) !` (L1/L2 packed-panel `4x4` register-blocked GEMM preserving explicit `math.fma` order in `.strict`; when `cfg.beta == 0.0`, existing `dst` entries are not read; strictly disjoint `dst`; error-atomic)
- `gemm(a tensor.TensorView[f64], b tensor.TensorView[f64], cfg GemmConfig, order tensor.MemoryOrder) !tensor.Tensor[f64]` (requires `cfg.beta == 0.0`, failing closed with `err_invalid_policy` otherwise)
- `trsv_into(a tensor.TensorView[f64], b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64], tri TriangularKind, diag DiagonalKind, trans TransposeOp, cfg FactorConfig) !` (when `diag == .unit`, stored diagonal entries are ignored; error-atomic: stages results before committing to `dst`)

## Factorizations (`factor.v`)

All factorizations are single-owner containers backed by `memory.Buffer` with
idempotent `destroy()` (unconditionally destroying every owned buffer field so
partial initialization rollbacks leak 0 bytes). Zero values fail closed with
`err_uninitialized`. Scale-invariant relative thresholds use $s = \|A\|_\infty$:
when $s == 0.0$, LU fails with `err_singular_matrix`, Cholesky fails with
`err_not_positive_definite`, and QR reports `rank() == 0`.

- **`LuFactor` (PA = LU with partial pivoting, square $n \times n$, $n \ge 1$):**
  - `lu(a tensor.TensorView[f64], cfg FactorConfig) !LuFactor` (rejects any pivot $|p| \le \text{cfg.pivot\_tol} \cdot \|A\|_\infty$)
  - `is_valid() bool`, `dim() int`, `pivot_sign() int`, `determinant() !f64`,
    `rcond_l1() !f64` (exact 1-norm reciprocal condition number $1 / (\|A\|_1 \|A^{-1}\|_1)$ computed via column solves of $PA=LU$ without storing $A^{-1}$),
    `copy_l_into(mut dst tensor.TensorMutView[f64]) !`,
    `copy_u_into(mut dst tensor.TensorMutView[f64]) !`,
    `copy_pivots_into(mut dst []int) !int`,
    `solve_into(b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64]) !` (1D `[n]` or 2D `[n, k]` RHS; error-atomic),
    `solve(b tensor.TensorView[f64]) !tensor.Tensor[f64]`,
    `destroy()`.
- **`QrFactor` (Column-pivoted Householder QR $A P = Q R$, $m \times n$ with $m \ge n \ge 1$):**
  - `qr(a tensor.TensorView[f64], cfg FactorConfig) !QrFactor` (column pivoting guarantees $|R_{00}| \ge \dots \ge |R_{n-1,n-1}|$; numerical `rank()` counts $|R_{ii}| > \text{cfg.pivot\_tol} \cdot \|A\|_\infty$, or `0` for the zero matrix)
  - `is_valid() bool`, `rows() int`, `cols() int`, `rank() int`, `is_full_rank() bool`,
    `r_diag_min() !f64`, `r_diag_max() !f64`,
    `copy_q_into(mut dst tensor.TensorMutView[f64]) !` (thin $m \times n$),
    `copy_r_into(mut dst tensor.TensorMutView[f64]) !` (thin $n \times n$),
    `copy_col_perm_into(mut dst []int) !int` (column permutation $P$ so column $j$ of $A P$ is column `perm[j]` of $A$),
    `apply_qt_into(b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64]) !` (applies thin $Q^T$ ($n \times m$) into `[n]` or `[n, k]` `dst`),
    `solve_least_squares_into(b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64]) !` (unpermutes by $P$ back to original coordinates; fails with `err_rank_deficient` when `rank() < cols()`),
    `solve_least_squares(b tensor.TensorView[f64]) !tensor.Tensor[f64]`,
    `destroy()`.
- **`CholeskyFactor` (SPD $A = L L^T$, square $n \times n$, $n \ge 1$):**
  - `cholesky(a tensor.TensorView[f64], cfg FactorConfig) !CholeskyFactor` (uses unblocked factorization for $n < 32$ and right-looking blocked Cholesky with TRSM and packed `4x4` SYRK for $n \ge 32$; verifies $\|A\|_\infty > 0$, $|A_{ij} - A_{ji}| \le \text{cfg.symmetry\_tol} \cdot \|A\|_\infty$, averages $(A_{ij}+A_{ji})/2$, and enforces positive pivots $d > \text{cfg.pivot\_tol} \cdot \|A\|_\infty$ with exact sequential strict-FMA verification against the original diagonal for borderline `.strict` pivots).
  - `is_valid() bool`, `dim() int`, `log_determinant() !f64`, `rcond_l1() !f64`,
    `copy_l_into(mut dst tensor.TensorMutView[f64]) !`,
    `solve_into(b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64]) !`,
    `solve(b tensor.TensorView[f64]) !tensor.Tensor[f64]`,
    `destroy()`.

## High-Level Linear Solvers (`solve.v`)

- `pub struct SolveReport { pub: method SolveMethod, residual_l2 f64, rel_residual f64, rcond f64, rank int }`
  - `rcond`: exact 1-norm `rcond_l1` for `.lu` and `.cholesky`; `r_diag_min / r_diag_max` for `.qr` (`0.0` when `r_diag_max == 0`).
  - `rel_residual`: `0.0` when `||A||_F * ||x||_2 + ||b||_2 == 0.0`, otherwise `residual_l2 / (||A||_F * ||x||_2 + ||b||_2)`.
  - `rank`: `n` for `.lu` and `.cholesky`; `QrFactor.rank()` for `.qr`.
- `solve_into(a tensor.TensorView[f64], b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64], method SolveMethod, cfg FactorConfig) !SolveReport` (`.qr` supports both square and overdetermined $m \ge n$ full-rank systems)
- `solve(a tensor.TensorView[f64], b tensor.TensorView[f64], method SolveMethod, cfg FactorConfig) !tensor.Tensor[f64]`
- `solve_least_squares(a tensor.TensorView[f64], b tensor.TensorView[f64], cfg FactorConfig) !tensor.Tensor[f64]`
- `residual_l2(a tensor.TensorView[f64], x tensor.TensorView[f64], b tensor.TensorView[f64], nan_policy kernels.NanPolicy) !f64`
