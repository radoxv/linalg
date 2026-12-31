# Module `linalg.autodiff` Specification

Import: `import linalg.autodiff`

Automatic differentiation submodule (V6 `autodiff` P2 surface), independent of
ML inference runtimes. Provides forward-mode `Dual`, bounded reverse-mode `Tape`
with generation/tape-ID-checked `Var` handles and differentiable tensor
`matvec_into`, and finite-difference `GradientCheck`.

## Error Codes (`193000..193999`)

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_invalid_policy` | `193001` | `invalid_input` | `.unset` enum (`NanPolicy`, `FiniteDiffMethod`) or invalid config |
| `err_uninitialized` | `193002` | `invalid_input` | Zero-value or destroyed `Tape` or `tensor.TensorView` |
| `err_domain_error` | `193003` | `invalid_input` | Division by zero, `sqrt(x <= 0)` derivative singularity, `ln(x <= 0)`, or invalid `pow` base/exponent |
| `err_nan_or_inf` | `193004` | `invalid_input` | Non-finite value or derivative under `kernels.NanPolicy.reject` |
| `err_invalid_handle` | `193005` | `invalid_input` | Zero-value `Var{}`, stale `Var` after `reset()`, or cross-tape `Var` on a live `Tape` |
| `err_limit_exceeded` | `193006` | `limit_exceeded` | `TapeConfig.max_nodes` reached or `base.resources.Budget` exhausted/closed |
| `err_length_mismatch` | `193007` | `invalid_input` | Mismatched vector/direction/gradient slice lengths |
| `err_nil_callback` | `193008` | `invalid_input` | Nil callback passed to forward-mode or `GradientCheck` drivers |
| `err_overflow` | `193009` | `invalid_input` | Checked node-count or byte-span overflow |
| `err_allocation_failed` | `193010` | `unavailable` | Backing `memory.Buffer` allocation failed |
| `err_shape_mismatch` | `193011` | `invalid_input` | Wrong tensor rank/dimensions in `params_from_tensor_into`, `matvec_into`, or `copy_grads_tensor_into` |
| `err_unsupported_device` | `193012` | `unsupported` | Non-CPU `tensor.Device` view supplied |
| `err_no_gradients` | `193013` | `invalid_input` | `copy_grads_into` / `copy_grads_tensor_into` called when `!has_gradients()` |
| `err_callback_failed` | `193014` | `unavailable` | User callback returned an error |
| `err_internal` | `193015` | `internal` | Unexpected lower-layer dependency error |

## Forward Mode (`autodiff/dual.v`)

- `pub struct Dual { pub: val f64, deriv f64 }` (pure stack value):
  - `dual(val f64, deriv f64) Dual`, `dual_const(val f64) Dual`, `dual_var(val f64) Dual`, `is_finite() bool`.
  - Chainable smooth ops: `add`, `sub`, `mul`, `neg`, `scale`, `add_const`, `square`, `exp`, `sin`, `cos`, `tanh`, `sigmoid`, `abs` (preserves `NaN`; documented subgradient `0.0` at `val == 0.0`).
  - Domain-checked ops returning `!Dual`: `div` (rejects `b.val == 0.0`), `sqrt` (rejects `val <= 0.0`), `ln` (rejects `val <= 0.0`), `pow` (rejects `val <= 0.0`), `pow_const` (rejects `val == 0.0 && p < 1.0 && p != 0.0`, or `val < 0.0 && p != math.trunc(p)`; uses parity-safe `p * (v / val) * deriv` for finite non-zero `v`), `tan` (rejects `math.cos(val) == 0.0`).
- Drivers:
  - `pub type ScalarDualFn = fn (Dual, voidptr) !Dual`
  - `pub type VectorDualFn = fn ([]Dual, voidptr) !Dual`
  - `derivative(f ScalarDualFn, x f64, user_data voidptr, nan_policy kernels.NanPolicy) !Dual`
  - `directional_derivative(f VectorDualFn, x []f64, direction []f64, user_data voidptr, nan_policy kernels.NanPolicy) !Dual`
  - `gradient_forward_into(f VectorDualFn, x []f64, mut dst []f64, user_data voidptr, nan_policy kernels.NanPolicy) !f64` (error-atomic: computes all partial derivatives before writing `dst`).

## Reverse Mode (`autodiff/tape.v`)

- `pub struct Var` (opaque stack handle encoding `tape_id`, `generation`, `index`): `is_valid() bool`, `index() int`.
- `pub struct TapeConfig { pub: max_nodes int, nan_policy kernels.NanPolicy }` with `validate() !` and `strict_tape_config(max_nodes int) !TapeConfig`.
- `Tape` (bounded single-owner Wengert tape; 0 reallocations after creation; idempotent `destroy()`):
  - `new_tape(cfg TapeConfig) !Tape`
  - `new_tape_with_budget(cfg TapeConfig, mut budget resources.Budget) !Tape`
  - `is_valid() bool`, `len() int`, `cap() int`, `generation() u64`, `has_gradients() bool`.
  - Leaves & inspection: `param(value f64) !Var`, `constant(value f64) !Var`,
    `params_from_slice_into(values []f64, mut dst []Var) !int`,
    `params_from_tensor_into(v tensor.TensorView[f64], mut dst []Var) !int`,
    `value(v Var) !f64`.
  - Recorded scalar operations (all error-atomic on handle/domain/capacity/NaN errors):
    `add`, `sub`, `mul`, `div`, `pow`, `neg`, `abs`, `square`, `sqrt`, `exp`,
    `ln`, `pow_const`, `sin`, `cos`, `tanh`, `sigmoid`, `scale`, `add_const`.
  - Recorded vector/matrix operations:
    `sum(vars []Var) !Var`, `dot(a []Var, b []Var) !Var`,
    `squared_norm(a []Var) !Var`,
    `matvec_into(a tensor.TensorView[f64], x []Var, mut dst []Var) !` (records $y = Ax$ atomically: verifies remaining capacity `cap - len >= required` before mutating tape and publishes row-end handles only after recording succeeds, so `x` and `dst` may safely alias).
  - Adjoint sweeps & lifecycle:
    `zero_grad() !`, `backward(loss Var) !` (fresh reverse sweep from seed `1.0`; error-atomic on non-finite adjoints under `.reject`),
    `backward_accumulate(loss Var, seed f64) !` (computes a fresh local sweep seeded with `seed` at `loss`, verifies finiteness under `nan_policy`, and adds the sweep contribution into `adjoints` without double-counting prior intermediate adjoints),
    `grad(v Var) ?f64` (`none` if tape is uninitialized/destroyed, `v` is invalid/stale/cross-tape, or no backward pass has run since creation/reset/node-append/`zero_grad`),
    `copy_grads_into(mut dst []f64, vars []Var) !int` (canonical `mut dst` immediately after receiver; fails with `err_no_gradients` if `!has_gradients()`),
    `copy_grads_tensor_into(mut dst tensor.TensorMutView[f64], vars []Var) !int` (canonical terminal `_into` and `mut dst` immediately after receiver),
    `reset()` (clears nodes and increments `generation`, invalidating all prior `Var` handles without reallocating),
    `destroy()` (idempotent; subsequent calls on a destroyed `Tape` fail closed with `err_uninitialized` and `grad()` returns `none`).

## Gradient Verification (`autodiff/check.v`)

- `pub enum FiniteDiffMethod { unset, forward, central }`
- `pub struct GradientCheckConfig { pub: method FiniteDiffMethod, step f64, abs_tol f64, rel_tol f64, nan_policy kernels.NanPolicy }`
  - `validate() !` rejects `.unset` enums, non-positive/non-finite `step`, negative/non-finite tolerances, or both `abs_tol == 0 && rel_tol == 0`.
  - `strict_gradient_check_config(step f64, abs_tol f64, rel_tol f64) !GradientCheckConfig` (`.central`, `.reject`).
- `pub type ScalarFn = fn (f64, voidptr) !f64`
- `pub type VectorFn = fn ([]f64, voidptr) !f64`
- `pub struct GradientCheckReport { pub: passed bool, max_abs_error f64, max_rel_error f64, worst_index int, checked_count int }`
  - Entry $i$ passes iff $|g_i - \hat{g}_i| \le \text{abs\_tol} + \text{rel\_tol} \cdot \max(|g_i|, |\hat{g}_i|)$.
- `check_derivative(f ScalarFn, x f64, analytic_deriv f64, user_data voidptr, cfg GradientCheckConfig) !GradientCheckReport` (fails closed with `err_invalid_policy` if `x + step == x` or central `x - step == x`)
- `check_gradient(f VectorFn, x []f64, analytic_grad []f64, user_data voidptr, cfg GradientCheckConfig) !GradientCheckReport` (fails closed with `err_invalid_policy` if `step` underflows at any coordinate)
