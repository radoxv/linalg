# API Design Standard

`radoxv/linalg` implements V6 Design Standard 0.2 consistently with
`radoxv/base`, `radoxv/memory`, `radoxv/kernels`, and `radoxv/tensor`.

## Core Principles

1. **Native first:** use V's `?T`, `!T`, `IError`, `[]T`, and concrete structs.
   No custom `Result[T]` wrappers, global singletons, or universal numeric
   supertypes.
2. **Dogfood lower layers:** dense vectors and matrices reuse
   `tensor.Tensor[f64]`, `tensor.TensorView[f64]`, `tensor.TensorMutView[f64]`,
   and `memory.Buffer[f64]`; cancellation and deadlines reuse
   `import base.context as bctx`; floating-point and aliasing policies reuse
   `kernels.FpMode`, `kernels.NanPolicy`, and `memory.AliasPolicy`.
3. **Mechanism separated from policy:** every mode, policy, or status enum
   defines `.unset` as its first value (`0`) and fails closed. Every `*Config`
   struct exposes `pub fn (c XConfig) validate() !` and rejects zero values;
   named presets (e.g., `strict_factor_config`, `strict_gemm_config`,
   `strict_lp_config`, `strict_tape_config`) provide concise one-line
   construction without hidden defaults.
4. **Canonical `*_into` signature ordering:** every free `*_into` function uses
   `(inputs..., mut dst, policy/limits...)` with canonical destination name
   `dst`. On `copy_*_into` methods, `mut dst` immediately follows the receiver.
5. **No boolean validity input fields:** public input structs never expose
   `pub: valid bool` or `pub: initialized bool`; validity is queried via
   `is_valid() bool` or checked via `validate() !`.
6. **Status vs solution separation:** optimization outcomes carry an explicit
   `SolveStatus`; primal extraction via `value(id) ?f64` returns `none`
   whenever `status()` does not permit a primal solution.
7. **Error atomicity:** every mutating `*_into`, `add_variable`,
   `add_constraint`, `process_into`, `push_into`, and tape operation validates
   policies, bounds, shapes, handles, aliasing, and finiteness before mutating
   live state or `dst`.

## Disjoint Stable Error Codes (`190000..194999`)

All errors use `base.errors.new_literal(code, category, msg)` so callers branch
on `errors.code_of(err)` or `errors.category_of(err)`, never message text.
Lower-layer errors intercepted from `base.resources`, `memory`, `kernels`, or
`tensor` are translated into the local range and released via
`base.errors.destroy_error(err)` so `-gc none` builds leak 0 bytes.

| Module | Code range | Prefix summary |
| --- | --- | --- |
| `linalg` | `190000..190999` | `190001..190014` (policy, uninitialized, shape, NaN/Inf, overlap, singular, non-SPD, rank-deficient, overflow, OOB, alloc, limit, device, internal) |
| `linalg.signal` | `191000..191999` | `191001..191013` (policy, uninitialized, length, length mismatch, NaN/Inf, overlap, unstable filter, invalid rate, overflow, alloc, limit, device, internal) |
| `linalg.optimize` | `192000..192999` | `192001..192014` (policy, uninitialized, invalid problem, invalid variable, NaN/Inf, no primal solution, invalid limit, limit exceeded, overflow, alloc, length mismatch, nil callback, callback failed, internal) |
| `linalg.autodiff` | `193000..193999` | `193001..193015` (policy, uninitialized, domain error, NaN/Inf, invalid handle, limit exceeded, length mismatch, nil callback, overflow, alloc, shape mismatch, device, no gradients, callback failed, internal) |
| Reserved | `194000..194999` | Reserved for future `radoxv/linalg` submodules |

## API Review Checklist

- [ ] Every public verb matches Design Standard 0.2 (`new_*`, `as_*`, `*_into`,
      `copy_*_into`, `validate`, `reset`, `destroy`).
- [ ] Every `pub struct`, `pub enum`, and `pub fn` has a concise docstring.
- [ ] Zero-value structs, `.unset` policies, and stale handles fail closed.
- [ ] Mutating operations preserve error atomicity on every rejection path.
- [ ] Negative cases, independent reference oracles, and DRIFT contracts cover
      all promised invariants.
