# Ownership, Lifetime, and `-gc none` Safety

`radoxv/linalg` supports both V's default GC and `-gc none` manual memory
management. V does not enforce compile-time borrow lifetimes; every public type
therefore declares explicit ownership, handle invalidation, and teardown rules.

## Ownership Classification

| Type | Ownership | Backing storage | Teardown under `-gc none` |
| --- | --- | --- | --- |
| `FactorConfig`, `GemmConfig`, `SolveReport`, `Complex`, `FftConfig`, `ResamplerConfig`, `ProblemLimits`, `LpSolverConfig`, `ContinuousConfig`, `Solver`, `VarId`, `Dual`, `Var`, `TapeConfig`, `GradientCheckConfig`, `GradientCheckReport` | Pure value (stack only) | Inline scalar fields | None required; freely copyable |
| `FirConfig`, `FftFirConfig`, `IirConfig` | Borrowed input config | Caller-owned `[]f64` tap/coefficient slices (deep-copied / transformed by `new_fir_filter`, `new_fft_fir_filter`, `new_iir_filter`) | Caller retains ownership of passed slices |
| `tensor.TensorView[f64]`, `tensor.TensorMutView[f64]`, `memory.View[f64]` | Non-owning view | Borrowed pointer + layout | None (no `destroy()`); raw borrow invalidated immediately when owner is destroyed or resized |
| `LuFactor`, `QrFactor`, `CholeskyFactor` | Single owner | `memory.Buffer[f64]` (and `memory.Buffer[int]` pivots/col_perm) | Call `mut f.destroy()` once (idempotent; unconditionally destroys all buffer fields so partial-init rollback leaks 0 bytes) |
| `FftPlan` | Single owner | Preallocated `memory.Buffer[Complex]` twiddles and scratch buffers | Call `mut p.destroy()` once (idempotent; `transform_into` performs 0 heap allocations) |
| `Window`, `FirFilter`, `FftFirFilter`, `IirFilter`, `Resampler` | Single owner | `memory.Buffer[f64]` weights/taps/coefficients, delay/overlap state, and (for `FftFirFilter`) owned `FftPlan` + `memory.Buffer[Complex]` spectrum scratch | Call `mut x.destroy()` once (idempotent; `reset()` clears state while preserving capacity) |
| `Problem`, `Solution`, `Objective` | Single owner | `memory.Buffer[f64]` / `memory.Buffer[int]` problem/primal/bounds storage | Call `mut x.destroy()` once (idempotent) |
| `Tape` | Single owner | Fixed-capacity `memory.Buffer[TapeNode]` and `memory.Buffer[f64]` adjoints (optional `base.resources.Budget`) | Call `mut t.destroy()` once (idempotent; `reset()` increments `generation` and invalidates prior `Var` handles) |

## Handle, Borrow & Aliasing Rules

1. **Views borrowed from `tensor.Tensor[f64]` or `Window.as_view()`:** `linalg`
   operations borrow `tensor.TensorView[f64]` / `tensor.TensorMutView[f64]`
   solely for the duration of the call and never retain raw pointers after
   returning. `Window.as_view()` is a raw non-owning `memory.View[f64]` borrow
   that cannot detect destruction of `Window`; callers must keep `Window` alive
   across all uses of the view.
2. **Stale and cross-owner handles (`Var`, `VarId`):**
   - `autodiff.Var` embeds `(tape_id, generation, index)`. Calling
     `tape.reset()` increments `generation`, causing every previously issued
     `Var` to fail closed on that live tape with `err_invalid_handle` (`grad()`
     returns `none`). Passing a `Var` created by tape A into tape B fails
     closed with `err_invalid_handle`. Operating on a destroyed or zero-value
     `Tape` fails closed with `err_uninitialized` (`grad()` returns `none`).
   - `optimize.VarId` embeds `(problem_id, index)`. Passing a `VarId` from
     problem A into a `Solution` of problem B returns `none` from `value(id)`.
3. **Callback `user_data voidptr` lifetimes & rollback scope:** callers passing
   `user_data` to `optimize.Objective`, `autodiff.derivative`,
   `autodiff.directional_derivative`, `autodiff.gradient_forward_into`,
   `autodiff.check_derivative`, or `autodiff.check_gradient` must keep the
   pointed-to state alive for every evaluation call, and callbacks must not
   retain or resize borrowed `x`/`grad` slices. `Objective.evaluate_into` and
   `minimize` supply callbacks with private staged gradient buffers before
   committing to `dst`; caller-owned side effects inside user callbacks are
   outside the library's rollback guarantee.
4. **Aliasing & overlap matrix:**

| Operation group | Overlap contract | Error atomicity |
| --- | --- | --- |
| `gemv_into`, `gemm_into`, `trsv_into`, `solve_into`, `LuFactor`/`QrFactor`/`CholeskyFactor` `solve_into` | `dst` must be strictly disjoint from all input views (`err_overlap_denied`) | Inputs validated & staged before committing to `dst`; `dst` unchanged on any error |
| `FftPlan.transform_into`, `Window.apply_into`, `FirFilter.process_into`, `FftFirFilter.process_into`, `IirFilter.process_into` | Explicit `memory.AliasPolicy`: `.forbid_overlap` rejects any byte-span overlap (`err_overlap_denied`); `.allow_overlap` stages safely (handles exact in-place and arbitrary shifted overlap without corrupting unread samples) | Inputs and lengths validated before mutating `dst` or filter delay/overlap state |
| `Resampler.push_into` | `dst` must be strictly disjoint from `input` (`err_overlap_denied`); `dst.len >= max_output_len(input.len)` (`err_length_mismatch`) | Validates overlap, finiteness, and output length before mutating history/phase or `dst` |
| `Tape.matvec_into` | Arbitrary overlap between `x` and `dst` allowed (publishes row-end handles only after recording) | Checks `cap - len >= required` before recording any node; `dst` untouched on failure |
| `Objective.evaluate_into`, `gradient_forward_into` | Arbitrary overlap between `x` and `dst` allowed (staged gradient buffer) | `dst` untouched if callback fails or yields non-finite values |

## Error Teardown & `-gc none` Rules

- Always release handled `IError` values via `base.errors.destroy_error(err)`
  under `-gc none`.
- Every multi-step constructor and allocating solver guards intermediate
  allocations with `mut ok := false; defer { if !ok { ... } }` so error paths
  leak 0 bytes.
- Every owning container pre-sizes buffers up front (`memory.buffer[T](n)` or
  pre-capped `[]T{cap: n}`) and frees them deterministically in idempotent
  `destroy()`.
- Concurrency: owning factorizations, plans, filters, resamplers, problems,
  objectives, and tapes are **not** thread-safe for concurrent mutation.
  Immutable `LuFactor`, `QrFactor`, `CholeskyFactor`, `Problem`, and `Solution`
  instances may be queried concurrently if not mutated or destroyed concurrently
  (note `FftPlan.transform_into` uses internal mutable scratch and requires
  external synchronization or one plan per worker thread).
