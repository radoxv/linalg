# Architecture and Import DAG

`radoxv/linalg` is a Phase 07 scientific-computing library in the `radoxv` V6
ecosystem. It provides four cohesive mathematical surfaces without introducing
a universal numeric supertype or duplicating lower-layer containers.

## Module Topology

```text
           linalg.signal      linalg.optimize      linalg.autodiff
                 \                  |                    /
                  \                 |                   /
                   v                v                  v
                                 linalg
                      (dense BLAS, LU, QR, Cholesky, solve)
                                    |
          +------------+------------+------------+------------+
          v            v            v            v
    radoxv/tensor  radoxv/kernels  radoxv/memory  radoxv/base
```

- **Root module `linalg`:** operates directly on `tensor.Tensor[f64]`,
  `tensor.TensorView[f64]`, and `tensor.TensorMutView[f64]` backed by
  `memory.Buffer[f64]` and delegates inner products and compensated reductions
  to `tensor` and `kernels`.
- **`linalg.signal`:** owns `Complex`, reusable `FftPlan` (radix-2 and
  5-smooth mixed-radix 2/3/5 Cooley-Tukey with Bluestein chirp-z fallback),
  `Window`, `FirFilter`, `IirFilter` (Schur-Cohn BIBO stability verification),
  and polyphase FIR `Resampler`.
- **`linalg.optimize`:** owns two-phase Simplex LP (`Problem`, `Solver`,
  `Solution`, `VarId`) and continuous optimization (`Objective`, Barzilai-Borwein
  projected gradient, L-BFGS) with cooperative cancellation and monotonic
  deadlines via `import base.context as bctx`.
- **`linalg.autodiff`:** owns forward-mode `Dual`, bounded reverse-mode `Tape`
  with generation-checked `Var` handles, and finite-difference `GradientCheck`.
- **Sibling independence:** `signal`, `optimize`, and `autodiff` never import
  one another. Callers compose them freely at application level (for example,
  driving `optimize.minimize` with gradients computed on an `autodiff.Tape`, as
  shown in `examples/optimize/`).

## Runtime Dependency Policy (Enforced by `tools/check_imports.py`)

- **Allowed external V repositories:** exclusively `radoxv/base`,
  `radoxv/memory`, `radoxv/kernels`, and `radoxv/tensor`.
- **Allowed `vlib` imports in production:** `math` and `sync.stdatomic` (for
  monotonic opaque IDs on `Problem` and `Tape`).
- **Forbidden in production:** `drift_v`, `log` (`vlib/log`), `os`, and any
  lateral or higher ecosystem repository.
- **Dev/verification plane:** native unit/law tests (`*_test.v`), runnable
  examples (`examples/`), and DRIFT bridge tests (`tools/drift/tests/`) stay
  strictly outside production modules.

## Design Boundaries

- **Pure-V baselines first:** v0.1.x ships deterministic pure-V algorithms
  with zero external C library linkage (no BLAS/LAPACK, FFTW, or HiGHS FFI).
  External provider adapters may be added later behind explicit opt-in
  boundaries without changing the core value/error contracts.
- **CPU host execution only:** non-CPU `tensor.Device` views fail closed with
  `err_unsupported_device`.
- **No matrix inversion for linear solves:** `solve` and `solve_into` always
  factorize (`LuFactor`, `CholeskyFactor`, `QrFactor`) and perform triangular
  substitutions rather than forming $A^{-1}$.
