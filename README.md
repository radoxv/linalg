# linalg

[![CI](https://github.com/radoxv/linalg/actions/workflows/ci.yml/badge.svg)](https://github.com/radoxv/linalg/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-rad--ox-ea4aaa?logo=githubsponsors)](https://github.com/sponsors/rad-ox)

Explicit-policy dense linear algebra, digital signal processing, numerical
optimization, and automatic differentiation for **V**.

- Separate mechanism from policy: floating-point evaluation (`kernels.FpMode`),
  NaN handling (`kernels.NanPolicy`), view aliasing (`memory.AliasPolicy`),
  norms (`NormKind`), triangular/transpose modes, solver methods, FFT
  direction/normalization, window symmetry, IIR stability margins, LP sense and
  tolerances, continuous line-search parameters, and finite-difference check
  methods are always explicit. Unset enums and zero-value structs fail closed.
- Built directly on lower ecosystem layers without duplicating tensors, views,
  buffers, scalar kernels, or cancellation contexts:
  [`radoxv/base`](https://github.com/radoxv/base),
  [`radoxv/memory`](https://github.com/radoxv/memory),
  [`radoxv/kernels`](https://github.com/radoxv/kernels), and
  [`radoxv/tensor`](https://github.com/radoxv/tensor) are the sole runtime
  dependencies (Phase 07 acyclic DAG).
- Supports default GC and `-gc none` (with ASan/LSan/UBSan 0-leak verification
  via `make lsan`). Every owning factorization, plan, filter, resampler,
  problem, solution, objective, and tape exposes idempotent `destroy()`.

## Installation

Add `linalg` and its runtime dependencies to your `v.mod`:

```v
Module {
	name: 'my_app'
	version: '0.1.0'
	dependencies: [
		'https://github.com/radoxv/linalg',
		'https://github.com/radoxv/tensor',
		'https://github.com/radoxv/kernels',
		'https://github.com/radoxv/memory',
		'https://github.com/radoxv/base',
	]
}
```

## Quick Start

Solve an SPD linear system without matrix inversion, run a normalized FFT,
solve a bounded LP with a cooperative context, and verify a reverse-mode
gradient with `autodiff`.

```v
module main

import base.context as bctx
import base.errors
import linalg
import linalg.autodiff
import linalg.optimize
import linalg.signal

fn run() ! {
	mut a := linalg.new_matrix(2, 2, [4.0, 1.0, 1.0, 3.0], .row_major)!
	defer {
		a.destroy()
	}
	mut b := linalg.new_vector([1.0, 2.0])!
	defer {
		b.destroy()
	}
	mut x := linalg.solve(a.as_view()!, b.as_view()!, .cholesky, linalg.strict_factor_config())!
	defer {
		x.destroy()
	}
	assert x.numel() == 2

	mut plan := signal.new_fft_plan(signal.FftConfig{
		len:            4
		sample_rate_hz: 1000.0
		direction:      .forward
		normalization:  .unscaled
		nan_policy:     .reject
	})!
	defer {
		plan.destroy()
	}
	mut spectrum := []signal.Complex{len: 4}
	defer {
		unsafe { spectrum.free() }
	}
	plan.transform_real_into([1.0, 0.0, 0.0, 0.0], mut spectrum)!
	assert spectrum[0].re == 1.0

	mut prob := optimize.new_problem(.maximize, optimize.ProblemLimits{
		max_vars:        2
		max_constraints: 2
	})!
	defer {
		prob.destroy()
	}
	v0 := prob.add_variable(3.0, 0.0, 10.0)!
	_ = prob.add_constraint([1.0], .le, 4.0)!
	solver := optimize.new_solver(optimize.strict_lp_config(64)!)!
	ctx := bctx.background()
	mut sol := solver.solve(&ctx, &prob)!
	defer {
		sol.destroy()
	}
	assert sol.status() == .optimal
	_ = sol.value(v0) or { return error('missing primal value') }

	mut tape := autodiff.new_tape(autodiff.strict_tape_config(16)!)!
	defer {
		tape.destroy()
	}
	p := tape.param(3.0)!
	y := tape.square(p)!
	tape.backward(y)!
	g := tape.grad(p) or { return error('missing gradient') }
	assert g == 6.0
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('linalg quick start failed')
		exit(1)
	}
}
```

See the runnable examples in [`examples/basic/`](examples/basic/) (blocked
GEMM, LU/QR/Cholesky factorizations, linear solve),
[`examples/signal/`](examples/signal/) (FFT, windows, FIR/IIR filtering,
polyphase resampling), and [`examples/optimize/`](examples/optimize/) (LP
Simplex, continuous L-BFGS/projected gradient, and `autodiff` composition).

## Modules

| Module | Import | Use it for |
| --- | --- | --- |
| [Linalg](docs/modules/linalg.md) | `import linalg` | Dense `f64` vectors and matrices over `tensor.Tensor[f64]` / `TensorView[f64]`, BLAS-style `dot`, norms, `gemv_into`, cache-blocked `gemm_into`, `trsv_into`, `LuFactor` (partial pivoting, determinant, `rcond_l1`), `QrFactor` (Householder QR, rank, least squares), `CholeskyFactor` ($LL^T$, `log_determinant`), and `solve` / `solve_into` |
| [Signal](docs/modules/signal.md) | `import linalg.signal` | `Complex`, reusable `FftPlan` (radix-2 Cooley-Tukey and arbitrary-length Bluestein with explicit sampling rate and normalization), `Window` (periodic/symmetric `hann`, `hamming`, `blackman`, `bartlett`, `rectangular`), stateful `FirFilter` / Schur-Cohn BIBO-checked `IirFilter`, and polyphase FIR `Resampler` |
| [Optimize](docs/modules/optimize.md) | `import linalg.optimize` | Two-phase Simplex LP (`Problem`, `Solver`, `Solution`, `VarId`, `SolveStatus`), box-constrained and unconstrained continuous optimization (`Objective`, Barzilai-Borwein projected gradient, L-BFGS), explicit tolerances/budgets, and `base.context` cancellation/deadlines |
| [Autodiff](docs/modules/autodiff.md) | `import linalg.autodiff` | Forward-mode `Dual` (`derivative`, `directional_derivative`, `gradient_forward_into`), bounded reverse-mode `Tape` with generation/tape-ID-checked `Var` handles and tensor `matvec_into`, and finite-difference `GradientCheck` |

## Documentation

- [Architecture and import DAG](docs/architecture.md) · [API design](docs/api-design.md)
- [Ownership, lifetime, and `-gc none` safety](docs/ownership-lifetime.md) · [Mathematical laws](docs/laws.md)
- [DRIFT contracts](docs/contract.md) · [Testing](docs/testing.md) · [Governance](docs/governance.md) · [Evidence](docs/evidence.md)
- [Release checklist](docs/release.md)

## Scope and Non-Guarantees

- Pure-V deterministic CPU baselines in `v0.1.0` with zero external C
  libraries (no BLAS/LAPACK, FFTW, or HiGHS binary linkage). Native C/SIMD
  provider adapters are deferred behind explicit opt-in boundaries.
- Linear algebra, DSP, optimization, and automatic differentiation operate on
  IEEE-754 `f64` host CPU tensors and slices. Non-CPU `tensor.Device` views
  fail closed with `err_unsupported_device`.
- `linalg.optimize` implements dense two-phase Simplex (continuous LP, no
  integer/MIP branch-and-bound in `v0.1.0`), Barzilai-Borwein projected
  gradient, and L-BFGS. Convergence guarantees apply only within the declared
  tolerances, iteration/evaluation budgets, and problem convexity/smoothness
  assumptions; `SolveStatus` never conflates `.approximate`, `.infeasible`,
  `.unbounded`, `.iteration_limit`, `.time_limit`, or `.canceled` with
  `.optimal`.
- `linalg.autodiff` differentiates deterministic scalar and vector/matrix
  expressions independently of ML training/inference runtimes. Non-smooth
  subgradient convention (`abs(0.0)` derivative = `0.0`) is documented
  explicitly; singular derivatives (`sqrt(0.0)`, `ln(<= 0)`, division by zero)
  fail closed.
- V does not enforce compile-time borrow checking. Lifetime safety of borrowed
  views, `Objective` callback `user_data`, and single-owner `destroy()` under
  `-gc none` are documented runtime contracts verified by ASan/LSan/UBSan and
  tests, not static compiler proofs.

## Verification & Development

Pinned toolchain, lint policy, dependency versions, and DRIFT metadata live in
[`.v-version`](.v-version), [`tools/v-commit`](tools/v-commit),
[`vlint.toml`](vlint.toml), [`.github/workflows/ci.yml`](.github/workflows/ci.yml)
(`v_deps`), and [`tools/drift/cli-version`](tools/drift/cli-version)
(5 contracts / 56 cases). Install `radoxv/base`, `radoxv/memory`,
`radoxv/kernels`, and `radoxv/tensor` in `~/.vmodules` or check them out as
siblings under the same parent directory.

```sh
make check   # imports, docs and Quick Start, external probe, fmt, vet, tests,
             # ASan/LSan/UBSan, lint, DRIFT with mutants, bridge provenance
make package # reproducible source archive and SHA256SUMS in .build/dist
```

[Organization CI](https://github.com/radoxv/.github) runs documentation checks,
native Linux and Windows tests, external consumer probes, and Linux sanitizer
and lint checks. `make lsan` compiles and runs every native test file and
example under `-gc none` with ASan/LSan/UBSan. The local DRIFT gate is
separate from ordinary CI; see [governance](docs/governance.md) and
[evidence](docs/evidence.md).

## Community & Support

- [Contributing](https://github.com/radoxv/.github/blob/main/CONTRIBUTING.md) · [Code of Conduct](https://github.com/radoxv/.github/blob/main/CODE_OF_CONDUCT.md)
- [Support](https://github.com/radoxv/.github/blob/main/SUPPORT.md) · [Security reporting](.github/SECURITY.md) · [Changelog](CHANGELOG.md)
- Sponsor development on GitHub Sponsors: [rad-ox](https://github.com/sponsors/rad-ox)

Released under the [MIT License](LICENSE).
