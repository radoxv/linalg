# linalg

[![CI](https://img.shields.io/github/actions/workflow/status/radoxv/linalg/ci.yml?branch=main&label=CI&style=flat-square)](https://github.com/radoxv/linalg/actions/workflows/ci.yml)
![V 0.5.3](https://img.shields.io/badge/V-0.5.3-5D87BF?style=flat-square)
[![License: MIT](https://img.shields.io/badge/license-MIT-455A64?style=flat-square)](LICENSE)
[![Sponsor](https://img.shields.io/badge/sponsor-rad--ox-EA4AAA?style=flat-square&logo=githubsponsors)](https://github.com/sponsors/rad-ox)

Dense linear algebra, DSP/FFT filtering, continuous optimization, and
automatic differentiation for V, built directly over `radoxv/tensor`.

- **Pure-V CPU baselines:** zero external C libraries (no BLAS/LAPACK, FFTW, or HiGHS linkage required).
- **Explicit numerical controls:** norms, factorization configs, FFT normalization, IIR stability margins, solver budgets, and tolerances are caller-supplied.
- **GC and `-gc none`:** factorizations, plans, filters, problems, and tapes clean up via `destroy()`; Linux CI checks 0 leaks under ASan/LSan/UBSan.

## Installation

Add `linalg` and its direct dependencies to your `v.mod` (exact tested refs live in [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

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

For verified multi-module installation from pinned release tarballs, see the
[organization distribution guide](https://github.com/radoxv/.github/blob/main/README.md#ecosystem-bill-of-materials-bom-and-clean-room-smoke-test)
([`ecosystem/versions.json`](https://github.com/radoxv/.github/blob/main/ecosystem/versions.json)
and [`tools/bootstrap_vmodules.py`](https://github.com/radoxv/.github/blob/main/tools/bootstrap_vmodules.py)).

## Quick Start

Solve a symmetric positive-definite system with Cholesky factorization and
compute a reverse-mode gradient on an `autodiff` tape:

```v
module main

import base.errors
import linalg
import linalg.autodiff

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

See [`examples/basic/`](examples/basic/) (GEMM, LU/QR/Cholesky),
[`examples/signal/`](examples/signal/) (FFT, windows, FIR/IIR, resampling), and
[`examples/optimize/`](examples/optimize/) (Simplex LP, L-BFGS, autodiff), all
verified leak-free under `-gc none` with `make lsan`.

## Modules

| Module | Import | Summary |
| :--- | :--- | :--- |
| [Linalg](docs/modules/linalg.md) | `import linalg` | Dense `f64` vectors/matrices over `tensor`, `gemv_into`, packed-panel `gemm_into`, `LuFactor`, `QrFactor`, blocked `CholeskyFactor`, `solve` |
| [Signal](docs/modules/signal.md) | `import linalg.signal` | `Complex`, radix-2/mixed-radix (2/3/5)/Bluestein `FftPlan`, `Window`, `FirFilter`, overlap-save `FftFirFilter`, stability-checked `IirFilter`, polyphase `Resampler` |
| [Optimize](docs/modules/optimize.md) | `import linalg.optimize` | Two-phase Simplex LP (`Problem`, `Solver`, `Solution`), Barzilai-Borwein projected gradient, L-BFGS, context cancellation |
| [Autodiff](docs/modules/autodiff.md) | `import linalg.autodiff` | Forward-mode `Dual`, reverse-mode `Tape` with generational `Var` handles, `GradientCheckConfig`/`GradientCheckReport` |

## Scope & Limits

- **Host CPU `f64` only in `v0.2.0`:** non-CPU `tensor.Device` views return `err_unsupported_device`; decompositions cover LU, QR, and Cholesky (no SVD or eigensolver in `v0.2.0`).
- **Continuous optimization only:** `linalg.optimize` handles dense LP and smooth/box-constrained problems (no integer/MIP branch-and-bound); `SolveStatus` never conflates `.approximate` or limit hits with `.optimal`.
- **Autodiff conventions:** `abs(0.0)` uses subgradient `0.0`; singular derivatives (`sqrt(0.0)`, `ln(<= 0)`, division by zero) return errors.

## Documentation

- [Architecture & Import DAG](docs/architecture.md) · [API Design](docs/api-design.md)
- [Ownership & Lifetime (`-gc none`)](docs/ownership-lifetime.md) · [Mathematical Laws](docs/laws.md)
- [Behaviour Contracts (DRIFT)](docs/contract.md) · [Testing](docs/testing.md) · [Governance](docs/governance.md) · [Evidence](docs/evidence.md) · [Release Checklist](docs/release.md)

## Verification & Development

Pins live in [`.v-version`](.v-version), [`tools/v-commit`](tools/v-commit),
[`vlint.toml`](vlint.toml), [`tools/drift/cli-version`](tools/drift/cli-version),
and [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (5 contracts / 58
cases). Install `base`, `memory`, `kernels`, and `tensor`
in `~/.vmodules` or as sibling checkouts.

```sh
V_C_ERROR_BUG_REPORT_DISABLED=1 make check   # full local verification gate
make package                                  # reproducible source archive and SHA256SUMS in .build/dist
```

<details>
<summary>Individual verification targets</summary>

`make check-imports`, `make check-docs`, `make ext-probe`, `make fmt`, `make vet`, `make test`, `make lsan`, `make lint`, `make drift-check`, `make drift-gate`, and `make bridge-provenance`.

</details>

Shared CI in [`radoxv/.github`](https://github.com/radoxv/.github) runs docs
checks, native Linux/Windows tests, Linux ASan/LSan/UBSan checks, `vlint`, and
DRIFT schema validation. The mutation-backed DRIFT gate runs locally and on
protected releases.

## Community & Support

- [Contributing](https://github.com/radoxv/.github/blob/main/CONTRIBUTING.md) · [Code of Conduct](https://github.com/radoxv/.github/blob/main/CODE_OF_CONDUCT.md)
- [Support](https://github.com/radoxv/.github/blob/main/SUPPORT.md) · [Security reporting](.github/SECURITY.md) · [Changelog](CHANGELOG.md)
- Sponsor development on GitHub Sponsors: [rad-ox](https://github.com/sponsors/rad-ox)

## License

MIT — see [`LICENSE`](LICENSE).
