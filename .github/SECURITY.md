# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| Latest release (`0.1.x`) | Yes |

## Reporting a Vulnerability

Do not disclose vulnerabilities in public issues, discussions, or pull requests.
Use [GitHub Private Vulnerability Reporting](https://github.com/radoxv/linalg/security/advisories/new).

Include the affected version, OS and architecture, V version (`v version`),
a minimal reproduction, and the impact and conditions needed to trigger it.

## Security Model and Verification

- **Minimal acyclic dependencies.** `linalg`, `linalg.signal`,
  `linalg.optimize`, and `linalg.autodiff` depend exclusively on `radoxv/base`,
  `radoxv/memory`, `radoxv/kernels`, `radoxv/tensor`, and audited V `vlib`
  (`math`, `sync.stdatomic`), enforced by `python3 tools/check_imports.py`.
- **Fail-closed defaults and bounds verification.** Zero-value structs, `.unset`
  policy enums, invalid configs, shape and length mismatches, checked size
  overflows, singular/non-SPD/rank-deficient matrices, unstable IIR poles
  (Schur-Cohn check), stale or cross-tape `autodiff.Var` handles, cross-problem
  `optimize.VarId` handles, disallowed view overlaps, and non-finite inputs
  under `NanPolicy.reject` fail closed without mutating live state.
- **Explicit resource and time bounds.** LP problem size is capped by
  `ProblemLimits`, reverse-mode `Tape` nodes are capped by `TapeConfig.max_nodes`
  (with optional `base.resources.Budget`), and iterative solvers accept
  `base.context` cooperative cancellation and monotonic deadlines.
- **Manual-memory safety.** `make lsan` verifies 0 leaks/ASan/UBSan findings
  under `-gc none`, and `make lint` runs the `vlint.toml` policy with 0
  diagnostics.
- **Offline verification.** The Makefile exports
  `V_C_ERROR_BUG_REPORT_DISABLED=1` so V compiler checks do not send compile
  snippets externally. `make bridge-provenance` checks the vendored MIT DRIFT V
  bridge against `tools/drift/bridges/drift_v/PROVENANCE.sha256`.

See [`docs/release.md`](../docs/release.md) and [`docs/governance.md`](../docs/governance.md)
for release and repository controls.
