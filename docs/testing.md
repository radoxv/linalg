# Testing and Verification Strategy

`radoxv/linalg` combines four complementary verification layers:

1. **Native unit, negative, and boundary suites:**
   - Root: `linalg_test.v`
   - Submodules: `signal/signal_test.v`, `optimize/optimize_test.v`,
     `autodiff/autodiff_test.v`
   - Cover every error code, `.unset` policy, zero-value struct/handle,
     error-atomicity check, and edge dimension ($1 \times 1$, rectangular,
     prime/composite FFT sizes, degenerate LP vertices, singular derivatives).
2. **Fixed-seed mathematical law and differential oracle suites:**
   - Root: `linalg_laws_test.v`
   - Submodules: `signal/signal_laws_test.v`, `optimize/optimize_laws_test.v`,
     `autodiff/autodiff_laws_test.v`
   - Compare blocked GEMM against naive triple-loop reference, FFT against
     direct $O(N^2)$ DFT, LU/QR/Cholesky against direct reconstruction and
     residual checks, LP Simplex against independent feasibility/optimality
     oracles, and reverse-mode `Tape` against forward-mode `Dual` and central
     finite differences. Seeds are pinned deterministically via `kernels.random`.
3. **Manual-memory sanitizers and static policy (`-gc none`):**
   - `make lsan` compiles and executes every `*_test.v` binary and every
     `examples/*/main.v` directly under `-gc none` with GCC ASan, LSan
     (`exitcode=23`), and UBSan (`halt_on_error=1`). Zero leaks and zero UB are
     mandatory.
   - `make lint` enforces all rules declared in `vlint.toml` (`version = 2`,
     `gc_none = true`).
   - `make ext-probe` compiles and executes an external `VMODULES` consumer
     under both default GC and `-gc none`.
4. **DRIFT contracts & mutant sensitivity:**
   - `make drift-check`, `make drift-gate`, and `make bridge-provenance` run
     all 5 contracts (56 cases) and contract mutants under `-W -gc none`.

| Gate | Command | Scope & Claim Limit |
| --- | --- | --- |
| Import DAG | `make check-imports` | Static allow-list & cycle check; not a full VPM resolver |
| Docs & Quick Start | `make check-docs` | Links, version parity, contract counts, Quick Start `-W -gc none -check` |
| Format & Vet | `make fmt && make vet` | Every `.v` file including `*_test.v` and `examples/` |
| Native tests & examples | `make test` | Linux & Windows CI under default GC |
| Sanitizers | `make lsan` | Linux GCC `-gc none` + ASan/LSan/UBSan on all tests & examples |
| Static policy | `make lint` | `vlint` policy check (`vlint.toml` `version = 2`) |
| DRIFT gate | `make drift-gate` | Local contract verification + contract mutant kill check |
