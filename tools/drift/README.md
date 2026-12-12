# DRIFT Tooling for `radoxv/linalg`

Behaviour contracts live under `.drift/contracts/` using the local
`linalg-api@1` profile in `.drift/profiles/linalg-api@1.toml`.

- Vendored V bridge: `tools/drift/bridges/drift_v/` (verified by
  `make bridge-provenance` against `PROVENANCE.sha256`).
- Bridge tests: `tools/drift/tests/*_drift_test.v` (import `linalg`,
  `linalg.signal`, `linalg.optimize`, `linalg.autodiff` explicitly).
- Local gate: `make drift-check && make drift-gate` or
  `bash tools/drift/run-drift.sh [pilot|release]`.
- Approval is strictly owner-controlled (`drift approve .drift --by "Lukasz Radkiewicz"`).
  Never fabricate observations, reuse stale shards, or self-approve contracts.
