# Evidence and Reproducibility

- **Isolated evidence runs:** `tools/drift/run-drift.sh` creates a fresh
  `.drift-work/run.<timestamp>.<pid>/` directory per invocation containing
  resolved views, proof shards (`events/*.jsonl`, `*.meta.json`), contract
  mutant observations (`mut-events/`), toolchain/commit metadata, and exit
  status. Never mix shards across runs or commit `.drift-work/`.
- **Authenticated local DRIFT CLI:** for `tools/drift/run-drift.sh`, owners
  pin the independently verified SHA-256 of the local `drift` binary in
  `tools/drift/cli.sha256` (checked by `tools/verify_drift.py`).
- **Deterministic packaging:** `make package` invokes `tools/package.sh` with
  `TZ=UTC LC_ALL=C`, fixed `EPOCH` from the tagged commit timestamp, sorted
  GNU tar entries, `gzip -n -9`, and strict inner + outer `SHA256SUMS`
  verification.
- **Evidence limits:** local logs and local DRIFT runs prove execution on the
  developer workstation; release handoffs reconcile fresh HEAD CI (Linux and
  Windows), DRIFT gate, Countergreen, and `SHA256SUMS` receipts via
  [Assertide](https://github.com/rad-ox/assertide) before tagging.
