# DRIFT Governance

`radoxv/linalg` uses DRIFT schema 0.3 (`core@1` policy pack, `proof = "verified"`)
with owner-controlled approval (`approvers = ["Lukasz Radkiewicz"]`).

- **Pinned CLI & bridge:** `tools/drift/cli-version` pins the DRIFT CLI release
  for CI contract checks (`drift check .drift`). The vendored V bridge lives in
  `tools/drift/bridges/drift_v/` and is verified on every CI run via
  `make bridge-provenance` (`PROVENANCE.sha256`).
- **Owner approval boundary:** agents draft, check (`drift check .drift`),
  sweep (`drift sweep .drift/contracts --root . --json`), and execute bridge
  proofs, but never run `drift approve` or hand-edit `[approval]` blocks.
- **Protected main & rulesets:** `tools/harden-github-repo.sh` enforces
  `ci / ci-gate` on `main`, linear history, signed/protected release tags
  (`v*.*.*`), and secret scanning.
- **CI vs release gate:** ordinary CI runs `drift check .drift` (syntax and
  schema integrity) and `make bridge-provenance`. Owner-approved release
  qualification executes the full local/trusted DRIFT gate (`make drift-gate`
  / `bash tools/drift/run-drift.sh release`) before tagging.
