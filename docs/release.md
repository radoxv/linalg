# Release Checklist

1. **Metadata parity:** confirm `v.mod` `version`, `linalg.v` `pub const version`,
   `CHANGELOG.md` `## X.Y.Z` (without date suffix), `.v-version`, `tools/v-commit`,
   `vlint.toml`, and `.github/workflows/{ci,release}.yml` shared workflow SHAs
   all match.
2. **Local pre-flight:** run `V_C_ERROR_BUG_REPORT_DISABLED=1 make check`
   (`check-imports`, `check-docs`, `ext-probe`, `fmt`, `vet`, `test`, `lsan`
   0 leaks, `lint` 0 diagnostics, `drift-check`, `drift-gate`,
   `bridge-provenance`), `drift sweep .drift/contracts --root . --json`, and
   `v -os windows -check`.
3. **Owner DRIFT approval:** obtain explicit owner `drift approve` on
   `.drift/config.toml` and all `.drift/contracts/*.toml`; re-run
   `make drift-gate` to confirm every contract reports `verified`.
4. **Test-adequacy & CI verification:** complete a pre-push
   [Countergreen](https://github.com/rad-ox/countergreen) review on the green
   implementation diff, push `main`, and verify `ci / ci-gate` passes on both
   Linux and Windows.
5. **Hardening & packaging:** apply repository rulesets via
   `tools/harden-github-repo.sh`, run `make package`, and verify
   `.build/dist/SHA256SUMS`.
6. **Evidence-bound handoff & tag:** verify all HEAD completion claims with
   [Assertide](https://github.com/rad-ox/assertide), create and push the
   annotated tag `vX.Y.Z`, and confirm `.github/workflows/release.yml`
   publishes the GitHub Release archive, `SHA256SUMS`, and SLSA build
   provenance attestation.
