SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
export V_C_ERROR_BUG_REPORT_DISABLED := 1

# Verified compiler baseline is pinned in .v-version and tools/v-commit.
# If bootstrapping a local compiler archive under .toolchain/v, verify its
# SHA-256 before extraction and remove .toolchain/v/AGENTS.md after unzipping.
V ?= $(or $(wildcard .toolchain/v/v),$(shell command -v v))
VLINT ?= $(shell command -v vlint)
DRIFT ?= $(shell command -v drift)
VERSION := $(shell sed -n "s/^[[:space:]]*version: '\(.*\)'[[:space:]]*$$/\1/p" v.mod)
EPOCH := $(shell git log -1 --format=%ct 2>/dev/null || date +%s)
OUT ?= .build/dist
BIN ?=
MODULE_DIRS := signal optimize autodiff
FMT_TARGETS := $(wildcard *.v) $(MODULE_DIRS) examples
VMOD_ROOT := $(CURDIR)/.build/vmodules
VMODULES_PATH := $(VMOD_ROOT):$(shell dirname '$(CURDIR)'):$(HOME)/.vmodules

COVERAGE_FILES := autodiff/autodiff.v autodiff/check.v autodiff/dual.v autodiff/tape.v \
	blas.v factor.v linalg.v optimize/continuous.v optimize/lp.v optimize/optimize.v \
	signal/fft.v signal/filter.v signal/resampler.v signal/signal.v signal/window.v solve.v

.PHONY: vmod-shim test coverage fmt vet lsan lint tsan check check-ci-imports check-docs ext-probe drift-check drift-gate bridge-provenance check package clean

vmod-shim:
	@mkdir -p '$(VMOD_ROOT)'
	@ln -sfn '$(CURDIR)' '$(VMOD_ROOT)/linalg'

test: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/test.py

coverage: vmod-shim
	rm -rf -- .build/cover
	mkdir -p .build/cover
	VMODULES='$(VMODULES_PATH)' '$(V)' -coverage .build/cover test ./*_test.v $(MODULE_DIRS)
	'$(V)' cover --json .build/cover/report.json .build/cover
	@set --; for file in $(COVERAGE_FILES); do \
		path=$$(realpath -e -- "$$file") || exit 1; set -- "$$@" --expect "$$path"; \
	done; python3 tools/check_v_coverage.py .build/cover/report.json --fail-under 55 "$$@"

fmt:
	'$(V)' fmt -verify $(FMT_TARGETS)

vet: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/test.py --vet-only

# Compile and run every module test binary AND public example directly under
# -gc none + ASan/LSan/UBSan to verify 0 leaks without instrumenting vtest.
lsan: vmod-shim
	@mkdir -p .build/lsan
	@mapfile -t test_files < <(find . -maxdepth 2 \( -name '*_test.v' \) ! -path './tools/*' ! -path './.build/*' ! -path './.vendor/*' | sed 's|^\./||' | sort); \
	if [ "$${#test_files[@]}" -eq 0 ]; then echo "no *_test.v files found" >&2; exit 1; fi; \
	for f in "$${test_files[@]}"; do \
		slug="$${f%.v}"; \
		slug="$${slug//\//_}"; \
		out=".build/lsan/$$slug"; \
		echo "[lsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -skip-running -gc none -cc gcc -cflags '-O0 -fsanitize=address,leak,undefined' -o "$$out" "$$f"; \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$out"; \
	done
	@shopt -s nullglob; examples=(examples/*/main.v); \
	if [ "$${#examples[@]}" -eq 0 ]; then echo "no examples/*/main.v files found" >&2; exit 1; fi; \
	for f in "$${examples[@]}"; do \
		dir="$${f%/main.v}"; \
		out=".build/lsan/$${dir//\//_}"; \
		echo "[lsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -gc none -cc gcc -cflags '-O0 -fsanitize=address,leak,undefined' -o "$$out" "$$dir"; \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$out" >/dev/null; \
	done

# Verify an external VMODULES consumer can import, compile, and run linalg +
# linalg.signal + linalg.optimize + linalg.autodiff alongside lower layers under
# both default GC and -gc none (with named/freed slices and 0 leaks).
ext-probe: vmod-shim
	@tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	printf 'module main\nimport base.context as bctx\nimport base.errors\nimport kernels\nimport memory\nimport tensor\nimport linalg\nimport linalg.signal\nimport linalg.optimize\nimport linalg.autodiff\nfn probe() ! {\n\tassert linalg.version == \x27$(VERSION)\x27\n\ta_data := [4.0, 1.0, 1.0, 3.0]\n\tdefer { unsafe { a_data.free() } }\n\tmut a := linalg.new_matrix(2, 2, a_data, .row_major)!\n\tdefer { a.destroy() }\n\tb_data := [1.0, 2.0]\n\tdefer { unsafe { b_data.free() } }\n\tmut b := linalg.new_vector(b_data)!\n\tdefer { b.destroy() }\n\tcfg := linalg.strict_factor_config()\n\tmut x := linalg.solve(a.as_view()!, b.as_view()!, .cholesky, cfg)!\n\tdefer { x.destroy() }\n\tassert x.numel() == 2\n\tmut plan := signal.new_fft_plan(signal.FftConfig{\n\t\tlen: 4\n\t\tsample_rate_hz: 1000.0\n\t\tdirection: .forward\n\t\tnormalization: .unscaled\n\t\tnan_policy: .reject\n\t})!\n\tdefer { plan.destroy() }\n\timpulse := [1.0, 0.0, 0.0, 0.0]\n\tdefer { unsafe { impulse.free() } }\n\tmut spec := []signal.Complex{len: 4}\n\tdefer { unsafe { spec.free() } }\n\tplan.transform_real_into(impulse, mut spec)!\n\tassert spec[0].re == 1.0\n\tmut prob := optimize.new_problem(.maximize, optimize.ProblemLimits{max_vars: 2, max_constraints: 2})!\n\tdefer { prob.destroy() }\n\tv0 := prob.add_variable(1.0, 0.0, 10.0)!\n\tc_row := [1.0]\n\tdefer { unsafe { c_row.free() } }\n\t_ = prob.add_constraint(c_row, .le, 4.0)!\n\tsolver := optimize.new_solver(optimize.strict_lp_config(64)!)!\n\tctx := bctx.background()\n\tmut sol := solver.solve(&ctx, &prob)!\n\tdefer { sol.destroy() }\n\tassert sol.status() == .optimal\n\t_ = sol.value(v0) or { return error(\x27missing primal\x27) }\n\tmut tape := autodiff.new_tape(autodiff.strict_tape_config(16)!)!\n\tdefer { tape.destroy() }\n\tp := tape.param(3.0)!\n\ty := tape.square(p)!\n\ttape.backward(y)!\n\t_ = tape.grad(p) or { return error(\x27missing grad\x27) }\n\t_ = memory.version\n\t_ = kernels.version\n\t_ = tensor.version\n}\nfn main() {\n\tprobe() or {\n\t\terrors.destroy_error(err)\n\t\teprintln(\x27ext-probe failed\x27)\n\t\texit(1)\n\t}\n}\n' > "$$tmp/ext_probe.v"; \
	(cd "$$tmp" && VMODULES='$(VMODULES_PATH)' '$(V)' -W run ext_probe.v && VMODULES='$(VMODULES_PATH)' '$(V)' -W -gc none run ext_probe.v)

lint:
	@test -n '$(VLINT)' || { echo 'vlint not found in PATH' >&2; exit 2; }
	'$(VLINT)' check-config --config vlint.toml .
	'$(VLINT)' --config vlint.toml .

check-imports:
	python3 tools/check_imports.py

check-docs: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/check_docs.py --check-snippets

drift-check:
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	'$(DRIFT)' check .drift

drift-gate: vmod-shim bridge-provenance
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	@rm -rf .build/events .build/mut-events .build/resolved
	@mkdir -p .build/resolved .build/events .build/mut-events
	'$(DRIFT)' show .drift/contracts --as json --out .build/resolved >/dev/null
	'$(DRIFT)' mutants .drift/contracts --out .build/mutants.json >/dev/null
	VJOBS=1 VMODULES='$(VMODULES_PATH):$(CURDIR)/tools/drift/bridges' DRIFT_CLI='$(DRIFT)' \
		DRIFT_RESOLVED=.build/resolved DRIFT_EVENTS=.build/events \
		DRIFT_MUTANTS=.build/mutants.json DRIFT_MUTATION_EVENTS=.build/mut-events \
		'$(V)' -W -gc none test tools/drift/tests
	'$(DRIFT)' gate .drift/contracts --events .build/events \
		--mutants .build/mutants.json --mutation-events .build/mut-events --explain

bridge-provenance:
	sha256sum -c --quiet tools/drift/bridges/drift_v/PROVENANCE.sha256

check: check-imports check-docs ext-probe fmt vet test lsan lint drift-check drift-gate bridge-provenance


TSAN_TESTS := autodiff/autodiff_test.v optimize/optimize_test.v

tsan: vmod-shim
	@mkdir -p .build/tsan
	@for f in $(TSAN_TESTS); do \
		slug="$${f%.v}"; \
		slug="$${slug//\//_}"; \
		out=".build/tsan/$$slug"; \
		echo "[tsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -skip-running -gc none -cc gcc -cflags '-O0 -fsanitize=thread' -o "$$out" "$$f"; \
		TSAN_OPTIONS=halt_on_error=1 setarch "$$(uname -m)" -R "$$out"; \
	done

check-ci: check tsan

package:
	tools/package.sh linalg '$(VERSION)' '$(EPOCH)' '$(OUT)' $(if $(BIN),'$(BIN)')

clean:
	rm -rf .build dist
