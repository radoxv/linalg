module signal

import base.errors
import kernels
import memory

// WindowKind selects the taper function family. Zero value .unset fails closed.
pub enum WindowKind {
	unset
	rectangular
	hann
	hamming
	blackman
	bartlett
}

// WindowSymmetry selects periodic (denominator N, spectral analysis) or
// symmetric (denominator N - 1, FIR design) window evaluation. Zero value .unset fails closed.
pub enum WindowSymmetry {
	unset
	periodic
	symmetric
}

// Window owns precomputed window weights and summary metrics (coherent gain, ENBW).
// Single owner backed by memory.Buffer[f64]; call destroy() idempotently under -gc none.
pub struct Window {
mut:
	kind_val WindowKind
	sym_val  WindowSymmetry
	n        int
	weights  memory.Buffer[f64]
	cg       f64
	enbw_val f64
	has_enbw bool
	valid    bool
}

// window_into fills dst (length >= 1) with the selected window taper with 0 heap allocations.
// Canonical ordering: (mut dst, kind, sym). Error-atomic on invalid policy or empty destination.
pub fn window_into(mut dst []f64, kind WindowKind, sym WindowSymmetry) ! {
	_ = dst
	if kind == .unset || sym == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset window kind or symmetry')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// new_window constructs an owned Window of length n >= 1 with explicit kind and symmetry.
pub fn new_window(kind WindowKind, sym WindowSymmetry, n int) !Window {
	if kind == .unset || sym == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset window kind or symmetry')
	}
	if n <= 0 {
		return errors.new_literal(err_invalid_length, .invalid_input, 'window length must be positive')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// hann constructs an owned Hann Window of length n >= 1 with explicit symmetry.
pub fn hann(n int, sym WindowSymmetry) !Window {
	return new_window(.hann, sym, n)
}

// hamming constructs an owned Hamming Window of length n >= 1 with explicit symmetry.
pub fn hamming(n int, sym WindowSymmetry) !Window {
	return new_window(.hamming, sym, n)
}

// blackman constructs an owned Blackman Window of length n >= 1 with explicit symmetry.
pub fn blackman(n int, sym WindowSymmetry) !Window {
	return new_window(.blackman, sym, n)
}

// is_valid reports whether w holds an initialized Window.
pub fn (w &Window) is_valid() bool {
	return w.valid
}

// len returns the window sample count (0 if uninitialized).
pub fn (w &Window) len() int {
	return if w.valid { w.n } else { 0 }
}

// kind returns the WindowKind (.unset if uninitialized).
pub fn (w &Window) kind() WindowKind {
	return if w.valid { w.kind_val } else { .unset }
}

// symmetry returns the WindowSymmetry (.unset if uninitialized).
pub fn (w &Window) symmetry() WindowSymmetry {
	return if w.valid { w.sym_val } else { .unset }
}

// at returns the weight at index in [0, len).
pub fn (w &Window) at(index int) !f64 {
	if !w.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Window')
	}
	if index < 0 || index >= w.n {
		return errors.new_literal(err_invalid_length, .invalid_input, 'window index out of bounds')
	}
	return w.weights.at(index) or { return translate_memory_error(err) }
}

// coherent_gain returns (1/N) * sum(w[i]) (0.0 if uninitialized).
pub fn (w &Window) coherent_gain() f64 {
	return if w.valid { w.cg } else { 0.0 }
}

// enbw returns the equivalent noise bandwidth in bins N * sum(w[i]^2) / (sum(w[i]))^2,
// or none when uninitialized or sum(w[i]) == 0 (e.g. symmetric length-2 Hann).
pub fn (w &Window) enbw() ?f64 {
	if !w.valid || !w.has_enbw {
		return none
	}
	return w.enbw_val
}

// as_view returns a non-owning memory.View[f64] over w's weights (invalid View{} if uninitialized).
// Lifetime contract: invalidated immediately if w is destroyed.
pub fn (w &Window) as_view() memory.View[f64] {
	if !w.valid {
		return memory.View[f64]{}
	}
	return w.weights.as_view() or {
		errors.destroy_error(err)
		return memory.View[f64]{}
	}
}

// copy_into copies w's weights into dst (requiring dst.len >= w.len()), returning w.len().
pub fn (w &Window) copy_into(mut dst []f64) !int {
	_ = dst
	if !w.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Window')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// apply_into writes dst[i] = samples[i] * w[i] enforcing explicit AliasPolicy and NanPolicy.
pub fn (w &Window) apply_into(samples []f64, mut dst []f64, alias memory.AliasPolicy, nan_policy kernels.NanPolicy) ! {
	_ = samples
	_ = dst
	_ = alias
	_ = nan_policy
	if !w.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Window')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// destroy releases owned window storage idempotently (safe on zero or partially initialized values).
pub fn (mut w Window) destroy() {
	w.weights.destroy()
	w = Window{}
}
