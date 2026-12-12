module signal

import base.errors
import kernels
import math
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

fn compute_window_value(i int, n int, kind WindowKind, sym WindowSymmetry) f64 {
	if n <= 1 {
		return 1.0
	}
	denom := if sym == .periodic { f64(n) } else { f64(n - 1) }
	ratio := f64(i) / denom
	return match kind {
		.rectangular { 1.0 }
		.hann { 0.5 * (1.0 - math.cos(2.0 * math.pi * ratio)) }
		.hamming { 0.54 - 0.46 * math.cos(2.0 * math.pi * ratio) }
		.blackman {
			0.42 - 0.5 * math.cos(2.0 * math.pi * ratio) + 0.08 * math.cos(4.0 * math.pi * ratio)
		}
		.bartlett { 1.0 - math.abs(2.0 * ratio - 1.0) }
		.unset { 0.0 }
	}
}

// window_into fills dst (length >= 1) with the selected window taper with 0 heap allocations.
// Canonical ordering: (mut dst, kind, sym). Error-atomic on invalid policy or empty destination.
pub fn window_into(mut dst []f64, kind WindowKind, sym WindowSymmetry) ! {
	if kind == .unset || sym == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset window kind or symmetry')
	}
	if dst.len == 0 {
		return errors.new_literal(err_invalid_length, .invalid_input, 'window destination cannot be empty')
	}
	n := dst.len
	for i := 0; i < n; i++ {
		dst[i] = compute_window_value(i, n, kind, sym)
	}
}

// new_window constructs an owned Window of length n >= 1 with explicit kind and symmetry.
pub fn new_window(kind WindowKind, sym WindowSymmetry, n int) !Window {
	if kind == .unset || sym == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset window kind or symmetry')
	}
	if n <= 0 {
		return errors.new_literal(err_invalid_length, .invalid_input, 'window length must be positive')
	}
	mut w := Window{
		kind_val: kind
		sym_val:  sym
		n:        n
	}
	mut ok := false
	defer {
		if !ok {
			w.destroy()
		}
	}
	w.weights = memory.buffer[f64](n) or { return translate_memory_error(err) }
	mut sum := 0.0
	mut sum_sq := 0.0
	for i := 0; i < n; i++ {
		val := compute_window_value(i, n, kind, sym)
		w.weights.set(i, val) or { return translate_memory_error(err) }
		sum += val
		sum_sq += val * val
	}
	w.cg = sum / f64(n)
	if sum != 0.0 {
		enbw := f64(n) * sum_sq / (sum * sum)
		if math.is_finite(enbw) {
			w.enbw_val = enbw
			w.has_enbw = true
		}
	}
	w.valid = true
	ok = true
	return w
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
	if !w.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Window')
	}
	if dst.len < w.n {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'destination slice shorter than window')
	}
	wv := w.weights.as_view() or { return translate_memory_error(err) }
	unsafe {
		ptr := &f64(wv.raw_ptr())
		for i := 0; i < w.n; i++ {
			dst[i] = ptr[i]
		}
	}
	return w.n
}

// apply_into writes dst[i] = samples[i] * w[i] enforcing explicit AliasPolicy and NanPolicy.
pub fn (w &Window) apply_into(samples []f64, mut dst []f64, alias memory.AliasPolicy, nan_policy kernels.NanPolicy) ! {
	if !w.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Window')
	}
	if alias == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset AliasPolicy or NanPolicy')
	}
	if samples.len != w.n || dst.len != w.n {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'samples or destination length mismatch')
	}
	overlap := slices_overlap_bytes(samples, dst)
	if alias == .forbid_overlap && overlap {
		return errors.new_literal(err_overlap_denied, .conflict, 'overlapping samples and dst denied')
	}
	if nan_policy == .reject {
		for v in samples {
			if !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite sample')
			}
		}
	}
	wv := w.weights.as_view() or { return translate_memory_error(err) }
	if overlap || nan_policy == .reject {
		mut tmp := memory.buffer[f64](w.n) or { return translate_memory_error(err) }
		defer {
			tmp.destroy()
		}
		unsafe {
			w_ptr := &f64(wv.raw_ptr())
			for i := 0; i < w.n; i++ {
				prod := samples[i] * w_ptr[i]
				if nan_policy == .reject && !math.is_finite(prod) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite windowed output')
				}
				tmp.set(i, prod) or { return translate_memory_error(err) }
			}
			tv := tmp.as_view() or { return translate_memory_error(err) }
			t_ptr := &f64(tv.raw_ptr())
			for i := 0; i < w.n; i++ {
				dst[i] = t_ptr[i]
			}
		}
		return
	}
	unsafe {
		w_ptr := &f64(wv.raw_ptr())
		for i := 0; i < w.n; i++ {
			dst[i] = samples[i] * w_ptr[i]
		}
	}
}

// destroy releases owned window storage idempotently (safe on zero or partially initialized values).
pub fn (mut w Window) destroy() {
	w.weights.destroy()
	w = Window{}
}
