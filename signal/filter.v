module signal

import base.errors
import kernels
import math
import memory

// FirConfig configures a stateful Direct-Form FIR filter with explicit sampling
// rate, tap coefficients, and NaN policy. Zero value FirConfig{} fails closed.
pub struct FirConfig {
pub:
	sample_rate_hz f64
	taps           []f64
	nan_policy     kernels.NanPolicy
}

// validate verifies positive finite sample_rate_hz, non-empty finite taps, and explicit nan_policy.
pub fn (c FirConfig) validate() ! {
	if c.nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy in FirConfig')
	}
	if !math.is_finite(c.sample_rate_hz) || c.sample_rate_hz <= 0.0 {
		return errors.new_literal(err_invalid_rate, .invalid_input, 'sample_rate_hz must be finite and positive')
	}
	if c.taps.len == 0 {
		return errors.new_literal(err_invalid_length, .invalid_input, 'FIR taps cannot be empty')
	}
	for t in c.taps {
		if !math.is_finite(t) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'FIR taps must be finite')
		}
	}
}

// FirFilter is a stateful Direct-Form FIR filter backed by owned memory.Buffer[f64].
// Single owner; call destroy() idempotently under -gc none.
pub struct FirFilter {
mut:
	rate_hz   f64
	nan_pol   kernels.NanPolicy
	n_taps    int
	taps_buf  memory.Buffer[f64]
	delay_buf memory.Buffer[f64]
	head      int
	valid     bool
}

// new_fir_filter allocates a zero-state FirFilter copying cfg.taps.
pub fn new_fir_filter(cfg FirConfig) !FirFilter {
	cfg.validate()!
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// is_valid reports whether f holds an initialized FirFilter.
pub fn (f &FirFilter) is_valid() bool {
	return f.valid
}

// order returns tap_count - 1 (0 if uninitialized).
pub fn (f &FirFilter) order() int {
	return if f.valid && f.n_taps > 0 { f.n_taps - 1 } else { 0 }
}

// tap_count returns the number of FIR taps (0 if uninitialized).
pub fn (f &FirFilter) tap_count() int {
	return if f.valid { f.n_taps } else { 0 }
}

// sample_rate_hz returns the configured sampling rate in Hz (0.0 if uninitialized).
pub fn (f &FirFilter) sample_rate_hz() f64 {
	return if f.valid { f.rate_hz } else { 0.0 }
}

// group_delay_samples returns (tap_count - 1) / 2.0 (nominal linear-phase group delay).
pub fn (f &FirFilter) group_delay_samples() f64 {
	return if f.valid && f.n_taps > 0 { f64(f.n_taps - 1) * 0.5 } else { 0.0 }
}

// process_sample filters a single input sample and updates internal delay state.
pub fn (mut f FirFilter) process_sample(x f64) !f64 {
	_ = x
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized FirFilter')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// process_into filters input into dst enforcing AliasPolicy and error atomicity.
pub fn (mut f FirFilter) process_into(input []f64, mut dst []f64, alias memory.AliasPolicy) ! {
	_ = input
	_ = dst
	_ = alias
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized FirFilter')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// reset zeroes internal delay state while retaining taps and capacity.
pub fn (mut f FirFilter) reset() {
	if !f.valid {
		return
	}
	f.delay_buf.fill(0.0) or { errors.destroy_error(err) }
	f.head = 0
}

// destroy releases owned FIR storage idempotently (safe on zero or partially initialized values).
pub fn (mut f FirFilter) destroy() {
	f.taps_buf.destroy()
	f.delay_buf.destroy()
	f = FirFilter{}
}

// design_lowpass_fir_into writes a unity-DC-gain symmetric windowed-sinc lowpass FIR
// filter into dst (length >= 1) for 0 < cutoff_hz < sample_rate_hz / 2.
// Rejects non-normalizable zero-sum tapers (such as symmetric length-2 Hann) without mutating dst.
pub fn design_lowpass_fir_into(sample_rate_hz f64, cutoff_hz f64, mut dst []f64, window_kind WindowKind) ! {
	_ = sample_rate_hz
	_ = cutoff_hz
	_ = dst
	if window_kind == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset window_kind')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// IirConfig configures a Direct Form II Transposed IIR filter with explicit
// BIBO pole stability margin (all poles of P(z) = a[0]*z^m + ... + a[m] must satisfy
// |p_k| < 1 - stability_margin). Zero value IirConfig{} fails closed.
pub struct IirConfig {
pub:
	sample_rate_hz   f64
	b                []f64
	a                []f64
	stability_margin f64
	nan_policy       kernels.NanPolicy
}

fn check_iir_schur_cohn(a []f64, margin f64) ! {
	// Trim trailing exact zeros in a (they correspond to poles at z = 0, always strictly inside r).
	mut deg := a.len - 1
	for deg > 0 && a[deg] == 0.0 {
		deg--
	}
	if deg == 0 {
		return
	}
	r := 1.0 - margin
	a0 := a[0]
	// Form monic polynomial Q(w) = P(r * w) / (a0 * r^deg) = sum_{j=0..deg} (a[j] / (a0 * r^j)) * w^(deg - j).
	// Roots of Q(w) satisfy |w| < 1 iff all poles of P(z) satisfy |p_k| < r = 1 - margin.
	mut cur := memory.buffer[f64](deg + 1) or { return translate_memory_error(err) }
	defer {
		cur.destroy()
	}
	mut next := memory.buffer[f64](deg + 1) or { return translate_memory_error(err) }
	defer {
		next.destroy()
	}
	mut r_pow := 1.0
	cur.set(0, 1.0) or { return translate_memory_error(err) }
	for j := 1; j <= deg; j++ {
		r_pow *= r
		if !math.is_finite(r_pow) || r_pow == 0.0 {
			return errors.new_literal(err_unstable_filter, .invalid_input, 'IIR stability scaling underflowed')
		}
		coeff := (a[j] / a0) / r_pow
		if !math.is_finite(coeff) {
			return errors.new_literal(err_unstable_filter, .invalid_input, 'IIR scaled denominator coefficient overflowed')
		}
		cur.set(j, coeff) or { return translate_memory_error(err) }
	}
	for d := deg; d >= 1; d-- {
		k := cur.at(d) or { return translate_memory_error(err) }
		if !math.is_finite(k) || math.abs(k) >= 1.0 {
			return errors.new_literal(err_unstable_filter, .invalid_input, 'IIR pole lies on or outside stability radius')
		}
		denom := 1.0 - k * k
		if !math.is_finite(denom) || denom <= 0.0 {
			return errors.new_literal(err_unstable_filter, .invalid_input, 'IIR Schur-Cohn recursion became degenerate')
		}
		next.set(0, 1.0) or { return translate_memory_error(err) }
		for j := 1; j < d; j++ {
			cj := cur.at(j) or { return translate_memory_error(err) }
			cr := cur.at(d - j) or { return translate_memory_error(err) }
			val := (cj - k * cr) / denom
			if !math.is_finite(val) {
				return errors.new_literal(err_unstable_filter, .invalid_input, 'IIR Schur-Cohn recursion overflowed')
			}
			next.set(j, val) or { return translate_memory_error(err) }
		}
		for j := 0; j < d; j++ {
			nv := next.at(j) or { return translate_memory_error(err) }
			cur.set(j, nv) or { return translate_memory_error(err) }
		}
	}
}

// validate verifies positive sample_rate_hz, finite coefficients, non-zero a[0],
// finite normalized b[j]/a[0] and a[j]/a[0], stability_margin in (0, 1), and
// Schur-Cohn BIBO pole stability of P(r * w) with r = 1 - stability_margin.
pub fn (c IirConfig) validate() ! {
	if c.nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy in IirConfig')
	}
	if !math.is_finite(c.sample_rate_hz) || c.sample_rate_hz <= 0.0 {
		return errors.new_literal(err_invalid_rate, .invalid_input, 'sample_rate_hz must be finite and positive')
	}
	if c.b.len == 0 || c.a.len == 0 {
		return errors.new_literal(err_invalid_length, .invalid_input, 'IIR b and a coefficients cannot be empty')
	}
	if !math.is_finite(c.stability_margin) || c.stability_margin <= 0.0 || c.stability_margin >= 1.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'stability_margin must be finite in (0, 1)')
	}
	for v in c.b {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'IIR b coefficients must be finite')
		}
	}
	for v in c.a {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'IIR a coefficients must be finite')
		}
	}
	if c.a[0] == 0.0 {
		return errors.new_literal(err_unstable_filter, .invalid_input, 'IIR denominator a[0] cannot be zero')
	}
	for v in c.b {
		if !math.is_finite(v / c.a[0]) {
			return errors.new_literal(err_unstable_filter, .invalid_input, 'normalized IIR b coefficient overflowed')
		}
	}
	for v in c.a {
		if !math.is_finite(v / c.a[0]) {
			return errors.new_literal(err_unstable_filter, .invalid_input, 'normalized IIR a coefficient overflowed')
		}
	}
	check_iir_schur_cohn(c.a, c.stability_margin)!
}

// IirFilter is a BIBO-stable Direct Form II Transposed IIR filter.
// Single owner backed by memory.Buffer[f64]; call destroy() idempotently under -gc none.
pub struct IirFilter {
mut:
	rate_hz   f64
	margin    f64
	nan_pol   kernels.NanPolicy
	ord       int
	b_buf     memory.Buffer[f64]
	a_buf     memory.Buffer[f64]
	state_buf memory.Buffer[f64]
	has_state bool
	valid     bool
}

// new_iir_filter validates Schur-Cohn pole stability and allocates a zero-state IirFilter.
pub fn new_iir_filter(cfg IirConfig) !IirFilter {
	cfg.validate()!
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// is_valid reports whether f holds an initialized stable IirFilter.
pub fn (f &IirFilter) is_valid() bool {
	return f.valid
}

// order returns max(b.len, a.len) - 1 (0 if uninitialized).
pub fn (f &IirFilter) order() int {
	return if f.valid { f.ord } else { 0 }
}

// sample_rate_hz returns the configured sampling rate in Hz (0.0 if uninitialized).
pub fn (f &IirFilter) sample_rate_hz() f64 {
	return if f.valid { f.rate_hz } else { 0.0 }
}

// stability_margin returns the verified pole stability margin (0.0 if uninitialized).
pub fn (f &IirFilter) stability_margin() f64 {
	return if f.valid { f.margin } else { 0.0 }
}

// process_sample filters a single input sample through the Direct Form II Transposed network.
pub fn (mut f IirFilter) process_sample(x f64) !f64 {
	_ = x
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized IirFilter')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// process_into filters input into dst enforcing AliasPolicy and error atomicity.
pub fn (mut f IirFilter) process_into(input []f64, mut dst []f64, alias memory.AliasPolicy) ! {
	_ = input
	_ = dst
	_ = alias
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized IirFilter')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// reset zeroes internal delay state while retaining coefficients.
pub fn (mut f IirFilter) reset() {
	if !f.valid {
		return
	}
	if f.has_state {
		f.state_buf.fill(0.0) or { errors.destroy_error(err) }
	}
}

// destroy releases owned IIR storage idempotently (safe on zero or partially initialized values).
pub fn (mut f IirFilter) destroy() {
	f.b_buf.destroy()
	f.a_buf.destroy()
	f.state_buf.destroy()
	f = IirFilter{}
}
