module signal

import base.errors
import kernels
import math
import memory

// ResamplerConfig configures a polyphase rational FIR resampler with explicit
// input rate, positive rational ratio up/down, filter taps per phase, window,
// and NaN policy. Zero value ResamplerConfig{} fails closed.
pub struct ResamplerConfig {
pub:
	in_rate_hz     f64
	up             int
	down           int
	taps_per_phase int
	window_kind    WindowKind
	nan_policy     kernels.NanPolicy
}

fn gcd_int(a int, b int) int {
	mut x := a
	mut y := b
	for y != 0 {
		t := x % y
		x = y
		y = t
	}
	return x
}

// validate verifies positive finite in_rate_hz, positive up/down/taps_per_phase,
// representable reduced polyphase bank size, finite out_rate_hz, and explicit policies.
pub fn (c ResamplerConfig) validate() ! {
	if c.window_kind == .unset || c.nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset window_kind or nan_policy in ResamplerConfig')
	}
	if !math.is_finite(c.in_rate_hz) || c.in_rate_hz <= 0.0 {
		return errors.new_literal(err_invalid_rate, .invalid_input, 'in_rate_hz must be finite and positive')
	}
	if c.up <= 0 || c.down <= 0 {
		return errors.new_literal(err_invalid_rate, .invalid_input, 'resampling ratio up and down must be positive')
	}
	if c.taps_per_phase <= 0 {
		return errors.new_literal(err_invalid_length, .invalid_input, 'taps_per_phase must be positive')
	}
	g := gcd_int(c.up, c.down)
	ru := c.up / g
	rd := c.down / g
	out_rate := (c.in_rate_hz / f64(rd)) * f64(ru)
	if !math.is_finite(out_rate) || out_rate <= 0.0 {
		return errors.new_literal(err_invalid_rate, .invalid_input, 'derived output sample rate is not finite and positive')
	}
	total_taps := memory.checked_mul_u64(u64(ru), u64(c.taps_per_phase)) or {
		return translate_memory_error(err)
	}
	if total_taps > u64(max_int) || !memory.check_array_metadata_cap(int(total_taps), u64(sizeof(f64))) {
		return errors.new_literal(err_overflow, .invalid_input, 'polyphase tap bank size overflows representable buffer')
	}
}

// Resampler is a streaming polyphase windowed-sinc FIR rational resampler.
// Single owner backed by memory.Buffer[f64]; call destroy() idempotently under -gc none.
pub struct Resampler {
mut:
	in_rate  f64
	out_rate f64
	up_val   int
	down_val int
	tpp      int
	nan_pol  kernels.NanPolicy
	phases   memory.Buffer[f64]
	history  memory.Buffer[f64]
	head     int
	phase    int
	valid    bool
}

// new_resampler builds a reduced-ratio polyphase FIR Resampler from cfg.
// Reduces (up, down) by gcd(up, down), designs a prototype lowpass windowed-sinc
// filter with cutoff min(0.5, 0.5 * up / down) * in_rate_hz / up, and normalizes
// every polyphase branch to unity DC gain.
pub fn new_resampler(cfg ResamplerConfig) !Resampler {
	cfg.validate()!
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// is_valid reports whether r holds an initialized Resampler.
pub fn (r &Resampler) is_valid() bool {
	return r.valid
}

// in_rate_hz returns the configured input sampling rate in Hz (0.0 if uninitialized).
pub fn (r &Resampler) in_rate_hz() f64 {
	return if r.valid { r.in_rate } else { 0.0 }
}

// out_rate_hz returns in_rate_hz * up / down (0.0 if uninitialized).
pub fn (r &Resampler) out_rate_hz() f64 {
	return if r.valid { r.out_rate } else { 0.0 }
}

// up returns the reduced integer upsampling factor (0 if uninitialized).
pub fn (r &Resampler) up() int {
	return if r.valid { r.up_val } else { 0 }
}

// down returns the reduced integer downsampling factor (0 if uninitialized).
pub fn (r &Resampler) down() int {
	return if r.valid { r.down_val } else { 0 }
}

// taps_per_phase returns the number of FIR taps per polyphase branch (0 if uninitialized).
pub fn (r &Resampler) taps_per_phase() int {
	return if r.valid { r.tpp } else { 0 }
}

// latency_input_samples returns the nominal polyphase FIR group delay in input samples.
pub fn (r &Resampler) latency_input_samples() f64 {
	if !r.valid || r.up_val <= 0 {
		return 0.0
	}
	total_taps := f64(r.up_val) * f64(r.tpp)
	return (total_taps - 1.0) / (2.0 * f64(r.up_val))
}

// max_output_len returns the exact number of output samples push_into will emit
// for input_len >= 0 samples given the current resampler phase.
pub fn (r &Resampler) max_output_len(input_len int) !int {
	if !r.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Resampler')
	}
	if input_len < 0 {
		return errors.new_literal(err_invalid_length, .invalid_input, 'input_len must be non-negative')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// push_into streams input samples through the polyphase bank into strictly disjoint dst,
// returning the number of output samples written. Fails closed with err_length_mismatch
// if dst.len < max_output_len(input.len), or err_overlap_denied if input aliases dst,
// without mutating internal phase/history or dst.
pub fn (mut r Resampler) push_into(input []f64, mut dst []f64) !int {
	_ = input
	_ = dst
	if !r.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Resampler')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// reset zeroes internal input history and resets the polyphase accumulator to 0.
pub fn (mut r Resampler) reset() {
	if !r.valid {
		return
	}
	r.history.fill(0.0) or { errors.destroy_error(err) }
	r.head = 0
	r.phase = 0
}

// destroy releases owned polyphase storage idempotently (safe on zero or partially initialized values).
pub fn (mut r Resampler) destroy() {
	r.phases.destroy()
	r.history.destroy()
	r = Resampler{}
}
