module signal

import base.errors
import kernels
import math
import memory
import tensor

// FftDirection selects forward or inverse discrete Fourier transform.
// Zero value .unset fails closed.
pub enum FftDirection {
	unset
	forward
	inverse
}

// FftNormalization selects the scaling convention applied by FftPlan.
// Zero value .unset fails closed.
pub enum FftNormalization {
	unset
	unscaled
	backward
	ortho
}

// FftConfig configures a reusable FftPlan with explicit length, sampling rate,
// direction, normalization, and NaN policy. Zero value FftConfig{} fails closed.
pub struct FftConfig {
pub:
	len            int
	sample_rate_hz f64
	direction      FftDirection
	normalization  FftNormalization
	nan_policy     kernels.NanPolicy
}

// validate checks that c defines a positive length within max_fft_len, positive finite sample rate,
// and explicit direction, normalization, and NaN policies.
pub fn (c FftConfig) validate() ! {
	if c.direction == .unset || c.normalization == .unset || c.nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset FFT direction, normalization, or nan_policy')
	}
	if c.len <= 0 {
		return errors.new_literal(err_invalid_length, .invalid_input, 'FFT length must be positive')
	}
	if c.len > max_fft_len {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'FFT length exceeds max_fft_len')
	}
	if !math.is_finite(c.sample_rate_hz) || c.sample_rate_hz <= 0.0 {
		return errors.new_literal(err_invalid_rate, .invalid_input, 'sample_rate_hz must be finite and positive')
	}
}

// FftPlan holds precomputed twiddle factors and scratch buffers for zero-allocation
// repeated FFT execution of fixed length len (radix-2 Cooley-Tukey or Bluestein).
// Single owner; call destroy() idempotently under -gc none.
pub struct FftPlan {
mut:
	cfg           FftConfig
	is_pow2       bool
	pad_len       int
	twiddles      memory.Buffer[Complex]
	chirp         memory.Buffer[Complex]
	chirp_fft     memory.Buffer[Complex]
	scratch_a     memory.Buffer[Complex]
	scratch_b     memory.Buffer[Complex]
	has_bluestein bool
	valid         bool
}

// new_fft_plan allocates and precomputes an FftPlan for cfg.
pub fn new_fft_plan(cfg FftConfig) !FftPlan {
	cfg.validate()!
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// is_valid reports whether p holds an initialized FftPlan.
pub fn (p &FftPlan) is_valid() bool {
	return p.valid
}

// len returns the configured transform length (0 if uninitialized).
pub fn (p &FftPlan) len() int {
	return if p.valid { p.cfg.len } else { 0 }
}

// sample_rate_hz returns the configured sampling frequency in Hz (0.0 if uninitialized).
pub fn (p &FftPlan) sample_rate_hz() f64 {
	return if p.valid { p.cfg.sample_rate_hz } else { 0.0 }
}

// direction returns the configured FftDirection (.unset if uninitialized).
pub fn (p &FftPlan) direction() FftDirection {
	return if p.valid { p.cfg.direction } else { .unset }
}

// normalization returns the configured FftNormalization (.unset if uninitialized).
pub fn (p &FftPlan) normalization() FftNormalization {
	return if p.valid { p.cfg.normalization } else { .unset }
}

// bin_freq_hz returns the signed baseband frequency in Hz for FFT bin in [0, len).
pub fn (p &FftPlan) bin_freq_hz(bin int) !f64 {
	if !p.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized FftPlan')
	}
	if bin < 0 || bin >= p.cfg.len {
		return errors.new_literal(err_invalid_length, .invalid_input, 'FFT bin out of bounds')
	}
	half := p.cfg.len / 2 + p.cfg.len % 2
	signed_bin := if bin < half { bin } else { bin - p.cfg.len }
	return (f64(signed_bin) / f64(p.cfg.len)) * p.cfg.sample_rate_hz
}

// transform_into executes the planned complex FFT from input into dst with 0 heap allocations.
// Enforces explicit memory.AliasPolicy and error atomicity.
pub fn (mut p FftPlan) transform_into(input []Complex, mut dst []Complex, alias memory.AliasPolicy) ! {
	_ = input
	_ = dst
	_ = alias
	if !p.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized FftPlan')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// transform_real_into executes a forward FFT on real-valued f64 samples into complex dst.
// Rejects .inverse plans with err_invalid_policy.
pub fn (mut p FftPlan) transform_real_into(samples []f64, mut dst []Complex) ! {
	_ = samples
	_ = dst
	if !p.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized FftPlan')
	}
	if p.cfg.direction != .forward {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'transform_real_into requires forward FftPlan')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// transform_tensor_into executes a forward FFT on a 1D CPU tensor.TensorView[f64].
// Rejects .inverse plans with err_invalid_policy and non-CPU views with err_unsupported_device.
pub fn (mut p FftPlan) transform_tensor_into(samples tensor.TensorView[f64], mut dst []Complex) ! {
	_ = samples
	_ = dst
	if !p.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized FftPlan')
	}
	if p.cfg.direction != .forward {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'transform_tensor_into requires forward FftPlan')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// destroy releases precomputed twiddle and scratch buffers idempotently
// (safe on zero or partially initialized values).
pub fn (mut p FftPlan) destroy() {
	p.twiddles.destroy()
	p.chirp.destroy()
	p.chirp_fft.destroy()
	p.scratch_a.destroy()
	p.scratch_b.destroy()
	p = FftPlan{}
}
