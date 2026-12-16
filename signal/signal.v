// Module signal provides explicit-policy digital signal processing for radoxv/linalg:
// Complex arithmetic, reusable radix-2/mixed-radix (2/3/5)/Bluestein FftPlan,
// periodic/symmetric Window, stateful FirFilter, overlap-save FftFirFilter,
// Schur-Cohn BIBO-checked IirFilter, and polyphase FIR Resampler.
module signal

import base.errors
import math
import memory

// Local stable error codes for module linalg.signal (191000..191999).
pub const err_invalid_policy = 191001
pub const err_uninitialized = 191002
pub const err_invalid_length = 191003
pub const err_length_mismatch = 191004
pub const err_nan_or_inf = 191005
pub const err_overlap_denied = 191006
pub const err_unstable_filter = 191007
pub const err_invalid_rate = 191008
pub const err_overflow = 191009
pub const err_allocation_failed = 191010
pub const err_limit_exceeded = 191011
pub const err_unsupported_device = 191012
pub const err_internal = 191013

// max_fft_len is the explicit upper bound for representable Bluestein padded FFT workspaces.
pub const max_fft_len = 1 << 24

fn slices_overlap_bytes[T](a []T, b []T) bool {
	if a.len == 0 || b.len == 0 {
		return false
	}
	a_start := u64(a.data)
	b_start := u64(b.data)
	a_last := a_start + u64(a.len) * u64(sizeof(T)) - 1
	b_last := b_start + u64(b.len) * u64(sizeof(T)) - 1
	return a_start <= b_last && b_start <= a_last
}

// Complex represents an IEEE-754 f64 complex number (re + i * im).
pub struct Complex {
pub:
	re f64
	im f64
}

// complex constructs a Complex value from real and imaginary parts.
pub fn complex(re f64, im f64) Complex {
	return Complex{
		re: re
		im: im
	}
}

// add returns c + other.
pub fn (c Complex) add(other Complex) Complex {
	return Complex{
		re: c.re + other.re
		im: c.im + other.im
	}
}

// sub returns c - other.
pub fn (c Complex) sub(other Complex) Complex {
	return Complex{
		re: c.re - other.re
		im: c.im - other.im
	}
}

// mul returns c * other.
pub fn (c Complex) mul(other Complex) Complex {
	return Complex{
		re: c.re * other.re - c.im * other.im
		im: c.re * other.im + c.im * other.re
	}
}

// conj returns the complex conjugate (re - i * im).
pub fn (c Complex) conj() Complex {
	return Complex{
		re: c.re
		im: -c.im
	}
}

// scale multiplies both components of c by factor.
pub fn (c Complex) scale(factor f64) Complex {
	return Complex{
		re: c.re * factor
		im: c.im * factor
	}
}

// abs returns the overflow-safe Euclidean modulus sqrt(re^2 + im^2).
pub fn (c Complex) abs() f64 {
	return math.hypot(c.re, c.im)
}

// abs_sq returns re^2 + im^2.
pub fn (c Complex) abs_sq() f64 {
	return c.re * c.re + c.im * c.im
}

// is_finite reports whether both real and imaginary parts are finite.
pub fn (c Complex) is_finite() bool {
	return math.is_finite(c.re) && math.is_finite(c.im)
}

fn translate_memory_error(err IError) IError {
	code := errors.code_of(err)
	errors.destroy_error(err)
	return match code {
		memory.err_invalid_policy {
			errors.new_literal(err_invalid_policy, .invalid_input, 'invalid policy')
		}
		memory.err_uninitialized {
			errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized buffer')
		}
		memory.err_overflow {
			errors.new_literal(err_overflow, .invalid_input, 'integer overflow')
		}
		memory.err_overlap_denied {
			errors.new_literal(err_overlap_denied, .conflict, 'overlap denied')
		}
		memory.err_allocation_failed {
			errors.new_literal(err_allocation_failed, .unavailable, 'allocation failed')
		}
		memory.err_limit_exceeded, memory.err_closed {
			errors.new_literal(err_limit_exceeded, .limit_exceeded, 'resource limit exceeded')
		}
		memory.err_invalid_size, memory.err_length_mismatch, memory.err_out_of_bounds {
			errors.new_literal(err_invalid_length, .invalid_input, 'invalid buffer length')
		}
		else {
			errors.new_literal(err_internal, .internal, 'unexpected memory dependency error')
		}
	}
}
