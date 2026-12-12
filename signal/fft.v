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
	has_bluestein bool
	valid         bool
}

fn translate_tensor_error(err IError) IError {
	code := errors.code_of(err)
	errors.destroy_error(err)
	return match code {
		tensor.err_invalid_policy {
			errors.new_literal(err_invalid_policy, .invalid_input, 'invalid tensor policy')
		}
		tensor.err_uninitialized {
			errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized tensor view')
		}
		tensor.err_shape_mismatch, tensor.err_invalid_shape, tensor.err_out_of_bounds {
			errors.new_literal(err_length_mismatch, .invalid_input, 'tensor shape or index mismatch')
		}
		tensor.err_nan_or_inf {
			errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite tensor value')
		}
		tensor.err_unsupported_device {
			errors.new_literal(err_unsupported_device, .unsupported, 'unsupported non-CPU device')
		}
		else {
			errors.new_literal(err_internal, .internal, 'unexpected tensor dependency error')
		}
	}
}

fn radix2_fft_inplace(mut buf memory.Buffer[Complex], twiddles &memory.Buffer[Complex], n int, inverse bool) ! {
	if n <= 1 {
		return
	}
	mut buf_view := buf.as_mut_view() or { return translate_memory_error(err) }
	tw_view := twiddles.as_view() or { return translate_memory_error(err) }
	unsafe {
		mut data := &Complex(buf_view.raw_mut_ptr())
		tw := &Complex(tw_view.raw_ptr())
		// Bit-reversal permutation.
		mut j := 0
		for i := 1; i < n; i++ {
			mut bit := n >> 1
			for (j & bit) != 0 {
				j ^= bit
				bit >>= 1
			}
			j ^= bit
			if i < j {
				tmp := data[i]
				data[i] = data[j]
				data[j] = tmp
			}
		}
		// Cooley-Tukey iterative radix-2 butterflies.
		mut half := 1
		mut step := 2
		for step <= n {
			stride := n / step
			for k := 0; k < n; k += step {
				for m := 0; m < half; m++ {
					w_raw := tw[m * stride]
					w := if inverse { w_raw.conj() } else { w_raw }
					u := data[k + m]
					t := w.mul(data[k + m + half])
					data[k + m] = u.add(t)
					data[k + m + half] = u.sub(t)
				}
			}
			half = step
			step <<= 1
		}
	}
}

// new_fft_plan allocates and precomputes an FftPlan for cfg.
pub fn new_fft_plan(cfg FftConfig) !FftPlan {
	cfg.validate()!
	n := cfg.len
	is_pow2 := (n & (n - 1)) == 0
	mut plan := FftPlan{
		cfg:     cfg
		is_pow2: is_pow2
	}
	mut ok := false
	defer {
		if !ok {
			plan.destroy()
		}
	}
	if is_pow2 {
		plan.pad_len = n
		tw_len := if n > 1 { n / 2 } else { 1 }
		plan.twiddles = memory.buffer[Complex](tw_len) or { return translate_memory_error(err) }
		plan.scratch_a = memory.buffer[Complex](n) or { return translate_memory_error(err) }
		for k := 0; k < tw_len; k++ {
			angle := -2.0 * math.pi * f64(k) / f64(n)
			plan.twiddles.set(k, complex(math.cos(angle), math.sin(angle))) or {
				return translate_memory_error(err)
			}
		}
		plan.valid = true
		ok = true
		return plan
	}
	needed := u64(2) * u64(n) - 1
	mut pad_u64 := u64(1)
	for pad_u64 < needed {
		pad_u64 = memory.checked_mul_u64(pad_u64, 2) or { return translate_memory_error(err) }
	}
	if pad_u64 > u64(max_int)
		|| !memory.check_array_metadata_cap(int(pad_u64), u64(sizeof(Complex))) {
		return errors.new_literal(err_overflow, .invalid_input, 'Bluestein padded FFT length overflows representable buffer')
	}
	pad_len := int(pad_u64)
	plan.pad_len = pad_len
	plan.has_bluestein = true
	tw_len := pad_len / 2
	plan.twiddles = memory.buffer[Complex](tw_len) or { return translate_memory_error(err) }
	plan.chirp = memory.buffer[Complex](n) or { return translate_memory_error(err) }
	plan.chirp_fft = memory.buffer[Complex](pad_len) or { return translate_memory_error(err) }
	plan.scratch_a = memory.buffer[Complex](pad_len) or { return translate_memory_error(err) }
	for k := 0; k < tw_len; k++ {
		angle := -2.0 * math.pi * f64(k) / f64(pad_len)
		plan.twiddles.set(k, complex(math.cos(angle), math.sin(angle))) or {
			return translate_memory_error(err)
		}
	}
	chirp_sign := if cfg.direction == .forward { -1.0 } else { 1.0 }
	two_n := u64(2) * u64(n)
	for k := 0; k < n; k++ {
		k2_mod := (u64(k) * u64(k)) % two_n
		angle := chirp_sign * math.pi * f64(k2_mod) / f64(n)
		plan.chirp.set(k, complex(math.cos(angle), math.sin(angle))) or {
			return translate_memory_error(err)
		}
	}
	plan.chirp_fft.fill(Complex{}) or { return translate_memory_error(err) }
	c0 := plan.chirp.at(0) or { return translate_memory_error(err) }
	plan.chirp_fft.set(0, c0.conj()) or { return translate_memory_error(err) }
	for m := 1; m < n; m++ {
		cm := (plan.chirp.at(m) or { return translate_memory_error(err) }).conj()
		plan.chirp_fft.set(m, cm) or { return translate_memory_error(err) }
		plan.chirp_fft.set(pad_len - m, cm) or { return translate_memory_error(err) }
	}
	radix2_fft_inplace(mut plan.chirp_fft, &plan.twiddles, pad_len, false)!
	plan.valid = true
	ok = true
	return plan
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

fn (p &FftPlan) norm_scale() f64 {
	return match p.cfg.normalization {
		.unscaled { 1.0 }
		.backward {
			if p.cfg.direction == .inverse { 1.0 / f64(p.cfg.len) } else { 1.0 }
		}
		.ortho { 1.0 / math.sqrt(f64(p.cfg.len)) }
		.unset { 1.0 }
	}
}

fn (mut p FftPlan) execute_scratch_a() ! {
	n := p.cfg.len
	norm_s := p.norm_scale()
	// Pre-scale extreme inputs when normalization shrinks outputs (e.g. .backward/.ortho)
	// so representable normalized answers like IFFT([1e308, 1e308]) = [1e308, 0] do not
	// spuriously overflow during unscaled butterflies.
	mut pre_scale := 1.0
	if norm_s < 1.0 && n > 1 {
		mut max_comp := 0.0
		mut sa_pre := p.scratch_a.as_mut_view() or { return translate_memory_error(err) }
		unsafe {
			mut sa := &Complex(sa_pre.raw_mut_ptr())
			for k := 0; k < n; k++ {
				ar := math.abs(sa[k].re)
				ai := math.abs(sa[k].im)
				if ar > max_comp {
					max_comp = ar
				}
				if ai > max_comp {
					max_comp = ai
				}
			}
			if math.is_finite(max_comp) && max_comp > 1e150 {
				pre_scale = max_comp
				inv_pre := 1.0 / pre_scale
				for k := 0; k < n; k++ {
					sa[k] = sa[k].scale(inv_pre)
				}
			}
		}
	}
	if p.is_pow2 {
		radix2_fft_inplace(mut p.scratch_a, &p.twiddles, n, p.cfg.direction == .inverse)!
	} else {
		mut sa_view := p.scratch_a.as_mut_view() or { return translate_memory_error(err) }
		ch_view := p.chirp.as_view() or { return translate_memory_error(err) }
		cf_view := p.chirp_fft.as_view() or { return translate_memory_error(err) }
		unsafe {
			mut sa := &Complex(sa_view.raw_mut_ptr())
			ch := &Complex(ch_view.raw_ptr())
			for k := 0; k < n; k++ {
				sa[k] = sa[k].mul(ch[k])
			}
			for k := n; k < p.pad_len; k++ {
				sa[k] = Complex{}
			}
		}
		radix2_fft_inplace(mut p.scratch_a, &p.twiddles, p.pad_len, false)!
		unsafe {
			mut sa := &Complex(sa_view.raw_mut_ptr())
			cf := &Complex(cf_view.raw_ptr())
			for k := 0; k < p.pad_len; k++ {
				sa[k] = sa[k].mul(cf[k])
			}
		}
		radix2_fft_inplace(mut p.scratch_a, &p.twiddles, p.pad_len, true)!
		inv_pad := 1.0 / f64(p.pad_len)
		unsafe {
			mut sa := &Complex(sa_view.raw_mut_ptr())
			ch := &Complex(ch_view.raw_ptr())
			for k := 0; k < n; k++ {
				sa[k] = sa[k].scale(inv_pad).mul(ch[k])
			}
		}
	}
	post_scale := norm_s * pre_scale
	mut sa_view := p.scratch_a.as_mut_view() or { return translate_memory_error(err) }
	unsafe {
		mut sa := &Complex(sa_view.raw_mut_ptr())
		if post_scale != 1.0 {
			for k := 0; k < n; k++ {
				sa[k] = sa[k].scale(post_scale)
			}
		}
		if p.cfg.nan_policy == .reject {
			for k := 0; k < n; k++ {
				if !sa[k].is_finite() {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite FFT output')
				}
			}
		}
	}
}

// transform_into executes the planned complex FFT from input into dst with 0 heap allocations.
// Enforces explicit memory.AliasPolicy and error atomicity.
pub fn (mut p FftPlan) transform_into(input []Complex, mut dst []Complex, alias memory.AliasPolicy) ! {
	if !p.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized FftPlan')
	}
	if alias == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset AliasPolicy')
	}
	n := p.cfg.len
	if input.len != n || dst.len != n {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'FFT input or destination length mismatch')
	}
	if alias == .forbid_overlap && slices_overlap_bytes(input, dst) {
		return errors.new_literal(err_overlap_denied, .conflict, 'overlapping FFT input and dst denied')
	}
	if p.cfg.nan_policy == .reject {
		for v in input {
			if !v.is_finite() {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite FFT input sample')
			}
		}
	}
	mut sa_view := p.scratch_a.as_mut_view() or { return translate_memory_error(err) }
	unsafe {
		mut sa := &Complex(sa_view.raw_mut_ptr())
		for k := 0; k < n; k++ {
			sa[k] = input[k]
		}
	}
	p.execute_scratch_a()!
	unsafe {
		sa := &Complex(sa_view.raw_mut_ptr())
		for k := 0; k < n; k++ {
			dst[k] = sa[k]
		}
	}
}

// transform_real_into executes a forward FFT on real-valued f64 samples into complex dst.
// Rejects .inverse plans with err_invalid_policy.
pub fn (mut p FftPlan) transform_real_into(samples []f64, mut dst []Complex) ! {
	if !p.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized FftPlan')
	}
	if p.cfg.direction != .forward {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'transform_real_into requires forward FftPlan')
	}
	n := p.cfg.len
	if samples.len != n || dst.len != n {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'FFT samples or destination length mismatch')
	}
	if p.cfg.nan_policy == .reject {
		for v in samples {
			if !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite real FFT sample')
			}
		}
	}
	mut sa_view := p.scratch_a.as_mut_view() or { return translate_memory_error(err) }
	unsafe {
		mut sa := &Complex(sa_view.raw_mut_ptr())
		for k := 0; k < n; k++ {
			sa[k] = complex(samples[k], 0.0)
		}
	}
	p.execute_scratch_a()!
	unsafe {
		sa := &Complex(sa_view.raw_mut_ptr())
		for k := 0; k < n; k++ {
			dst[k] = sa[k]
		}
	}
}

// transform_tensor_into executes a forward FFT on a 1D CPU tensor.TensorView[f64].
// Rejects .inverse plans with err_invalid_policy and non-CPU views with err_unsupported_device.
pub fn (mut p FftPlan) transform_tensor_into(samples tensor.TensorView[f64], mut dst []Complex) ! {
	if !p.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized FftPlan')
	}
	if p.cfg.direction != .forward {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'transform_tensor_into requires forward FftPlan')
	}
	if !samples.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized TensorView')
	}
	if !samples.device().is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'transform_tensor_into requires CPU TensorView')
	}
	n := p.cfg.len
	if samples.rank() != 1 || dst.len != n {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'tensor or destination length mismatch')
	}
	d0 := samples.shape().dim(0) or { return translate_tensor_error(err) }
	if d0 != i64(n) {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'tensor or destination length mismatch')
	}
	mut sa_view := p.scratch_a.as_mut_view() or { return translate_memory_error(err) }
	unsafe {
		mut sa := &Complex(sa_view.raw_mut_ptr())
		for k := 0; k < n; k++ {
			val := samples.at_1d(i64(k)) or { return translate_tensor_error(err) }
			if p.cfg.nan_policy == .reject && !math.is_finite(val) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite tensor FFT sample')
			}
			sa[k] = complex(val, 0.0)
		}
	}
	p.execute_scratch_a()!
	unsafe {
		sa := &Complex(sa_view.raw_mut_ptr())
		for k := 0; k < n; k++ {
			dst[k] = sa[k]
		}
	}
}

// destroy releases precomputed twiddle and scratch buffers idempotently
// (safe on zero or partially initialized values).
pub fn (mut p FftPlan) destroy() {
	p.twiddles.destroy()
	p.chirp.destroy()
	p.chirp_fft.destroy()
	p.scratch_a.destroy()
	p = FftPlan{}
}
