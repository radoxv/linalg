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
	n := cfg.taps.len
	mut f := FirFilter{
		rate_hz: cfg.sample_rate_hz
		nan_pol: cfg.nan_policy
		n_taps:  n
	}
	mut ok := false
	defer {
		if !ok {
			f.destroy()
		}
	}
	f.taps_buf = memory.buffer[f64](n) or { return translate_memory_error(err) }
	f.delay_buf = memory.buffer[f64](n) or { return translate_memory_error(err) }
	f.delay_buf.fill(0.0) or { return translate_memory_error(err) }
	for i := 0; i < n; i++ {
		f.taps_buf.set(i, cfg.taps[i]) or { return translate_memory_error(err) }
	}
	f.valid = true
	ok = true
	return f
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
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized FirFilter')
	}
	if f.nan_pol == .reject && !math.is_finite(x) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite FIR input sample')
	}
	tv := f.taps_buf.as_view() or { return translate_memory_error(err) }
	mut dv := f.delay_buf.as_mut_view() or { return translate_memory_error(err) }
	mut acc := 0.0
	unsafe {
		taps := &f64(tv.raw_ptr())
		delay := &f64(dv.raw_mut_ptr())
		acc = taps[0] * x
		for k := 1; k < f.n_taps; k++ {
			idx := (f.head + f.n_taps - k) % f.n_taps
			acc += taps[k] * delay[idx]
		}
		if f.nan_pol == .reject && !math.is_finite(acc) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite FIR output')
		}
		delay[f.head] = x
	}
	f.head = (f.head + 1) % f.n_taps
	return acc
}

// process_into filters input into dst enforcing AliasPolicy and error atomicity.
pub fn (mut f FirFilter) process_into(input []f64, mut dst []f64, alias memory.AliasPolicy) ! {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized FirFilter')
	}
	if alias == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset AliasPolicy')
	}
	if input.len != dst.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'FIR input and dst length mismatch')
	}
	if alias == .forbid_overlap && slices_overlap_bytes(input, dst) {
		return errors.new_literal(err_overlap_denied, .conflict, 'overlapping FIR input and dst denied')
	}
	if f.nan_pol == .reject {
		for v in input {
			if !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite FIR input sample')
			}
		}
	}
	if input.len == 0 {
		return
	}
	mut saved_delay := f.delay_buf.clone() or { return translate_memory_error(err) }
	defer {
		saved_delay.destroy()
	}
	saved_head := f.head
	mut tmp := memory.buffer[f64](input.len) or { return translate_memory_error(err) }
	defer {
		tmp.destroy()
	}
	for i := 0; i < input.len; i++ {
		y := f.process_sample(input[i]) or {
			f.head = saved_head
			mut dv := f.delay_buf.as_mut_view() or { return err }
			saved_delay.copy_into(mut dv, .forbid_overlap) or { errors.destroy_error(err) }
			return err
		}
		tmp.set(i, y) or { return translate_memory_error(err) }
	}
	tv := tmp.as_view() or { return translate_memory_error(err) }
	unsafe {
		ptr := &f64(tv.raw_ptr())
		for i := 0; i < input.len; i++ {
			dst[i] = ptr[i]
		}
	}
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

// recommended_fft_fir_size returns a power-of-two FFT size suited for overlap-save
// convolution of a filter with tap_count taps (targeting >= 4 * tap_count, minimum 64,
// capped at max_fft_len). Fails closed on non-positive or > max_fft_len tap_count.
pub fn recommended_fft_fir_size(tap_count int) !int {
	if tap_count <= 0 {
		return errors.new_literal(err_invalid_length, .invalid_input, 'tap_count must be positive')
	}
	if tap_count > max_fft_len {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'tap_count exceeds max_fft_len')
	}
	target := u64(tap_count) * u64(4)
	mut sz := u64(64)
	for sz < target && sz < u64(max_fft_len) {
		sz <<= 1
	}
	if sz > u64(max_fft_len) {
		sz = u64(max_fft_len)
	}
	if sz < u64(tap_count) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'FFT FIR size exceeds max_fft_len')
	}
	return int(sz)
}

// FftFirConfig configures an opt-in streaming overlap-save FFT FIR filter with explicit
// sampling rate, tap coefficients, power-of-two FFT size, and NaN policy.
// Zero value FftFirConfig{} fails closed.
pub struct FftFirConfig {
pub:
	sample_rate_hz f64
	taps           []f64
	fft_size       int
	nan_policy     kernels.NanPolicy
}

// validate verifies positive finite sample_rate_hz, non-empty finite taps,
// explicit nan_policy, and a power-of-two fft_size in [taps.len, max_fft_len].
pub fn (c FftFirConfig) validate() ! {
	if c.nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy in FftFirConfig')
	}
	if !math.is_finite(c.sample_rate_hz) || c.sample_rate_hz <= 0.0 {
		return errors.new_literal(err_invalid_rate, .invalid_input, 'sample_rate_hz must be finite and positive')
	}
	if c.taps.len == 0 {
		return errors.new_literal(err_invalid_length, .invalid_input, 'FFT FIR taps cannot be empty')
	}
	if c.taps.len > max_fft_len {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'FFT FIR taps length exceeds max_fft_len')
	}
	for t in c.taps {
		if !math.is_finite(t) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'FFT FIR taps must be finite')
		}
	}
	if c.fft_size <= 0 {
		return errors.new_literal(err_invalid_length, .invalid_input, 'FFT FIR fft_size must be positive')
	}
	if c.fft_size > max_fft_len {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'FFT FIR fft_size exceeds max_fft_len')
	}
	if (c.fft_size & (c.fft_size - 1)) != 0 {
		return errors.new_literal(err_invalid_length, .invalid_input, 'FFT FIR fft_size must be a power of two')
	}
	if c.fft_size < c.taps.len {
		return errors.new_literal(err_invalid_length, .invalid_input, 'FFT FIR fft_size must be at least taps.len')
	}
}

const fft_fir_scale_hi = 1e100
const fft_fir_scale_lo = 1e-100

// FftFirFilter is an opt-in causal streaming FIR filter using overlap-save FFT
// convolution with half-length real-FFT packing. Produces causal output matching
// FirFilter across arbitrary chunk sizes within block-norm-relative FFT tolerance
// O(eps * ||h||_2 * ||x_block||_2 * log(fft_size)), with explicit tail flushing
// via flush_into. Error atomicity preserves caller dst and observable overlap
// history (disposable internal FFT scratch workspaces are not observable state).
// Single owner; call destroy() idempotently under -gc none.
pub struct FftFirFilter {
mut:
	rate_hz       f64
	nan_pol       kernels.NanPolicy
	n_taps        int
	fft_n         int
	blk_size      int
	tap0          f64
	tap_scale_exp int
	taps_buf      memory.Buffer[f64]
	fwd_plan      FftPlan
	inv_plan      FftPlan
	h_spec        memory.Buffer[Complex]
	rtw           memory.Buffer[Complex]
	y_spec        memory.Buffer[Complex]
	time_buf      memory.Buffer[f64]
	overlap       memory.Buffer[f64]
	saved_overlap memory.Buffer[f64]
	out_scratch   memory.Buffer[f64]
	valid         bool
}

// new_fft_fir_filter validates cfg and precomputes the filter spectrum and overlap-save
// scratch workspaces.
pub fn new_fft_fir_filter(cfg FftFirConfig) !FftFirFilter {
	cfg.validate()!
	n_taps := cfg.taps.len
	fft_n := cfg.fft_size
	blk := fft_n - (n_taps - 1)
	mut f := FftFirFilter{
		rate_hz:  cfg.sample_rate_hz
		nan_pol:  cfg.nan_policy
		n_taps:   n_taps
		fft_n:    fft_n
		blk_size: blk
		tap0:     cfg.taps[0]
	}
	mut ok := false
	defer {
		if !ok {
			f.destroy()
		}
	}
	f.taps_buf = memory.buffer[f64](n_taps) or { return translate_memory_error(err) }
	for i := 0; i < n_taps; i++ {
		f.taps_buf.set(i, cfg.taps[i]) or { return translate_memory_error(err) }
	}
	f.out_scratch = memory.buffer[f64](blk) or { return translate_memory_error(err) }
	if n_taps > 1 {
		ov := n_taps - 1
		f.overlap = memory.buffer[f64](ov) or { return translate_memory_error(err) }
		f.overlap.fill(0.0) or { return translate_memory_error(err) }
		f.saved_overlap = memory.buffer[f64](ov) or { return translate_memory_error(err) }
		f.saved_overlap.fill(0.0) or { return translate_memory_error(err) }
		mut max_tap := 0.0
		for t in cfg.taps {
			at := math.abs(t)
			if at > max_tap {
				max_tap = at
			}
		}
		if max_tap > fft_fir_scale_hi || (max_tap > 0.0 && max_tap < fft_fir_scale_lo) {
			_, exp_t := math.frexp(max_tap)
			f.tap_scale_exp = exp_t
		}
		// Because n_taps > 1 and fft_n >= n_taps is a power of two, fft_n >= 2 and
		// half = fft_n / 2 is a power of two, so both FftPlans execute in-place radix-2 in scratch_a.
		half := fft_n / 2
		f.fwd_plan = new_fft_plan(FftConfig{
			len:            half
			sample_rate_hz: cfg.sample_rate_hz
			direction:      .forward
			normalization:  .unscaled
			nan_policy:     cfg.nan_policy
		})!
		f.inv_plan = new_fft_plan(FftConfig{
			len:            half
			sample_rate_hz: cfg.sample_rate_hz
			direction:      .inverse
			normalization:  .backward
			nan_policy:     cfg.nan_policy
		})!
		f.rtw = memory.buffer[Complex](half) or { return translate_memory_error(err) }
		f.h_spec = memory.buffer[Complex](half + 1) or { return translate_memory_error(err) }
		f.y_spec = memory.buffer[Complex](half + 1) or { return translate_memory_error(err) }
		f.time_buf = memory.buffer[f64](fft_n) or { return translate_memory_error(err) }
		mut rtw_mv := f.rtw.as_mut_view() or { return translate_memory_error(err) }
		mut sa_mv := f.fwd_plan.scratch_a.as_mut_view() or { return translate_memory_error(err) }
		mut h_mv := f.h_spec.as_mut_view() or { return translate_memory_error(err) }
		unsafe {
			mut rtw_p := &Complex(rtw_mv.raw_mut_ptr())
			mut sa_p := &Complex(sa_mv.raw_mut_ptr())
			for k := 0; k < half; k++ {
				ang := -2.0 * math.pi * f64(k) / f64(fft_n)
				rtw_p[k] = complex(math.cos(ang), math.sin(ang))
			}
			for m := 0; m < half; m++ {
				re_raw := if 2 * m < n_taps { cfg.taps[2 * m] } else { 0.0 }
				im_raw := if 2 * m + 1 < n_taps { cfg.taps[2 * m + 1] } else { 0.0 }
				re := if f.tap_scale_exp == 0 {
					re_raw
				} else {
					math.ldexp(re_raw, -f.tap_scale_exp)
				}
				im := if f.tap_scale_exp == 0 {
					im_raw
				} else {
					math.ldexp(im_raw, -f.tap_scale_exp)
				}
				sa_p[m] = complex(re, im)
			}
		}
		f.fwd_plan.execute_scratch_a(false)!
		unsafe {
			sa_p := &Complex(sa_mv.raw_mut_ptr())
			rtw_p := &Complex(rtw_mv.raw_mut_ptr())
			mut h_p := &Complex(h_mv.raw_mut_ptr())
			z0 := sa_p[0]
			h_p[0] = complex(z0.re + z0.im, 0.0)
			h_p[half] = complex(z0.re - z0.im, 0.0)
			for k := 1; k < half; k++ {
				zk := sa_p[k]
				znk := sa_p[half - k].conj()
				ev_re := 0.5 * (zk.re + znk.re)
				ev_im := 0.5 * (zk.im + znk.im)
				od_re := 0.5 * (zk.im - znk.im)
				od_im := -0.5 * (zk.re - znk.re)
				w := rtw_p[k]
				h_p[k] = complex(ev_re + w.re * od_re - w.im * od_im, ev_im + w.re * od_im +
					w.im * od_re)
			}
			if cfg.nan_policy == .reject {
				for k := 0; k <= half; k++ {
					if !h_p[k].is_finite() {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite FFT FIR filter spectrum')
					}
				}
			}
		}
	}
	f.valid = true
	ok = true
	return f
}

// is_valid reports whether f holds an initialized FftFirFilter.
pub fn (f &FftFirFilter) is_valid() bool {
	return f.valid
}

// order returns tap_count - 1 (0 if uninitialized).
pub fn (f &FftFirFilter) order() int {
	return if f.valid && f.n_taps > 0 { f.n_taps - 1 } else { 0 }
}

// tap_count returns the number of FIR taps (0 if uninitialized).
pub fn (f &FftFirFilter) tap_count() int {
	return if f.valid { f.n_taps } else { 0 }
}

// fft_size returns the configured power-of-two FFT size (0 if uninitialized).
pub fn (f &FftFirFilter) fft_size() int {
	return if f.valid { f.fft_n } else { 0 }
}

// block_size returns the maximum number of new samples processed per FFT block,
// fft_size - (tap_count - 1) (0 if uninitialized).
pub fn (f &FftFirFilter) block_size() int {
	return if f.valid { f.blk_size } else { 0 }
}

// sample_rate_hz returns the configured sampling rate in Hz (0.0 if uninitialized).
pub fn (f &FftFirFilter) sample_rate_hz() f64 {
	return if f.valid { f.rate_hz } else { 0.0 }
}

// group_delay_samples returns (tap_count - 1) / 2.0 (nominal linear-phase group delay).
pub fn (f &FftFirFilter) group_delay_samples() f64 {
	return if f.valid && f.n_taps > 0 { f64(f.n_taps - 1) * 0.5 } else { 0.0 }
}

// fft_fir_direct_block evaluates exact causal direct convolution over tb[0 .. ov + chunk]
// (used when a block contains non-finite samples under .propagate or when extreme mixed
// magnitudes cause FFT rescaling to overflow while causal direct convolution may stay finite).
fn (mut f FftFirFilter) fft_fir_direct_block(tb &f64, ov int, chunk int, out_ptr voidptr) ! {
	taps_v := f.taps_buf.as_view() or { return translate_memory_error(err) }
	unsafe {
		taps := &f64(taps_v.raw_ptr())
		mut out := &f64(out_ptr)
		for i := 0; i < chunk; i++ {
			base := ov + i
			mut acc := 0.0
			for k := 0; k < f.n_taps; k++ {
				acc += taps[k] * tb[base - k]
			}
			if f.nan_pol == .reject && !math.is_finite(acc) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite FFT FIR output')
			}
			out[i] = acc
		}
		if ov > 0 {
			mut ov_mv := f.overlap.as_mut_view() or { return translate_memory_error(err) }
			mut ov_p := &f64(ov_mv.raw_mut_ptr())
			for i := 0; i < ov; i++ {
				ov_p[i] = tb[chunk + i]
			}
		}
	}
}

// fft_fir_process_block runs one overlap-save block of length chunk (1 <= chunk <= f.blk_size).
// When in_ptr is nil, chunk zero samples are fed (used by flush_into).
// Updates f.overlap strictly after validating every output sample under .reject.
fn (mut f FftFirFilter) fft_fir_process_block(in_ptr &f64, chunk int, out_ptr voidptr) ! {
	if f.n_taps == 1 {
		unsafe {
			mut out := &f64(out_ptr)
			if in_ptr == nil {
				for i := 0; i < chunk; i++ {
					out[i] = 0.0
				}
				return
			}
			if f.nan_pol == .reject {
				for i := 0; i < chunk; i++ {
					if !math.is_finite(f.tap0 * in_ptr[i]) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite FFT FIR output')
					}
				}
			}
			for i := 0; i < chunk; i++ {
				out[i] = f.tap0 * in_ptr[i]
			}
		}
		return
	}
	ov := f.n_taps - 1
	half := f.fft_n / 2
	mut tb_mv := f.time_buf.as_mut_view() or { return translate_memory_error(err) }
	mut fwd_mv := f.fwd_plan.scratch_a.as_mut_view() or { return translate_memory_error(err) }
	mut inv_mv := f.inv_plan.scratch_a.as_mut_view() or { return translate_memory_error(err) }
	h_v := f.h_spec.as_view() or { return translate_memory_error(err) }
	rtw_v := f.rtw.as_view() or { return translate_memory_error(err) }
	mut ys_mv := f.y_spec.as_mut_view() or { return translate_memory_error(err) }
	mut has_nonfinite := false
	mut max_abs := 0.0
	unsafe {
		mut tb := &f64(tb_mv.raw_mut_ptr())
		ov_v := f.overlap.as_view() or { return translate_memory_error(err) }
		ov_p := &f64(ov_v.raw_ptr())
		for i := 0; i < ov; i++ {
			v := ov_p[i]
			tb[i] = v
			if !math.is_finite(v) {
				has_nonfinite = true
			} else {
				av := math.abs(v)
				if av > max_abs {
					max_abs = av
				}
			}
		}
		if in_ptr == nil {
			for i := 0; i < chunk; i++ {
				tb[ov + i] = 0.0
			}
		} else {
			for i := 0; i < chunk; i++ {
				v := in_ptr[i]
				tb[ov + i] = v
				if !math.is_finite(v) {
					has_nonfinite = true
				} else {
					av := math.abs(v)
					if av > max_abs {
						max_abs = av
					}
				}
			}
		}
		if has_nonfinite {
			f.fft_fir_direct_block(tb, ov, chunk, out_ptr)!
			return
		}
		if max_abs == 0.0 {
			mut out := &f64(out_ptr)
			for i := 0; i < chunk; i++ {
				out[i] = 0.0
			}
			mut ov_mv := f.overlap.as_mut_view() or { return translate_memory_error(err) }
			mut ov_mut := &f64(ov_mv.raw_mut_ptr())
			for i := 0; i < ov; i++ {
				ov_mut[i] = tb[chunk + i]
			}
			return
		}
		for i := ov + chunk; i < f.fft_n; i++ {
			tb[i] = 0.0
		}
	}
	mut in_exp := 0
	if max_abs > fft_fir_scale_hi || max_abs < fft_fir_scale_lo {
		_, e := math.frexp(max_abs)
		in_exp = e
	}
	total_exp := in_exp + f.tap_scale_exp
	unsafe {
		tb := &f64(tb_mv.raw_mut_ptr())
		mut fwd_sa := &Complex(fwd_mv.raw_mut_ptr())
		if in_exp == 0 {
			for m := 0; m < half; m++ {
				fwd_sa[m] = complex(tb[2 * m], tb[2 * m + 1])
			}
		} else {
			for m := 0; m < half; m++ {
				fwd_sa[m] = complex(math.ldexp(tb[2 * m], -in_exp), math.ldexp(tb[2 * m + 1],
					-in_exp))
			}
		}
	}
	f.fwd_plan.execute_scratch_a(false)!
	unsafe {
		fwd_sa := &Complex(fwd_mv.raw_mut_ptr())
		mut inv_sa := &Complex(inv_mv.raw_mut_ptr())
		h_p := &Complex(h_v.raw_ptr())
		rtw_p := &Complex(rtw_v.raw_ptr())
		mut ys := &Complex(ys_mv.raw_mut_ptr())
		z0 := fwd_sa[0]
		y0 := (z0.re + z0.im) * h_p[0].re
		yh := (z0.re - z0.im) * h_p[half].re
		ys[0] = complex(y0, 0.0)
		ys[half] = complex(yh, 0.0)
		for k := 1; k < half; k++ {
			zk := fwd_sa[k]
			znk := fwd_sa[half - k].conj()
			ev_re := 0.5 * (zk.re + znk.re)
			ev_im := 0.5 * (zk.im + znk.im)
			od_re := 0.5 * (zk.im - znk.im)
			od_im := -0.5 * (zk.re - znk.re)
			w := rtw_p[k]
			x_re := ev_re + w.re * od_re - w.im * od_im
			x_im := ev_im + w.re * od_im + w.im * od_re
			hk := h_p[k]
			ys[k] = complex(x_re * hk.re - x_im * hk.im, x_re * hk.im + x_im * hk.re)
		}
		z0_inv := complex(0.5 * (y0 + yh), 0.5 * (y0 - yh))
		if f.nan_pol == .reject && !z0_inv.is_finite() {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite FFT FIR spectrum product')
		}
		inv_sa[0] = z0_inv
		for k := 1; k < half; k++ {
			yk := ys[k]
			ynk := ys[half - k].conj()
			ev_re := 0.5 * (yk.re + ynk.re)
			ev_im := 0.5 * (yk.im + ynk.im)
			df_re := 0.5 * (yk.re - ynk.re)
			df_im := 0.5 * (yk.im - ynk.im)
			w := rtw_p[k]
			t_re := w.re * df_re + w.im * df_im
			t_im := w.re * df_im - w.im * df_re
			zi := complex(ev_re - t_im, ev_im + t_re)
			if f.nan_pol == .reject && !zi.is_finite() {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite FFT FIR spectrum product')
			}
			inv_sa[k] = zi
		}
	}
	f.inv_plan.execute_scratch_a(false)!
	mut has_out_nonfinite := false
	unsafe {
		inv_sa := &Complex(inv_mv.raw_mut_ptr())
		mut out := &f64(out_ptr)
		if total_exp == 0 {
			for i := 0; i < chunk; i++ {
				idx := ov + i
				m := idx >> 1
				val := if (idx & 1) == 0 { inv_sa[m].re } else { inv_sa[m].im }
				if !math.is_finite(val) {
					has_out_nonfinite = true
					break
				}
				out[i] = val
			}
		} else {
			for i := 0; i < chunk; i++ {
				idx := ov + i
				m := idx >> 1
				raw := if (idx & 1) == 0 { inv_sa[m].re } else { inv_sa[m].im }
				val := math.ldexp(raw, total_exp)
				if !math.is_finite(val) {
					has_out_nonfinite = true
					break
				}
				out[i] = val
			}
		}
	}
	if has_out_nonfinite {
		f.fft_fir_direct_block(unsafe { &f64(tb_mv.raw_mut_ptr()) }, ov, chunk, out_ptr)!
		return
	}
	unsafe {
		tb := &f64(tb_mv.raw_mut_ptr())
		mut ov_mv := f.overlap.as_mut_view() or { return translate_memory_error(err) }
		mut ov_p := &f64(ov_mv.raw_mut_ptr())
		for i := 0; i < ov; i++ {
			ov_p[i] = tb[chunk + i]
		}
	}
}

// process_into filters input into dst via causal overlap-save FFT convolution,
// enforcing memory.AliasPolicy and error atomicity (dst and internal history are
// unchanged on any rejection). Performs 0 heap allocations when input.len <= block_size().
pub fn (mut f FftFirFilter) process_into(input []f64, mut dst []f64, alias memory.AliasPolicy) ! {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized FftFirFilter')
	}
	if alias == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset AliasPolicy')
	}
	if input.len != dst.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'FFT FIR input and dst length mismatch')
	}
	if alias == .forbid_overlap && slices_overlap_bytes(input, dst) {
		return errors.new_literal(err_overlap_denied, .conflict, 'overlapping FFT FIR input and dst denied')
	}
	if f.nan_pol == .reject {
		for v in input {
			if !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite FFT FIR input sample')
			}
		}
	}
	if input.len == 0 {
		return
	}
	if input.len <= f.blk_size {
		mut sc_mv := f.out_scratch.as_mut_view() or { return translate_memory_error(err) }
		sc_ptr := unsafe { sc_mv.raw_mut_ptr() }
		f.fft_fir_process_block(unsafe { &f64(input.data) }, input.len, sc_ptr)!
		unsafe {
			sc := &f64(sc_ptr)
			for i := 0; i < input.len; i++ {
				dst[i] = sc[i]
			}
		}
		return
	}
	ov := f.n_taps - 1
	if ov > 0 {
		mut sv := f.saved_overlap.as_mut_view() or { return translate_memory_error(err) }
		f.overlap.copy_into(mut sv, .forbid_overlap) or { return translate_memory_error(err) }
	}
	mut tmp := memory.buffer[f64](input.len) or { return translate_memory_error(err) }
	defer {
		tmp.destroy()
	}
	mut tmp_mv := tmp.as_mut_view() or { return translate_memory_error(err) }
	tmp_ptr := unsafe { tmp_mv.raw_mut_ptr() }
	mut pos := 0
	for pos < input.len {
		chunk := if input.len - pos < f.blk_size { input.len - pos } else { f.blk_size }
		in_p := unsafe { &f64(input.data) + pos }
		out_p := unsafe { voidptr(&f64(tmp_ptr) + pos) }
		f.fft_fir_process_block(in_p, chunk, out_p) or {
			if ov > 0 {
				mut ov_mv := f.overlap.as_mut_view() or { return err }
				f.saved_overlap.copy_into(mut ov_mv, .forbid_overlap) or {
					errors.destroy_error(err)
				}
			}
			return err
		}
		pos += chunk
	}
	unsafe {
		tp := &f64(tmp_ptr)
		for i := 0; i < input.len; i++ {
			dst[i] = tp[i]
		}
	}
}

// flush_into feeds order() trailing zero samples into the filter to emit the
// remaining linear-convolution tail of length order() = tap_count() - 1 into dst,
// leaving internal history zeroed (subsequent flush_into calls emit all zeros).
// Rejects dst.len != order() with err_length_mismatch without mutating state or dst.
pub fn (mut f FftFirFilter) flush_into(mut dst []f64) ! {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized FftFirFilter')
	}
	ov := f.n_taps - 1
	if dst.len != ov {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'FFT FIR flush dst length must equal order()')
	}
	if ov == 0 {
		return
	}
	if ov <= f.blk_size {
		mut sc_mv := f.out_scratch.as_mut_view() or { return translate_memory_error(err) }
		sc_ptr := unsafe { sc_mv.raw_mut_ptr() }
		f.fft_fir_process_block(unsafe { nil }, ov, sc_ptr)!
		unsafe {
			sc := &f64(sc_ptr)
			for i := 0; i < ov; i++ {
				dst[i] = sc[i]
			}
		}
		return
	}
	mut sv := f.saved_overlap.as_mut_view() or { return translate_memory_error(err) }
	f.overlap.copy_into(mut sv, .forbid_overlap) or { return translate_memory_error(err) }
	mut tmp := memory.buffer[f64](ov) or { return translate_memory_error(err) }
	defer {
		tmp.destroy()
	}
	mut tmp_mv := tmp.as_mut_view() or { return translate_memory_error(err) }
	tmp_ptr := unsafe { tmp_mv.raw_mut_ptr() }
	mut pos := 0
	for pos < ov {
		chunk := if ov - pos < f.blk_size { ov - pos } else { f.blk_size }
		out_p := unsafe { voidptr(&f64(tmp_ptr) + pos) }
		f.fft_fir_process_block(unsafe { nil }, chunk, out_p) or {
			mut ov_mv := f.overlap.as_mut_view() or { return err }
			f.saved_overlap.copy_into(mut ov_mv, .forbid_overlap) or { errors.destroy_error(err) }
			return err
		}
		pos += chunk
	}
	unsafe {
		tp := &f64(tmp_ptr)
		for i := 0; i < ov; i++ {
			dst[i] = tp[i]
		}
	}
}

// reset zeroes internal overlap history while retaining precomputed filter spectrum and capacity.
pub fn (mut f FftFirFilter) reset() {
	if !f.valid {
		return
	}
	if f.n_taps > 1 {
		f.overlap.fill(0.0) or { errors.destroy_error(err) }
	}
}

// destroy releases owned FFT FIR plans and scratch buffers idempotently
// (safe on zero or partially initialized values).
pub fn (mut f FftFirFilter) destroy() {
	f.taps_buf.destroy()
	f.fwd_plan.destroy()
	f.inv_plan.destroy()
	f.h_spec.destroy()
	f.rtw.destroy()
	f.y_spec.destroy()
	f.time_buf.destroy()
	f.overlap.destroy()
	f.saved_overlap.destroy()
	f.out_scratch.destroy()
	f = FftFirFilter{}
}

// design_lowpass_fir_into writes a unity-DC-gain symmetric windowed-sinc lowpass FIR
// filter into dst (length >= 1) for 0 < cutoff_hz < sample_rate_hz / 2.
// Rejects non-normalizable zero-sum tapers (such as symmetric length-2 Hann) without mutating dst.
pub fn design_lowpass_fir_into(sample_rate_hz f64, cutoff_hz f64, mut dst []f64, window_kind WindowKind) ! {
	if window_kind == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset window_kind')
	}
	if !math.is_finite(sample_rate_hz) || sample_rate_hz <= 0.0 || !math.is_finite(cutoff_hz)
		|| cutoff_hz <= 0.0 || cutoff_hz >= sample_rate_hz * 0.5 {
		return errors.new_literal(err_invalid_rate, .invalid_input, 'invalid sample_rate_hz or cutoff_hz')
	}
	if dst.len == 0 {
		return errors.new_literal(err_invalid_length, .invalid_input, 'destination taps cannot be empty')
	}
	n := dst.len
	mut tmp := memory.buffer[f64](n) or { return translate_memory_error(err) }
	defer {
		tmp.destroy()
	}
	fc := cutoff_hz / sample_rate_hz
	mid := f64(n - 1) * 0.5
	mut sum := 0.0
	for i := 0; i < n; i++ {
		w := compute_window_value(i, n, window_kind, .symmetric)
		m := f64(i) - mid
		sinc := if m == 0.0 { 2.0 * fc } else { math.sin(2.0 * math.pi * fc * m) / (math.pi * m) }
		val := w * sinc
		tmp.set(i, val) or { return translate_memory_error(err) }
		sum += val
	}
	if sum == 0.0 || !math.is_finite(sum) {
		return errors.new_literal(err_invalid_length, .invalid_input, 'windowed-sinc filter has zero or non-finite sum')
	}
	tv := tmp.as_view() or { return translate_memory_error(err) }
	unsafe {
		ptr := &f64(tv.raw_ptr())
		for i := 0; i < n; i++ {
			dst[i] = ptr[i] / sum
		}
	}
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
	if r >= 1.0 || r <= 0.0 {
		return errors.new_literal(err_unstable_filter, .invalid_input, 'IIR stability radius collapsed to boundary')
	}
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
	// Jury necessary boundary checks at every recursion degree: for monic Q_d(w) with all
	// roots strictly inside |w| < 1, Q_d(1) > 0 and (-1)^d * Q_d(-1) > 0 strictly.
	for d := deg; d >= 1; d-- {
		mut q_pos1 := 0.0
		mut q_neg1 := 0.0
		mut coeff_l1 := 0.0
		for j := 0; j <= d; j++ {
			cj := cur.at(j) or { return translate_memory_error(err) }
			q_pos1 += cj
			sign := if ((d - j) & 1) == 0 { 1.0 } else { -1.0 }
			q_neg1 += sign * cj
			coeff_l1 += math.abs(cj)
		}
		sign_d := if (d & 1) == 0 { 1.0 } else { -1.0 }
		boundary_eps := 1e-13 * coeff_l1
		if !math.is_finite(q_pos1) || !math.is_finite(q_neg1) || q_pos1 <= boundary_eps
			|| sign_d * q_neg1 <= boundary_eps {
			return errors.new_literal(err_unstable_filter, .invalid_input, 'IIR pole lies on or outside stability radius')
		}
		k := cur.at(d) or { return translate_memory_error(err) }
		if !math.is_finite(k) || math.abs(k) >= 1.0 - 1e-12 {
			return errors.new_literal(err_unstable_filter, .invalid_input, 'IIR pole lies on or outside stability radius')
		}
		denom := math.fma(-k, k, 1.0)
		if !math.is_finite(denom) || denom <= 0.0 {
			return errors.new_literal(err_unstable_filter, .invalid_input, 'IIR Schur-Cohn recursion became degenerate')
		}
		next.set(0, 1.0) or { return translate_memory_error(err) }
		for j := 1; j < d; j++ {
			cj := cur.at(j) or { return translate_memory_error(err) }
			cr := cur.at(d - j) or { return translate_memory_error(err) }
			val := math.fma(-k, cr, cj) / denom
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
	if !math.is_finite(c.stability_margin) || c.stability_margin <= 0.0 || c.stability_margin >= 1.0
		|| 1.0 - c.stability_margin >= 1.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'stability_margin must be finite in (0, 1) with 1 - margin < 1')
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
	ord := if cfg.b.len > cfg.a.len { cfg.b.len - 1 } else { cfg.a.len - 1 }
	mut f := IirFilter{
		rate_hz:   cfg.sample_rate_hz
		margin:    cfg.stability_margin
		nan_pol:   cfg.nan_policy
		ord:       ord
		has_state: ord > 0
	}
	mut ok := false
	defer {
		if !ok {
			f.destroy()
		}
	}
	f.b_buf = memory.buffer[f64](ord + 1) or { return translate_memory_error(err) }
	f.a_buf = memory.buffer[f64](ord + 1) or { return translate_memory_error(err) }
	f.b_buf.fill(0.0) or { return translate_memory_error(err) }
	f.a_buf.fill(0.0) or { return translate_memory_error(err) }
	a0 := cfg.a[0]
	for i := 0; i < cfg.b.len; i++ {
		f.b_buf.set(i, cfg.b[i] / a0) or { return translate_memory_error(err) }
	}
	for i := 0; i < cfg.a.len; i++ {
		f.a_buf.set(i, cfg.a[i] / a0) or { return translate_memory_error(err) }
	}
	if ord > 0 {
		f.state_buf = memory.buffer[f64](ord) or { return translate_memory_error(err) }
		f.state_buf.fill(0.0) or { return translate_memory_error(err) }
	}
	f.valid = true
	ok = true
	return f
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
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized IirFilter')
	}
	if f.nan_pol == .reject && !math.is_finite(x) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite IIR input sample')
	}
	bv := f.b_buf.as_view() or { return translate_memory_error(err) }
	if f.ord == 0 {
		y := unsafe { (&f64(bv.raw_ptr()))[0] * x }
		if f.nan_pol == .reject && !math.is_finite(y) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite IIR output')
		}
		return y
	}
	av := f.a_buf.as_view() or { return translate_memory_error(err) }
	mut sv := f.state_buf.as_mut_view() or { return translate_memory_error(err) }
	mut y := 0.0
	unsafe {
		b := &f64(bv.raw_ptr())
		a := &f64(av.raw_ptr())
		mut z := &f64(sv.raw_mut_ptr())
		y = b[0] * x + z[0]
		if f.nan_pol == .reject && !math.is_finite(y) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite IIR output')
		}
		if f.nan_pol == .reject {
			// Zero-allocation two-pass validation: each new z[k] depends only on x, y,
			// and the pre-update z[k + 1], so validate all state updates before mutating z.
			for k := 0; k < f.ord - 1; k++ {
				nz := b[k + 1] * x - a[k + 1] * y + z[k + 1]
				if !math.is_finite(nz) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite IIR state')
				}
			}
			nz_last := b[f.ord] * x - a[f.ord] * y
			if !math.is_finite(nz_last) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite IIR state')
			}
		}
		for k := 0; k < f.ord - 1; k++ {
			z[k] = b[k + 1] * x - a[k + 1] * y + z[k + 1]
		}
		z[f.ord - 1] = b[f.ord] * x - a[f.ord] * y
	}
	return y
}

// process_into filters input into dst enforcing AliasPolicy and error atomicity.
pub fn (mut f IirFilter) process_into(input []f64, mut dst []f64, alias memory.AliasPolicy) ! {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized IirFilter')
	}
	if alias == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset AliasPolicy')
	}
	if input.len != dst.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'IIR input and dst length mismatch')
	}
	if alias == .forbid_overlap && slices_overlap_bytes(input, dst) {
		return errors.new_literal(err_overlap_denied, .conflict, 'overlapping IIR input and dst denied')
	}
	if f.nan_pol == .reject {
		for v in input {
			if !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite IIR input sample')
			}
		}
	}
	if input.len == 0 {
		return
	}
	mut saved_state := memory.Buffer[f64]{}
	if f.has_state {
		saved_state = f.state_buf.clone() or { return translate_memory_error(err) }
	}
	defer {
		saved_state.destroy()
	}
	mut tmp := memory.buffer[f64](input.len) or { return translate_memory_error(err) }
	defer {
		tmp.destroy()
	}
	for i := 0; i < input.len; i++ {
		y := f.process_sample(input[i]) or {
			if f.has_state {
				mut sv := f.state_buf.as_mut_view() or { return err }
				saved_state.copy_into(mut sv, .forbid_overlap) or { errors.destroy_error(err) }
			}
			return err
		}
		tmp.set(i, y) or { return translate_memory_error(err) }
	}
	tv := tmp.as_view() or { return translate_memory_error(err) }
	unsafe {
		ptr := &f64(tv.raw_ptr())
		for i := 0; i < input.len; i++ {
			dst[i] = ptr[i]
		}
	}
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
