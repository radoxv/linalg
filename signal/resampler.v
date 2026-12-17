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
	g := gcd_int(cfg.up, cfg.down)
	ru := cfg.up / g
	rd := cfg.down / g
	tpp := cfg.taps_per_phase
	out_rate := (cfg.in_rate_hz / f64(rd)) * f64(ru)
	mut r := Resampler{
		in_rate:  cfg.in_rate_hz
		out_rate: out_rate
		up_val:   ru
		down_val: rd
		tpp:      tpp
		nan_pol:  cfg.nan_policy
	}
	mut ok := false
	defer {
		if !ok {
			r.destroy()
		}
	}
	total := ru * tpp
	r.phases = memory.buffer[f64](total) or { return translate_memory_error(err) }
	r.history = memory.buffer[f64](tpp) or { return translate_memory_error(err) }
	r.history.fill(0.0) or { return translate_memory_error(err) }
	fc := if ru < rd { 0.5 / f64(rd) } else { 0.5 / f64(ru) }
	mid := f64(total - 1) * 0.5
	for p := 0; p < ru; p++ {
		mut branch_sum := 0.0
		for k := 0; k < tpp; k++ {
			idx := p + k * ru
			w := compute_window_value(idx, total, cfg.window_kind, .symmetric)
			m := f64(idx) - mid
			sinc := if m == 0.0 {
				2.0 * fc
			} else {
				math.sin(2.0 * math.pi * fc * m) / (math.pi * m)
			}
			val := w * sinc
			r.phases.set(p * tpp + k, val) or { return translate_memory_error(err) }
			branch_sum += val
		}
		if branch_sum == 0.0 || !math.is_finite(branch_sum) {
			return errors.new_literal(err_invalid_length, .invalid_input, 'polyphase branch has zero or non-finite sum')
		}
		for k := 0; k < tpp; k++ {
			v := r.phases.at(p * tpp + k) or { return translate_memory_error(err) }
			r.phases.set(p * tpp + k, v / branch_sum) or { return translate_memory_error(err) }
		}
	}
	r.valid = true
	ok = true
	return r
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
	if input_len == 0 {
		return 0
	}
	in_u := u64(input_len)
	up_u := u64(r.up_val)
	down_u := u64(r.down_val)
	phase_u := u64(r.phase)
	// Decompose input_len = q * down + rem and compute rem * up = q_rem * down + r_rem
	// with 0 <= r_rem < down via overflow-free binary long division (since rem < down <= max_int,
	// 2 * r_rem and r_rem + rem stay strictly below 2 * down < max_u64).
	q := in_u / down_u
	rem := in_u % down_u
	base := memory.checked_mul_u64(q, up_u) or { return translate_memory_error(err) }
	mut q_rem := u64(0)
	mut r_rem := u64(0)
	if rem > 0 {
		for bit := 62; bit >= 0; bit-- {
			q_rem <<= 1
			r_rem <<= 1
			if r_rem >= down_u {
				r_rem -= down_u
				q_rem++
			}
			if ((up_u >> u64(bit)) & u64(1)) != 0 {
				r_rem += rem
				if r_rem >= down_u {
					r_rem -= down_u
					q_rem++
				}
			}
		}
	}
	total_q := memory.checked_add_u64(base, q_rem) or { return translate_memory_error(err) }
	// Outputs occur at phase + m * down < total_q * down + r_rem (0 <= phase, r_rem < down).
	out_u64 := if r_rem > phase_u {
		memory.checked_add_u64(total_q, u64(1)) or { return translate_memory_error(err) }
	} else {
		total_q
	}
	if out_u64 > u64(max_int) {
		return errors.new_literal(err_overflow, .invalid_input, 'resampler output length overflows int')
	}
	return int(out_u64)
}

// push_into streams input samples through the polyphase bank into strictly disjoint dst,
// returning the number of output samples written. Fails closed with err_length_mismatch
// if dst.len < max_output_len(input.len), or err_overlap_denied if input aliases dst,
// without mutating internal phase/history or dst.
pub fn (mut r Resampler) push_into(input []f64, mut dst []f64) !int {
	if !r.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Resampler')
	}
	if slices_overlap_bytes(input, dst) {
		return errors.new_literal(err_overlap_denied, .conflict, 'overlapping resampler input and dst denied')
	}
	needed := r.max_output_len(input.len)!
	if dst.len < needed {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'resampler dst shorter than max_output_len')
	}
	if r.nan_pol == .reject {
		for v in input {
			if !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite resampler input sample')
			}
		}
	}
	if input.len == 0 {
		return 0
	}
	mut saved_history := r.history.clone() or { return translate_memory_error(err) }
	defer {
		saved_history.destroy()
	}
	saved_head := r.head
	saved_phase := r.phase
	buf_len := if needed > 0 { needed } else { 1 }
	mut tmp := memory.buffer[f64](buf_len) or { return translate_memory_error(err) }
	defer {
		tmp.destroy()
	}
	pv := r.phases.as_view() or { return translate_memory_error(err) }
	mut hv := r.history.as_mut_view() or { return translate_memory_error(err) }
	mut phase_u := u64(r.phase)
	up_u := u64(r.up_val)
	down_u := u64(r.down_val)
	mut out_idx := 0
	unsafe {
		phases := &f64(pv.raw_ptr())
		mut hist := &f64(hv.raw_mut_ptr())
		for i := 0; i < input.len; i++ {
			old_head := r.head
			hist[old_head] = input[i]
			r.head = (old_head + 1) % r.tpp
			for phase_u < up_u {
				mut acc := 0.0
				base := int(phase_u) * r.tpp
				for k := 0; k < r.tpp; k++ {
					h_idx := (old_head + r.tpp - k) % r.tpp
					acc += phases[base + k] * hist[h_idx]
				}
				if r.nan_pol == .reject && !math.is_finite(acc) {
					r.head = saved_head
					r.phase = saved_phase
					saved_history.copy_into(mut hv, .forbid_overlap) or {
						errors.destroy_error(err)
					}
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite resampler output')
				}
				tmp.set(out_idx, acc) or { return translate_memory_error(err) }
				out_idx++
				phase_u += down_u
			}
			phase_u -= up_u
		}
	}
	r.phase = int(phase_u)
	tv := tmp.as_view() or { return translate_memory_error(err) }
	unsafe {
		ptr := &f64(tv.raw_ptr())
		for i := 0; i < out_idx; i++ {
			dst[i] = ptr[i]
		}
	}
	return out_idx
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
