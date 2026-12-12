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
