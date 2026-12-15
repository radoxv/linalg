module signal

import base.errors
import kernels
import math
import tensor

fn test_fft_config_and_zero_value_fail_closed() {
	if _ := (FftConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := (FftConfig{
		len:            0
		sample_rate_hz: 1000.0
		direction:      .forward
		normalization:  .ortho
		nan_policy:     .reject
	}).validate()
	{
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_length
		errors.destroy_error(err)
	}
	if _ := (FftConfig{
		len:            max_fft_len + 1
		sample_rate_hz: 1000.0
		direction:      .forward
		normalization:  .ortho
		nan_policy:     .reject
	}).validate()
	{
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	if _ := (FftConfig{
		len:            8
		sample_rate_hz: math.nan()
		direction:      .forward
		normalization:  .ortho
		nan_policy:     .reject
	}).validate()
	{
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_rate
		errors.destroy_error(err)
	}
	mut z := FftPlan{}
	assert !z.is_valid()
	assert z.len() == 0
	assert z.sample_rate_hz() == 0.0
	assert z.direction() == .unset
	assert z.normalization() == .unset
	if _ := z.bin_freq_hz(0) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	z.destroy()
}

fn test_fft_radix2_and_bluestein_roundtrip_and_bin_freq() {
	lengths := [1, 2, 3, 4, 5, 7, 8, 12, 15, 16]
	defer {
		unsafe { lengths.free() }
	}
	for n in lengths {
		mut fwd := new_fft_plan(FftConfig{
			len:            n
			sample_rate_hz: 1600.0
			direction:      .forward
			normalization:  .ortho
			nan_policy:     .reject
		}) or {
			errors.destroy_error(err)
			assert false
			return
		}
		mut inv := new_fft_plan(FftConfig{
			len:            n
			sample_rate_hz: 1600.0
			direction:      .inverse
			normalization:  .ortho
			nan_policy:     .reject
		}) or {
			fwd.destroy()
			errors.destroy_error(err)
			assert false
			return
		}
		mut x := []Complex{len: n}
		mut spec := []Complex{len: n}
		mut rec := []Complex{len: n}
		for i := 0; i < n; i++ {
			x[i] = complex(f64(i + 1) * 0.5 - 1.25, f64((i * 3) % 5) - 2.0)
		}
		fwd.transform_into(x, mut spec, .forbid_overlap) or {
			assert false
		}
		inv.transform_into(spec, mut rec, .forbid_overlap) or {
			assert false
		}
		mut e_in := 0.0
		mut e_out := 0.0
		for i := 0; i < n; i++ {
			assert math.abs(rec[i].re - x[i].re) < 1e-10
			assert math.abs(rec[i].im - x[i].im) < 1e-10
			e_in += x[i].abs_sq()
			e_out += spec[i].abs_sq()
		}
		assert math.abs(e_in - e_out) < 1e-10
		unsafe {
			x.free()
			spec.free()
			rec.free()
		}
		fwd.destroy()
		inv.destroy()
	}

	// bin_freq_hz edge cases: N=1, odd N=5, even N=8, max_f64 sample rate
	mut p1 := new_fft_plan(FftConfig{
		len:            1
		sample_rate_hz: 1000.0
		direction:      .forward
		normalization:  .unscaled
		nan_policy:     .reject
	}) or {
		assert false
		return
	}
	assert p1.bin_freq_hz(0) or { -1.0 } == 0.0
	if _ := p1.bin_freq_hz(1) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_length
		errors.destroy_error(err)
	}
	p1.destroy()

	mut p8 := new_fft_plan(FftConfig{
		len:            8
		sample_rate_hz: math.max_f64
		direction:      .forward
		normalization:  .unscaled
		nan_policy:     .reject
	}) or {
		assert false
		return
	}
	nyq := p8.bin_freq_hz(4) or { 0.0 }
	assert math.is_finite(nyq)
	assert nyq < 0.0
	p8.destroy()
}

fn test_fft_overlap_real_and_tensor_contracts() {
	mut fwd := new_fft_plan(FftConfig{
		len:            4
		sample_rate_hz: 1000.0
		direction:      .forward
		normalization:  .unscaled
		nan_policy:     .reject
	}) or {
		assert false
		return
	}
	defer {
		fwd.destroy()
	}
	mut buf := [complex(1.0, 0.0), complex(2.0, 0.0), complex(3.0, 0.0), complex(4.0, 0.0)]
	defer {
		unsafe { buf.free() }
	}
	if _ := fwd.transform_into(buf, mut buf, .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	assert buf[0].re == 1.0 && buf[3].re == 4.0

	// Allow overlap in-place
	fwd.transform_into(buf, mut buf, .allow_overlap) or {
		assert false
	}
	assert math.abs(buf[0].re - 10.0) < 1e-12

	// Real and tensor FFT reject .inverse
	mut inv := new_fft_plan(FftConfig{
		len:            4
		sample_rate_hz: 1000.0
		direction:      .inverse
		normalization:  .backward
		nan_policy:     .reject
	}) or {
		assert false
		return
	}
	defer {
		inv.destroy()
	}
	r_in := [1.0, 0.0, 0.0, 0.0]
	defer {
		unsafe { r_in.free() }
	}
	mut c_out := []Complex{len: 4}
	defer {
		unsafe { c_out.free() }
	}
	if _ := inv.transform_real_into(r_in, mut c_out) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	mut tv := tensor.from_slice[f64](r_in, tensor.shape_1d(4) or {
		assert false
		return
	}, .row_major) or {
		assert false
		return
	}
	defer {
		tv.destroy()
	}
	fwd.transform_tensor_into(tv.as_view() or {
		assert false
		return
	}, mut c_out) or {
		assert false
	}
	assert math.abs(c_out[0].re - 1.0) < 1e-12
	if _ := fwd.transform_tensor_into(tensor.TensorView[f64]{}, mut c_out) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
}

fn test_window_and_lowpass_fir_design() {
	mut w1 := new_window(.hann, .symmetric, 1) or {
		assert false
		return
	}
	defer {
		w1.destroy()
	}
	assert w1.at(0) or { 0.0 } == 1.0
	assert w1.coherent_gain() == 1.0

	mut w2 := hann(2, .symmetric) or {
		assert false
		return
	}
	defer {
		w2.destroy()
	}
	assert w2.at(0) or { 1.0 } == 0.0
	assert w2.at(1) or { 1.0 } == 0.0
	assert w2.enbw() == none

	mut taps := [7.0, 8.0]
	defer {
		unsafe { taps.free() }
	}
	if _ := design_lowpass_fir_into(1000.0, 200.0, mut taps, .hann) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_length
		errors.destroy_error(err)
	}
	assert taps[0] == 7.0 && taps[1] == 8.0

	// Shifted overlap under .allow_overlap
	mut w4 := new_window(.rectangular, .symmetric, 4) or {
		assert false
		return
	}
	defer {
		w4.destroy()
	}
	mut arr := [1.0, 2.0, 3.0, 4.0, 5.0]
	defer {
		unsafe { arr.free() }
	}
	if _ := w4.apply_into(arr[0..4], mut arr[1..5], .forbid_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	w4.apply_into(arr[0..4], mut arr[1..5], .allow_overlap, .reject) or {
		assert false
	}
	assert arr[1] == 1.0 && arr[2] == 2.0 && arr[3] == 3.0 && arr[4] == 4.0
}

fn test_fir_and_iir_filters() {
	// FirConfig & FirFilter shifted overlap + error atomicity
	taps := [0.5, 0.25, 0.25]
	defer {
		unsafe { taps.free() }
	}
	mut fir := new_fir_filter(FirConfig{
		sample_rate_hz: 1000.0
		taps:           taps
		nan_policy:     .reject
	}) or {
		assert false
		return
	}
	defer {
		fir.destroy()
	}
	assert fir.order() == 2
	assert fir.group_delay_samples() == 1.0

	mut buf := [2.0, 4.0, 0.0, 0.0, 99.0]
	defer {
		unsafe { buf.free() }
	}
	fir.process_into(buf[0..4], mut buf[1..5], .allow_overlap) or {
		assert false
	}
	assert math.abs(buf[1] - 1.0) < 1e-12
	assert math.abs(buf[2] - 2.5) < 1e-12
	assert math.abs(buf[3] - 1.5) < 1e-12
	assert math.abs(buf[4] - 1.0) < 1e-12

	bad_in := [1.0, math.nan()]
	defer {
		unsafe { bad_in.free() }
	}
	mut dst_err := [5.0, 6.0]
	defer {
		unsafe { dst_err.free() }
	}
	if _ := fir.process_into(bad_in, mut dst_err, .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert dst_err[0] == 5.0 && dst_err[1] == 6.0

	// IirConfig Schur-Cohn stability checks
	b := [1.0]
	defer {
		unsafe { b.free() }
	}
	a_const := [2.0]
	defer {
		unsafe { a_const.free() }
	}
	(IirConfig{
		sample_rate_hz:   1000.0
		b:                b
		a:                a_const
		stability_margin: 0.25
		nan_policy:       .reject
	}).validate() or {
		assert false
	}
	a_stable := [1.0, -0.5]
	defer {
		unsafe { a_stable.free() }
	}
	(IirConfig{
		sample_rate_hz:   1000.0
		b:                b
		a:                a_stable
		stability_margin: 0.25
		nan_policy:       .reject
	}).validate() or {
		assert false
	}
	a_margin := [1.0, -0.75]
	defer {
		unsafe { a_margin.free() }
	}
	if _ := (IirConfig{
		sample_rate_hz:   1000.0
		b:                b
		a:                a_margin
		stability_margin: 0.25
		nan_policy:       .reject
	}).validate()
	{
		assert false
	} else {
		assert errors.code_of(err) == err_unstable_filter
		errors.destroy_error(err)
	}
	a_zero := [0.0, -0.5]
	defer {
		unsafe { a_zero.free() }
	}
	if _ := new_iir_filter(IirConfig{
		sample_rate_hz:   1000.0
		b:                b
		a:                a_zero
		stability_margin: 0.25
		nan_policy:       .reject
	})
	{
		assert false
	} else {
		assert errors.code_of(err) == err_unstable_filter
		errors.destroy_error(err)
	}
	// 2nd-order filter with poles at 0.5 +/- 0.5i (|p| = sqrt(0.5) ~ 0.7071 < 0.8)
	// (z - (0.5+0.5i))(z - (0.5-0.5i)) = z^2 - z + 0.5
	a_2nd := [1.0, -1.0, 0.5]
	defer {
		unsafe { a_2nd.free() }
	}
	mut iir := new_iir_filter(IirConfig{
		sample_rate_hz:   1000.0
		b:                b
		a:                a_2nd
		stability_margin: 0.2
		nan_policy:       .reject
	}) or {
		assert false
		return
	}
	defer {
		iir.destroy()
	}
	assert iir.order() == 2
	assert math.abs((iir.process_sample(1.0) or { 0.0 }) - 1.0) < 1e-12
	assert math.abs((iir.process_sample(0.0) or { 0.0 }) - 1.0) < 1e-12
	assert math.abs((iir.process_sample(0.0) or { 0.0 }) - 0.5) < 1e-12

	// IirFilter.process_into: shifted overlap under .allow_overlap and denial under .forbid_overlap.
	a_1st := [1.0, -0.5]
	defer {
		unsafe { a_1st.free() }
	}
	mut iir_ref := new_iir_filter(IirConfig{
		sample_rate_hz:   1000.0
		b:                b
		a:                a_1st
		stability_margin: 0.25
		nan_policy:       .reject
	}) or { panic(err) }
	mut iir_ov := new_iir_filter(IirConfig{
		sample_rate_hz:   1000.0
		b:                b
		a:                a_1st
		stability_margin: 0.25
		nan_policy:       .reject
	}) or { panic(err) }
	defer {
		iir_ref.destroy()
		iir_ov.destroy()
	}
	iir_src := [1.0, 2.0, 3.0, 4.0]
	mut iir_exp := []f64{len: 4}
	defer {
		unsafe {
			iir_src.free()
			iir_exp.free()
		}
	}
	iir_ref.process_into(iir_src, mut iir_exp, .forbid_overlap) or { panic(err) }
	mut iir_buf := [1.0, 2.0, 3.0, 4.0, 0.0]
	defer {
		unsafe { iir_buf.free() }
	}
	if _ := iir_ov.process_into(iir_buf[0..4], mut iir_buf[1..5], .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	assert iir_buf[1] == 2.0 && iir_buf[4] == 0.0
	iir_ov.process_into(iir_buf[0..4], mut iir_buf[1..5], .allow_overlap) or { panic(err) }
	for i := 0; i < 4; i++ {
		assert math.abs(iir_buf[i + 1] - iir_exp[i]) <= 1e-12
	}
}

fn test_resampler_contracts_and_atomicity() {
	mut r := new_resampler(ResamplerConfig{
		in_rate_hz:     1000.0
		up:             6
		down:           4
		taps_per_phase: 16
		window_kind:    .blackman
		nan_policy:     .reject
	}) or {
		assert false
		return
	}
	defer {
		r.destroy()
	}
	assert r.up() == 3
	assert r.down() == 2
	assert math.abs(r.out_rate_hz() - 1500.0) < 1e-12

	inp := [1.0, 2.0, 3.0, 4.0]
	defer {
		unsafe { inp.free() }
	}
	needed := r.max_output_len(inp.len) or { -1 }
	assert needed == 6
	mut short_dst := [9.0, 9.0, 9.0]
	defer {
		unsafe { short_dst.free() }
	}
	if _ := r.push_into(inp, mut short_dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_length_mismatch
		errors.destroy_error(err)
	}
	assert short_dst[0] == 9.0 && short_dst[2] == 9.0

	mut ov_buf := [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
	defer {
		unsafe { ov_buf.free() }
	}
	if _ := r.push_into(ov_buf[0..4], mut ov_buf) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
}

fn test_signal_numerical_edge_regressions() ! {
	// 1. IIR stability gate rejects unit pole with tiny margin (margin underflow) AND boundary root at r = 0.5.
	k := 1.0 - 3.0 / math.ldexp(1.0, 28)
	b_unit := [1.0]
	a_unit := [1.0, -(1.0 + k), k]
	a_half := [1.0, -0.5 * (1.0 + k), 0.25 * k]
	defer {
		unsafe {
			b_unit.free()
			a_unit.free()
			a_half.free()
		}
	}
	if _ := (IirConfig{
		sample_rate_hz:   1000.0
		b:                b_unit
		a:                a_unit
		stability_margin: 1e-20
		nan_policy:       .reject
	}).validate()
	{
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := (IirConfig{
		sample_rate_hz:   1000.0
		b:                b_unit
		a:                a_half
		stability_margin: 0.5
		nan_policy:       .reject
	}).validate()
	{
		assert false
	} else {
		assert errors.code_of(err) == err_unstable_filter
		errors.destroy_error(err)
	}

	// 2. Normalized inverse FFT on [1e308, 1e308] yields representable [1e308, 0] without butterfly overflow.
	mut plan := new_fft_plan(FftConfig{
		len:            2
		sample_rate_hz: 1000.0
		direction:      .inverse
		normalization:  .backward
		nan_policy:     .reject
	})!
	defer {
		plan.destroy()
	}
	big_in := [complex(1e308, 0.0), complex(1e308, 0.0)]
	mut big_out := []Complex{len: 2}
	defer {
		unsafe {
			big_in.free()
			big_out.free()
		}
	}
	plan.transform_into(big_in, mut big_out, .forbid_overlap)!
	assert math.abs(big_out[0].re - 1e308) <= 1e296 && math.abs(big_out[1].re) <= 1e296

	// 3. Resampler max_output_len(max_int) at 3/7 fits without spurious intermediate overflow.
	mut r_37 := new_resampler(ResamplerConfig{
		in_rate_hz:     1000.0
		up:             3
		down:           7
		taps_per_phase: 8
		window_kind:    .blackman
		nan_policy:     .reject
	})!
	defer {
		r_37.destroy()
	}
	out_max := r_37.max_output_len(max_int)!
	assert out_max > 0 && out_max < max_int
}

fn check_mixed_radix_aliasing_and_atomicity(n int) ! {
	mut fwd := new_fft_plan(FftConfig{
		len:            n
		sample_rate_hz: 48000.0
		direction:      .forward
		normalization:  .ortho
		nan_policy:     .reject
	})!
	defer {
		fwd.destroy()
	}
	assert fwd.has_mixed_radix && !fwd.has_bluestein && !fwd.is_pow2

	mut src := []Complex{len: n}
	mut ref_out := []Complex{len: n}
	mut buf := []Complex{len: n + 2}
	defer {
		unsafe {
			src.free()
			ref_out.free()
			buf.free()
		}
	}
	for i := 0; i < n; i++ {
		src[i] = complex(f64(i + 1) * 0.25 - 1.5, f64((i * 5) % 7) - 3.0)
	}
	fwd.transform_into(src, mut ref_out, .forbid_overlap)!

	// 1. Exact in-place: forbidden under .forbid_overlap (atomic), allowed under .allow_overlap.
	for i := 0; i < n; i++ {
		buf[i] = src[i]
	}
	if _ := fwd.transform_into(buf[0..n], mut buf[0..n], .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	for i := 0; i < n; i++ {
		assert buf[i].re == src[i].re && buf[i].im == src[i].im
	}
	fwd.transform_into(buf[0..n], mut buf[0..n], .allow_overlap)!
	for i := 0; i < n; i++ {
		assert math.abs(buf[i].re - ref_out[i].re) <= 1e-13
		assert math.abs(buf[i].im - ref_out[i].im) <= 1e-13
	}

	// 2. Forward shifted overlap: buf[0..n] -> buf[1..n+1]
	for i := 0; i < n; i++ {
		buf[i] = src[i]
	}
	buf[n] = complex(99.0, -99.0)
	if _ := fwd.transform_into(buf[0..n], mut buf[1..n + 1], .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	assert buf[n].re == 99.0 && buf[n].im == -99.0
	fwd.transform_into(buf[0..n], mut buf[1..n + 1], .allow_overlap)!
	for i := 0; i < n; i++ {
		assert math.abs(buf[i + 1].re - ref_out[i].re) <= 1e-13
		assert math.abs(buf[i + 1].im - ref_out[i].im) <= 1e-13
	}

	// 3. Backward shifted overlap: buf[1..n+1] -> buf[0..n] (forbid + allow).
	buf[0] = complex(-77.0, 77.0)
	for i := 0; i < n; i++ {
		buf[i + 1] = src[i]
	}
	if _ := fwd.transform_into(buf[1..n + 1], mut buf[0..n], .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	assert buf[0].re == -77.0 && buf[0].im == 77.0
	fwd.transform_into(buf[1..n + 1], mut buf[0..n], .allow_overlap)!
	for i := 0; i < n; i++ {
		assert math.abs(buf[i].re - ref_out[i].re) <= 1e-13
		assert math.abs(buf[i].im - ref_out[i].im) <= 1e-13
	}

	// 4. NaN/Inf rejection leaves dst untouched, and subsequent valid call succeeds cleanly.
	mut bad_in := []Complex{len: n}
	mut dst_guard := []Complex{len: n}
	defer {
		unsafe {
			bad_in.free()
			dst_guard.free()
		}
	}
	for i := 0; i < n; i++ {
		bad_in[i] = src[i]
		dst_guard[i] = complex(42.0 + f64(i), -13.0)
	}
	bad_in[n - 1] = complex(math.nan(), 0.0)
	if _ := fwd.transform_into(bad_in, mut dst_guard, .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	for i := 0; i < n; i++ {
		assert dst_guard[i].re == 42.0 + f64(i) && dst_guard[i].im == -13.0
	}
	bad_in[n - 1] = complex(0.0, math.inf(1))
	if _ := fwd.transform_into(bad_in, mut dst_guard, .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	for i := 0; i < n; i++ {
		assert dst_guard[i].re == 42.0 + f64(i) && dst_guard[i].im == -13.0
	}
	// Plan reuse after rejected calls produces exact reference output.
	fwd.transform_into(src, mut dst_guard, .forbid_overlap)!
	for i := 0; i < n; i++ {
		assert math.abs(dst_guard[i].re - ref_out[i].re) <= 1e-13
		assert math.abs(dst_guard[i].im - ref_out[i].im) <= 1e-13
	}

	// 5. Real and tensor FFT agree with complex transform_into and reject NaN atomically.
	mut r_in := []f64{len: n}
	mut c_from_real := []Complex{len: n}
	mut out_real := []Complex{len: n}
	mut out_complex := []Complex{len: n}
	mut out_tensor := []Complex{len: n}
	defer {
		unsafe {
			r_in.free()
			c_from_real.free()
			out_real.free()
			out_complex.free()
			out_tensor.free()
		}
	}
	for i := 0; i < n; i++ {
		r_in[i] = src[i].re
		c_from_real[i] = complex(r_in[i], 0.0)
	}
	fwd.transform_into(c_from_real, mut out_complex, .forbid_overlap)!
	fwd.transform_real_into(r_in, mut out_real)!
	mut tv := tensor.from_slice[f64](r_in, tensor.shape_1d(i64(n))!, .row_major)!
	defer {
		tv.destroy()
	}
	fwd.transform_tensor_into(tv.as_view()!, mut out_tensor)!
	for i := 0; i < n; i++ {
		assert math.abs(out_real[i].re - out_complex[i].re) <= 1e-13
		assert math.abs(out_real[i].im - out_complex[i].im) <= 1e-13
		assert math.abs(out_tensor[i].re - out_complex[i].re) <= 1e-13
		assert math.abs(out_tensor[i].im - out_complex[i].im) <= 1e-13
	}
	// Conjugate symmetry for real input: X[N - k] == conj(X[k]).
	for k := 1; k < n; k++ {
		assert math.abs(out_real[n - k].re - out_real[k].re) <= 1e-11
		assert math.abs(out_real[n - k].im + out_real[k].im) <= 1e-11
	}

	// 6. Strided (step=2) and negative-stride (flipped) 1D TensorView parity.
	mut strided_backing := []f64{len: n * 2}
	mut flipped_ref := []f64{len: n}
	mut out_strided := []Complex{len: n}
	mut out_flipped := []Complex{len: n}
	mut out_flipped_ref := []Complex{len: n}
	defer {
		unsafe {
			strided_backing.free()
			flipped_ref.free()
			out_strided.free()
			out_flipped.free()
			out_flipped_ref.free()
		}
	}
	for i := 0; i < n; i++ {
		strided_backing[2 * i] = r_in[i]
		strided_backing[2 * i + 1] = -999.0
		flipped_ref[i] = r_in[n - 1 - i]
	}
	mut tv2 := tensor.from_slice[f64](strided_backing, tensor.shape_1d(i64(n * 2))!, .row_major)!
	defer {
		tv2.destroy()
	}
	strided_v := tv2.as_view()!.slice_axis(0, 0, i64(n * 2), 2)!
	fwd.transform_tensor_into(strided_v, mut out_strided)!
	flipped_v := tv.as_view()!.flip_axis(0)!
	fwd.transform_tensor_into(flipped_v, mut out_flipped)!
	fwd.transform_real_into(flipped_ref, mut out_flipped_ref)!
	for i := 0; i < n; i++ {
		assert math.abs(out_strided[i].re - out_real[i].re) <= 1e-13
		assert math.abs(out_strided[i].im - out_real[i].im) <= 1e-13
		assert math.abs(out_flipped[i].re - out_flipped_ref[i].re) <= 1e-13
		assert math.abs(out_flipped[i].im - out_flipped_ref[i].im) <= 1e-13
	}

	// 7. Late-sample NaN/Inf rejection atomicity on transform_real_into & transform_tensor_into,
	//    plus genuine output overflow atomicity, followed by clean reuse.
	mut bad_real := []f64{len: n}
	defer {
		unsafe { bad_real.free() }
	}
	for i := 0; i < n; i++ {
		bad_real[i] = r_in[i]
		dst_guard[i] = complex(17.0 + f64(i), -31.0)
	}
	bad_real[n - 1] = math.nan()
	if _ := fwd.transform_real_into(bad_real, mut dst_guard) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	for i := 0; i < n; i++ {
		assert dst_guard[i].re == 17.0 + f64(i) && dst_guard[i].im == -31.0
	}
	mut bad_tv := tensor.from_slice[f64](bad_real, tensor.shape_1d(i64(n))!, .row_major)!
	defer {
		bad_tv.destroy()
	}
	if _ := fwd.transform_tensor_into(bad_tv.as_view()!, mut dst_guard) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	for i := 0; i < n; i++ {
		assert dst_guard[i].re == 17.0 + f64(i) && dst_guard[i].im == -31.0
	}
	// Output overflow on real & tensor inputs under .unscaled + .reject preserves dst atomically.
	mut fwd_un := new_fft_plan(FftConfig{
		len:            n
		sample_rate_hz: 48000.0
		direction:      .forward
		normalization:  .unscaled
		nan_policy:     .reject
	})!
	defer {
		fwd_un.destroy()
	}
	mut huge_real := []f64{len: n, init: 1e308}
	defer {
		unsafe { huge_real.free() }
	}
	if _ := fwd_un.transform_real_into(huge_real, mut dst_guard) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	for i := 0; i < n; i++ {
		assert dst_guard[i].re == 17.0 + f64(i) && dst_guard[i].im == -31.0
	}
	mut huge_tv := tensor.from_slice[f64](huge_real, tensor.shape_1d(i64(n))!, .row_major)!
	defer {
		huge_tv.destroy()
	}
	if _ := fwd_un.transform_tensor_into(huge_tv.as_view()!, mut dst_guard) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	for i := 0; i < n; i++ {
		assert dst_guard[i].re == 17.0 + f64(i) && dst_guard[i].im == -31.0
	}
	// Reuse after rejected real/tensor calls succeeds.
	fwd.transform_real_into(r_in, mut dst_guard)!
	for i := 0; i < n; i++ {
		assert math.abs(dst_guard[i].re - out_real[i].re) <= 1e-13
		assert math.abs(dst_guard[i].im - out_real[i].im) <= 1e-13
	}
}

fn check_mixed_radix_extreme_prescale(n int) ! {
	// Normalized inverse FFT on constant [1e308, ..., 1e308] yields [1e308, 0, ..., 0] without overflow.
	mut inv_bw := new_fft_plan(FftConfig{
		len:            n
		sample_rate_hz: 1000.0
		direction:      .inverse
		normalization:  .backward
		nan_policy:     .reject
	})!
	defer {
		inv_bw.destroy()
	}
	mut big_in := []Complex{len: n}
	mut big_out := []Complex{len: n}
	defer {
		unsafe {
			big_in.free()
			big_out.free()
		}
	}
	for i := 0; i < n; i++ {
		big_in[i] = complex(1e308, 0.0)
		big_out[i] = complex(7.0, -7.0)
	}
	inv_bw.transform_into(big_in, mut big_out, .forbid_overlap)!
	assert math.abs(big_out[0].re - 1e308) <= 1e296 && math.abs(big_out[0].im) <= 1e296
	for k := 1; k < n; k++ {
		assert math.abs(big_out[k].re) <= 1e296 && math.abs(big_out[k].im) <= 1e296
	}

	// Unscaled FFT on [1e308, ..., 1e308] truly overflows -> rejected atomically under .reject.
	mut fwd_unscaled := new_fft_plan(FftConfig{
		len:            n
		sample_rate_hz: 1000.0
		direction:      .forward
		normalization:  .unscaled
		nan_policy:     .reject
	})!
	defer {
		fwd_unscaled.destroy()
	}
	for i := 0; i < n; i++ {
		big_out[i] = complex(5.0, -5.0)
	}
	if _ := fwd_unscaled.transform_into(big_in, mut big_out, .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	for i := 0; i < n; i++ {
		assert big_out[i].re == 5.0 && big_out[i].im == -5.0
	}
	// Plan remains usable after overflow error.
	mut small_in := []Complex{len: n}
	defer {
		unsafe { small_in.free() }
	}
	for i := 0; i < n; i++ {
		small_in[i] = complex(1.0, 0.0)
	}
	fwd_unscaled.transform_into(small_in, mut big_out, .forbid_overlap)!
	assert math.abs(big_out[0].re - f64(n)) <= 1e-11
	for k := 1; k < n; k++ {
		assert math.abs(big_out[k].re) <= 1e-11 && math.abs(big_out[k].im) <= 1e-11
	}
}

fn test_fft_mixed_radix_dispatch_aliasing_prescale_and_propagate() ! {
	// Verify dispatch classification: pow2 vs 5-smooth mixed-radix vs Bluestein fallback.
	pow2_lens := [1, 2, 4, 8, 1024]
	smooth_lens := [3, 5, 6, 9, 10, 12, 15, 20, 24, 25, 30, 45, 60, 80, 100, 480, 960, 1200]
	bluestein_lens := [7, 11, 13, 14, 17, 21, 22, 26, 28, 35, 77, 997]
	defer {
		unsafe {
			pow2_lens.free()
			smooth_lens.free()
			bluestein_lens.free()
		}
	}
	for n in pow2_lens {
		mut p := new_fft_plan(FftConfig{
			len:            n
			sample_rate_hz: 1000.0
			direction:      .forward
			normalization:  .ortho
			nan_policy:     .reject
		})!
		assert p.is_pow2 && !p.has_mixed_radix && !p.has_bluestein
		p.destroy()
		p.destroy()
	}
	for n in smooth_lens {
		mut p := new_fft_plan(FftConfig{
			len:            n
			sample_rate_hz: 1000.0
			direction:      .forward
			normalization:  .ortho
			nan_policy:     .reject
		})!
		assert !p.is_pow2 && p.has_mixed_radix && !p.has_bluestein
		p.destroy()
		p.destroy()
		assert !p.is_valid()
	}
	for n in bluestein_lens {
		mut p := new_fft_plan(FftConfig{
			len:            n
			sample_rate_hz: 1000.0
			direction:      .forward
			normalization:  .ortho
			nan_policy:     .reject
		})!
		assert !p.is_pow2 && !p.has_mixed_radix && p.has_bluestein
		p.destroy()
	}

	// Aliasing, error atomicity, reuse, real/tensor parity on odd-stage (3, 5, 24, 45, 60, 480)
	// and even-stage (6, 12, 15, 20, 25, 30, 100) 5-smooth lengths (including terminal radix-4).
	alias_lens := [3, 5, 6, 12, 15, 20, 24, 25, 30, 45, 60, 100, 480]
	defer {
		unsafe { alias_lens.free() }
	}
	for n in alias_lens {
		check_mixed_radix_aliasing_and_atomicity(n)!
	}

	// Extreme input pre-scaling + overflow error atomicity on odd and even stage counts.
	prescale_lens := [3, 5, 6, 12, 15, 20, 60]
	defer {
		unsafe { prescale_lens.free() }
	}
	for n in prescale_lens {
		check_mixed_radix_extreme_prescale(n)!
	}

	// Extreme magnitude edge regressions (exact binary-exponent pre-scaling):
	// (a) Unscaled N=3 [1e308, -1e308, 1e308] has representable output without intermediate overflow.
	unscaled_dirs := [FftDirection.forward, .inverse]
	unscaled_pols := [kernels.NanPolicy.reject, .propagate]
	defer {
		unsafe {
			unscaled_dirs.free()
			unscaled_pols.free()
		}
	}
	in3_extreme := [complex(1e308, 0.0), complex(-1e308, 0.0), complex(1e308, 0.0)]
	mut out3_extreme := []Complex{len: 3}
	defer {
		unsafe {
			in3_extreme.free()
			out3_extreme.free()
		}
	}
	for dir in unscaled_dirs {
		for pol in unscaled_pols {
			mut p3 := new_fft_plan(FftConfig{
				len:            3
				sample_rate_hz: 1000.0
				direction:      dir
				normalization:  .unscaled
				nan_policy:     pol
			})!
			p3.transform_into(in3_extreme, mut out3_extreme, .forbid_overlap)!
			exp_im := if dir == .forward { 1.7320508075688772e308 } else { -1.7320508075688772e308 }
			assert out3_extreme[0].is_finite() && out3_extreme[1].is_finite()
				&& out3_extreme[2].is_finite()
			assert math.abs(out3_extreme[0].re - 1e308) <= 1e295
			assert math.abs(out3_extreme[1].re - 1e308) <= 1e295
			assert math.abs(out3_extreme[1].im - exp_im) <= 1e295
			assert math.abs(out3_extreme[2].re - 1e308) <= 1e295
			assert math.abs(out3_extreme[2].im + exp_im) <= 1e295
			p3.destroy()
		}
	}

	// (b) Unscaled N=5 [0, 5e307, -5e307, -5e307, 5e307]: representable +/-1.118033988749895e308.
	in5_extreme := [complex(0.0, 0.0), complex(5e307, 0.0), complex(-5e307, 0.0), complex(-5e307, 0.0),
		complex(5e307, 0.0)]
	mut out5_extreme := []Complex{len: 5}
	defer {
		unsafe {
			in5_extreme.free()
			out5_extreme.free()
		}
	}
	for dir in unscaled_dirs {
		for pol in unscaled_pols {
			mut p5 := new_fft_plan(FftConfig{
				len:            5
				sample_rate_hz: 1000.0
				direction:      dir
				normalization:  .unscaled
				nan_policy:     pol
			})!
			p5.transform_into(in5_extreme, mut out5_extreme, .forbid_overlap)!
			for k := 0; k < 5; k++ {
				assert out5_extreme[k].is_finite()
			}
			assert math.abs(out5_extreme[0].re) <= 1e295
			assert math.abs(out5_extreme[1].re - 1.118033988749895e308) <= 1e295
			assert math.abs(out5_extreme[2].re + 1.118033988749895e308) <= 1e295
			assert math.abs(out5_extreme[3].re + 1.118033988749895e308) <= 1e295
			assert math.abs(out5_extreme[4].re - 1.118033988749895e308) <= 1e295
			p5.destroy()
		}
	}

	// (c) Near-max_f64 & exact max_f64 constant inverse .backward (N=5) without subnormal reciprocal overflow.
	near_max_vals := [1.7976931348623151e308, math.max_f64]
	defer {
		unsafe { near_max_vals.free() }
	}
	mut p5_inv := new_fft_plan(FftConfig{
		len:            5
		sample_rate_hz: 1000.0
		direction:      .inverse
		normalization:  .backward
		nan_policy:     .reject
	})!
	defer {
		p5_inv.destroy()
	}
	mut c5_in := []Complex{len: 5}
	defer {
		unsafe { c5_in.free() }
	}
	for xv in near_max_vals {
		for k := 0; k < 5; k++ {
			c5_in[k] = complex(xv, 0.0)
		}
		p5_inv.transform_into(c5_in, mut out5_extreme, .forbid_overlap)!
		assert out5_extreme[0].is_finite()
		assert math.abs(out5_extreme[0].re - xv) <= 1e295
		for k := 1; k < 5; k++ {
			assert math.abs(out5_extreme[k].re) <= 1e295 && math.abs(out5_extreme[k].im) <= 1e295
		}
	}

	// (d) Near-boundary .ortho constant at N=3 (1.0378986153331e308 * sqrt(3) < max_f64).
	mut p3_ortho := new_fft_plan(FftConfig{
		len:            3
		sample_rate_hz: 1000.0
		direction:      .forward
		normalization:  .ortho
		nan_policy:     .reject
	})!
	defer {
		p3_ortho.destroy()
	}
	x3_ortho := 1.0378986153331e308
	in3_ortho := [complex(x3_ortho, 0.0), complex(x3_ortho, 0.0), complex(x3_ortho, 0.0)]
	defer {
		unsafe { in3_ortho.free() }
	}
	p3_ortho.transform_into(in3_ortho, mut out3_extreme, .forbid_overlap)!
	assert out3_extreme[0].is_finite()
	assert math.abs(out3_extreme[0].re - x3_ortho * math.sqrt(3.0)) <= 1e295

	// (e) Independent small imaginary component preserved alongside 1e308 real part.
	mut p3_inv := new_fft_plan(FftConfig{
		len:            3
		sample_rate_hz: 1000.0
		direction:      .inverse
		normalization:  .backward
		nan_policy:     .reject
	})!
	defer {
		p3_inv.destroy()
	}
	in3_mixed := [complex(1e308, 1e-20), complex(0.0, 0.0), complex(0.0, 0.0)]
	defer {
		unsafe { in3_mixed.free() }
	}
	p3_inv.transform_into(in3_mixed, mut out3_extreme, .forbid_overlap)!
	exp_small_im := 1e-20 / 3.0
	for k := 0; k < 3; k++ {
		assert math.abs(out3_extreme[k].re - 1e308 / 3.0) <= 1e295
		assert math.abs(out3_extreme[k].im - exp_small_im) <= 1e-34
	}

	// .propagate policy lets NaN/Inf propagate through mixed-radix without returning an error.
	mut prop := new_fft_plan(FftConfig{
		len:            15
		sample_rate_hz: 1000.0
		direction:      .forward
		normalization:  .unscaled
		nan_policy:     .propagate
	})!
	defer {
		prop.destroy()
	}
	mut nan_in := []Complex{len: 15}
	mut nan_out := []Complex{len: 15}
	defer {
		unsafe {
			nan_in.free()
			nan_out.free()
		}
	}
	nan_in[0] = complex(1.0, 0.0)
	nan_in[7] = complex(math.nan(), 0.0)
	prop.transform_into(nan_in, mut nan_out, .forbid_overlap)!
	assert !nan_out[0].is_finite()
}
