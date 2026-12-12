module signal

import base.errors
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
