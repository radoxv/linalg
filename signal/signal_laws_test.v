module signal

import kernels.random
import math

fn direct_dft_oracle(input []Complex, inverse bool, scale f64) []Complex {
	n := input.len
	mut out := []Complex{len: n}
	sign := if inverse { 1.0 } else { -1.0 }
	for k := 0; k < n; k++ {
		mut sum := Complex{}
		for m := 0; m < n; m++ {
			angle := sign * 2.0 * math.pi * f64(k * m) / f64(n)
			tw := complex(math.cos(angle), math.sin(angle))
			sum = sum.add(input[m].mul(tw))
		}
		out[k] = sum.scale(scale)
	}
	return out
}

fn is_5smooth_len(n int) bool {
	if n <= 0 {
		return false
	}
	mut rem := n
	for rem % 2 == 0 {
		rem /= 2
	}
	for rem % 3 == 0 {
		rem /= 3
	}
	for rem % 5 == 0 {
		rem /= 5
	}
	return rem == 1
}

fn check_fft_single_mode(input []Complex, mut got []Complex, norm FftNormalization, dir FftDirection, norm_x f64, log_factor f64) ! {
	n := input.len
	mut plan := new_fft_plan(FftConfig{
		len:            n
		sample_rate_hz: 1000.0
		direction:      dir
		normalization:  norm
		nan_policy:     .reject
	})!
	defer {
		plan.destroy()
	}
	plan.transform_into(input, mut got, .forbid_overlap)!
	scale := match norm {
		.unscaled { 1.0 }
		.backward {
			if dir == .inverse { 1.0 / f64(n) } else { 1.0 }
		}
		.ortho { 1.0 / math.sqrt(f64(n)) }
		.unset { 1.0 }
	}
	expected := direct_dft_oracle(input, dir == .inverse, scale)
	defer {
		unsafe { expected.free() }
	}
	tol := 1e-11 * (norm_x * scale * math.sqrt(f64(n)) * log_factor + 1.0)
	for k := 0; k < n; k++ {
		assert math.abs(got[k].re - expected[k].re) <= tol
		assert math.abs(got[k].im - expected[k].im) <= tol
	}
}

fn check_fft_roundtrip_mode(input []Complex, mut got []Complex, mut rec []Complex, norm FftNormalization, norm_x f64, log_factor f64) ! {
	n := input.len
	mut fwd := new_fft_plan(FftConfig{
		len:            n
		sample_rate_hz: 1000.0
		direction:      .forward
		normalization:  norm
		nan_policy:     .reject
	})!
	defer {
		fwd.destroy()
	}
	mut inv := new_fft_plan(FftConfig{
		len:            n
		sample_rate_hz: 1000.0
		direction:      .inverse
		normalization:  norm
		nan_policy:     .reject
	})!
	defer {
		inv.destroy()
	}
	fwd.transform_into(input, mut got, .forbid_overlap)!
	inv.transform_into(got, mut rec, .forbid_overlap)!
	rt_factor := if norm == .unscaled { f64(n) } else { 1.0 }
	tol := 1e-11 * (norm_x * rt_factor * log_factor + 1.0)
	for i := 0; i < n; i++ {
		assert math.abs(rec[i].re - rt_factor * input[i].re) <= tol
		assert math.abs(rec[i].im - rt_factor * input[i].im) <= tol
	}
}

fn check_fft_direct_dft_all_modes(n int, mut rng random.Rng) ! {
	mut input := []Complex{len: n}
	mut got := []Complex{len: n}
	mut rec := []Complex{len: n}
	defer {
		unsafe {
			input.free()
			got.free()
			rec.free()
		}
	}
	mut norm_sq := 0.0
	for i := 0; i < n; i++ {
		re := rng.uniform_f64(-2.0, 2.0) or { 0.0 }
		im := rng.uniform_f64(-2.0, 2.0) or { 0.0 }
		input[i] = complex(re, im)
		norm_sq += input[i].abs_sq()
	}
	norm_x := math.sqrt(norm_sq)
	log_factor := 1.0 + math.log2(f64(if n > 1 { n } else { 2 }))
	norms := [FftNormalization.unscaled, .backward, .ortho]
	dirs := [FftDirection.forward, .inverse]
	defer {
		unsafe {
			norms.free()
			dirs.free()
		}
	}
	for norm in norms {
		for dir in dirs {
			check_fft_single_mode(input, mut got, norm, dir, norm_x, log_factor)!
		}
	}
	// Explicitly verify .unscaled roundtrip = N * x (NOT x!), .backward = x, .ortho = x.
	for norm in norms {
		check_fft_roundtrip_mode(input, mut got, mut rec, norm, norm_x, log_factor)!
	}
}

fn test_law_fft_mixed_radix_and_bluestein_direct_dft_oracle() ! {
	mut rng := random.seeded(random.seed_from_u64(0x516a_3401), .xoshiro256ss_v1)!
	// Every 5-smooth length in 1..=360 (all 58, including pow2 and terminal radix-4 such as 20, 80, 100, 320).
	mut smooth_count := 0
	for n := 1; n <= 360; n++ {
		if is_5smooth_len(n) {
			smooth_count++
			check_fft_direct_dft_all_modes(n, mut rng)!
		}
	}
	assert smooth_count == 58
	// Non-5-smooth primes and composites exercising Bluestein fallback.
	non_smooth := [7, 11, 13, 14, 17, 21, 22, 26, 28, 35, 77]
	defer {
		unsafe { non_smooth.free() }
	}
	for n in non_smooth {
		check_fft_direct_dft_all_modes(n, mut rng)!
	}
}

fn check_fft_large_laws(n int, mut rng random.Rng) ! {
	mut x := []Complex{len: n}
	mut y := []Complex{len: n}
	mut comb := []Complex{len: n}
	mut fx := []Complex{len: n}
	mut fy := []Complex{len: n}
	mut fc := []Complex{len: n}
	mut rec := []Complex{len: n}
	defer {
		unsafe {
			x.free()
			y.free()
			comb.free()
			fx.free()
			fy.free()
			fc.free()
			rec.free()
		}
	}
	a_s := 1.35
	b_s := -0.725
	mut e_x := 0.0
	for i := 0; i < n; i++ {
		xr := rng.uniform_f64(-1.0, 1.0) or { 0.0 }
		xi := rng.uniform_f64(-1.0, 1.0) or { 0.0 }
		yr := rng.uniform_f64(-1.0, 1.0) or { 0.0 }
		yi := rng.uniform_f64(-1.0, 1.0) or { 0.0 }
		x[i] = complex(xr, xi)
		y[i] = complex(yr, yi)
		comb[i] = complex(a_s * xr + b_s * yr, a_s * xi + b_s * yi)
		e_x += x[i].abs_sq()
	}
	mut fwd_ortho := new_fft_plan(FftConfig{
		len:            n
		sample_rate_hz: 48000.0
		direction:      .forward
		normalization:  .ortho
		nan_policy:     .reject
	})!
	defer {
		fwd_ortho.destroy()
	}
	mut inv_ortho := new_fft_plan(FftConfig{
		len:            n
		sample_rate_hz: 48000.0
		direction:      .inverse
		normalization:  .ortho
		nan_policy:     .reject
	})!
	defer {
		inv_ortho.destroy()
	}
	fwd_ortho.transform_into(x, mut fx, .forbid_overlap)!
	fwd_ortho.transform_into(y, mut fy, .forbid_overlap)!
	fwd_ortho.transform_into(comb, mut fc, .forbid_overlap)!
	inv_ortho.transform_into(fx, mut rec, .forbid_overlap)!

	// 1. Parseval energy conservation under .ortho.
	mut e_fx := 0.0
	for k := 0; k < n; k++ {
		e_fx += fx[k].abs_sq()
	}
	assert math.abs(e_fx - e_x) <= 1e-10 * e_x

	// 2. Linearity: FFT(a*x + b*y) == a*FFT(x) + b*FFT(y).
	mut max_lin_err := 0.0
	for k := 0; k < n; k++ {
		er := math.abs(fc[k].re - (a_s * fx[k].re + b_s * fy[k].re))
		ei := math.abs(fc[k].im - (a_s * fx[k].im + b_s * fy[k].im))
		if er > max_lin_err {
			max_lin_err = er
		}
		if ei > max_lin_err {
			max_lin_err = ei
		}
	}
	assert max_lin_err <= 1e-10

	// 3. Roundtrip IFFT(FFT(x)) == x under .ortho.
	mut max_rt_err := 0.0
	for i := 0; i < n; i++ {
		er := math.abs(rec[i].re - x[i].re)
		ei := math.abs(rec[i].im - x[i].im)
		if er > max_rt_err {
			max_rt_err = er
		}
		if ei > max_rt_err {
			max_rt_err = ei
		}
	}
	assert max_rt_err <= 1e-10

	// 4. Single complex exponential tone exact peak under .unscaled + .backward roundtrip.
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
	mut inv_bw := new_fft_plan(FftConfig{
		len:            n
		sample_rate_hz: 48000.0
		direction:      .inverse
		normalization:  .backward
		nan_policy:     .reject
	})!
	defer {
		inv_bw.destroy()
	}
	k0 := (n / 3 + 7) % n
	for i := 0; i < n; i++ {
		angle := 2.0 * math.pi * f64((i * k0) % n) / f64(n)
		x[i] = complex(math.cos(angle), math.sin(angle))
	}
	fwd_un.transform_into(x, mut fx, .forbid_overlap)!
	inv_bw.transform_into(fx, mut rec, .forbid_overlap)!
	assert math.abs(fx[k0].re - f64(n)) <= 1e-9 * f64(n)
	assert math.abs(fx[k0].im) <= 1e-9 * f64(n)
	for k := 0; k < n; k++ {
		if k != k0 {
			assert math.abs(fx[k].re) <= 1e-9 * f64(n)
			assert math.abs(fx[k].im) <= 1e-9 * f64(n)
		}
		assert math.abs(rec[k].re - x[k].re) <= 1e-10
		assert math.abs(rec[k].im - x[k].im) <= 1e-10
	}
}

fn test_law_fft_large_5smooth_parseval_linearity_and_roundtrip() ! {
	mut rng := random.seeded(random.seed_from_u64(0x516a_3402), .xoshiro256ss_v1)!
	lengths := [480, 960, 1000, 1024, 1200, 1536, 2400, 4096, 4800, 9600, 15000, 997, 1400]
	defer {
		unsafe { lengths.free() }
	}
	for n in lengths {
		check_fft_large_laws(n, mut rng)!
	}
}

fn test_law_window_symmetry_and_periodic_prefix() {
	kinds := [WindowKind.rectangular, .hann, .hamming, .blackman, .bartlett]
	defer {
		unsafe { kinds.free() }
	}
	sizes := [2, 3, 4, 7, 8]
	defer {
		unsafe { sizes.free() }
	}
	for kind in kinds {
		for n in sizes {
			mut sym := []f64{len: n}
			window_into(mut sym, kind, .symmetric) or {
				assert false
			}
			for i := 0; i < n; i++ {
				assert math.abs(sym[i] - sym[n - 1 - i]) < 1e-13
			}
			mut per := []f64{len: n}
			mut sym_next := []f64{len: n + 1}
			window_into(mut per, kind, .periodic) or {
				assert false
			}
			window_into(mut sym_next, kind, .symmetric) or {
				assert false
			}
			for i := 0; i < n; i++ {
				assert math.abs(per[i] - sym_next[i]) < 1e-13
			}
			unsafe {
				sym.free()
				per.free()
				sym_next.free()
			}
		}
	}
}

fn test_law_fir_linearity_and_reset_idempotence() {
	mut rng := random.seeded(random.seed_from_u64(0x516a_2202), .xoshiro256ss_v1) or {
		assert false
		return
	}
	taps := [0.25, 0.5, -0.125, 0.375]
	defer {
		unsafe { taps.free() }
	}
	n := 16
	mut x := []f64{len: n}
	mut y := []f64{len: n}
	mut comb := []f64{len: n}
	a_s := 1.75
	b_s := -0.6
	for i := 0; i < n; i++ {
		x[i] = rng.uniform_f64(-1.0, 1.0) or { 0.0 }
		y[i] = rng.uniform_f64(-1.0, 1.0) or { 0.0 }
		comb[i] = a_s * x[i] + b_s * y[i]
	}
	mut fx := new_fir_filter(FirConfig{
		sample_rate_hz: 1000.0
		taps:           taps
		nan_policy:     .reject
	}) or {
		assert false
		return
	}
	mut fy := new_fir_filter(FirConfig{
		sample_rate_hz: 1000.0
		taps:           taps
		nan_policy:     .reject
	}) or {
		assert false
		return
	}
	mut fc := new_fir_filter(FirConfig{
		sample_rate_hz: 1000.0
		taps:           taps
		nan_policy:     .reject
	}) or {
		assert false
		return
	}
	mut ox := []f64{len: n}
	mut oy := []f64{len: n}
	mut oc := []f64{len: n}
	mut oc2 := []f64{len: n}
	fx.process_into(x, mut ox, .forbid_overlap) or { assert false }
	fy.process_into(y, mut oy, .forbid_overlap) or { assert false }
	fc.process_into(comb, mut oc, .forbid_overlap) or { assert false }
	for i := 0; i < n; i++ {
		assert math.abs(oc[i] - (a_s * ox[i] + b_s * oy[i])) < 1e-12
	}
	fc.reset()
	fc.process_into(comb, mut oc2, .forbid_overlap) or { assert false }
	for i := 0; i < n; i++ {
		assert oc[i] == oc2[i]
	}
	unsafe {
		x.free()
		y.free()
		comb.free()
		ox.free()
		oy.free()
		oc.free()
		oc2.free()
	}
	fx.destroy()
	fy.destroy()
	fc.destroy()
}

fn test_law_resampler_dc_antialias_and_chunk_invariance() {
	mut r_all := new_resampler(ResamplerConfig{
		in_rate_hz:     1000.0
		up:             2
		down:           3
		taps_per_phase: 24
		window_kind:    .blackman
		nan_policy:     .reject
	}) or {
		assert false
		return
	}
	mut r_split := new_resampler(ResamplerConfig{
		in_rate_hz:     1000.0
		up:             2
		down:           3
		taps_per_phase: 24
		window_kind:    .blackman
		nan_policy:     .reject
	}) or {
		assert false
		return
	}
	defer {
		r_all.destroy()
		r_split.destroy()
	}
	// Unit DC step
	mut dc_in := []f64{len: 64, init: 1.0}
	defer {
		unsafe { dc_in.free() }
	}
	n_out := r_all.max_output_len(dc_in.len) or { 0 }
	mut out_all := []f64{len: n_out}
	defer {
		unsafe { out_all.free() }
	}
	written_all := r_all.push_into(dc_in, mut out_all) or { -1 }
	assert written_all == n_out
	assert math.abs(out_all[written_all - 1] - 1.0) < 1e-9

	// Chunk invariance
	mut out_split := []f64{len: n_out}
	defer {
		unsafe { out_split.free() }
	}
	c1 := r_split.push_into(dc_in[0..25], mut out_split[0..n_out]) or { -1 }
	c2 := r_split.push_into(dc_in[25..64], mut out_split[c1..n_out]) or { -1 }
	assert c1 + c2 == written_all
	for i := 0; i < written_all; i++ {
		assert math.abs(out_all[i] - out_split[i]) < 1e-13
	}

	// Anti-aliasing: tone at 450 Hz (> output Nyquist 1000*(2/3)/2 = 333.3 Hz) is attenuated
	r_all.reset()
	mut tone := []f64{len: 120}
	defer {
		unsafe { tone.free() }
	}
	for i := 0; i < tone.len; i++ {
		tone[i] = math.sin(2.0 * math.pi * 450.0 * f64(i) / 1000.0)
	}
	t_need := r_all.max_output_len(tone.len) or { panic(err) }
	assert t_need > 0
	mut t_out := []f64{len: t_need}
	defer {
		unsafe { t_out.free() }
	}
	t_w := r_all.push_into(tone, mut t_out) or { panic(err) }
	assert t_w == t_need
	mut max_amp := 0.0
	for i := t_w / 2; i < t_w; i++ {
		if math.abs(t_out[i]) > max_amp {
			max_amp = math.abs(t_out[i])
		}
	}
	assert max_amp < 0.05
}
