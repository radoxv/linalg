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

fn test_law_fft_matches_direct_dft_oracle() {
	mut rng := random.seeded(random.seed_from_u64(0x516a_1101), .xoshiro256ss_v1) or {
		assert false
		return
	}
	lengths := [1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 17]
	defer {
		unsafe { lengths.free() }
	}
	for n in lengths {
		mut input := []Complex{len: n}
		mut got := []Complex{len: n}
		for i := 0; i < n; i++ {
			re := rng.uniform_f64(-2.0, 2.0) or { 0.0 }
			im := rng.uniform_f64(-2.0, 2.0) or { 0.0 }
			input[i] = complex(re, im)
		}
		mut plan := new_fft_plan(FftConfig{
			len:            n
			sample_rate_hz: 1000.0
			direction:      .forward
			normalization:  .ortho
			nan_policy:     .reject
		}) or {
			assert false
			return
		}
		plan.transform_into(input, mut got, .forbid_overlap) or {
			assert false
		}
		expected := direct_dft_oracle(input, false, 1.0 / math.sqrt(f64(n)))
		for k := 0; k < n; k++ {
			assert math.abs(got[k].re - expected[k].re) < 1e-10
			assert math.abs(got[k].im - expected[k].im) < 1e-10
		}
		unsafe {
			input.free()
			got.free()
			expected.free()
		}
		plan.destroy()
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
