module main

import base.errors
import drift_v
import linalg.signal
import math
import x.json2

fn decode_f64_list_sig(any_val json2.Any) ![]f64 {
	arr := any_val as []json2.Any
	mut out := []f64{cap: arr.len}
	for item in arr {
		match item {
			f64 { out << item }
			i64 { out << f64(item) }
			int { out << f64(item) }
			else { return error('sample item is not numeric') }
		}
	}
	return out
}

fn fmt_f64_sig(vals []f64) string {
	mut parts := []string{cap: vals.len}
	defer {
		unsafe { parts.free() }
	}
	for v in vals {
		if v == math.trunc(v) && math.abs(v) < 9e15 {
			parts << '${i64(v)}'
		} else {
			parts << '${v}'
		}
	}
	return parts.join(',')
}

fn direct_dft_sig(input []signal.Complex, inverse bool, scale f64) []signal.Complex {
	n := input.len
	mut out := []signal.Complex{len: n}
	sign := if inverse { 1.0 } else { -1.0 }
	for k := 0; k < n; k++ {
		mut sum := signal.Complex{}
		for m := 0; m < n; m++ {
			angle := sign * 2.0 * math.pi * f64(k * m) / f64(n)
			tw := signal.complex(math.cos(angle), math.sin(angle))
			sum = sum.add(input[m].mul(tw))
		}
		out[k] = sum.scale(scale)
	}
	return out
}

fn run_linalg_signal_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut int_sec := i64(0)
	mut float_out := 0.0
	mut float_sec := 0.0
	mut bool_out := false
	mut text_out := ''
	mut items := []f64{}
	mut observed_writes := []string{}
	mut dst_before := 'empty'
	mut dst_after := 'empty'
	mut state_before := 'empty'
	mut state_after := 'empty'
	defer {
		unsafe {
			if ctx.in_mutation && observed_writes.cap > 0 {
				observed_writes.free()
			}
			if items.cap > 0 {
				items.free()
			}
			if dst_before != 'empty' {
				dst_before.free()
			}
			if dst_after != 'empty' {
				dst_after.free()
			}
			if state_before != 'empty' {
				state_before.free()
			}
			if state_after != 'empty' {
				state_after.free()
			}
		}
	}

	match op {
		'fft_radix2_ortho' {
			n := int(ctx.when_int(case_id, 'int_arg')!)
			samples := decode_f64_list_sig(ctx.when_any(case_id, 'samples')!)!
			tol := ctx.when_any(case_id, 'float_tol')!.f64()
			defer {
				unsafe { samples.free() }
			}
			mut fwd := signal.new_fft_plan(signal.FftConfig{
				len:            n
				sample_rate_hz: 1000.0
				direction:      .forward
				normalization:  .ortho
				nan_policy:     .reject
			})!
			defer {
				fwd.destroy()
			}
			mut inv := signal.new_fft_plan(signal.FftConfig{
				len:            n
				sample_rate_hz: 1000.0
				direction:      .inverse
				normalization:  .ortho
				nan_policy:     .reject
			})!
			defer {
				inv.destroy()
			}
			mut inp := []signal.Complex{len: n}
			mut spec := []signal.Complex{len: n}
			mut rec := []signal.Complex{len: n}
			defer {
				unsafe {
					inp.free()
					spec.free()
					rec.free()
				}
			}
			for i := 0; i < n; i++ {
				inp[i] = signal.complex(samples[i], 0.0)
			}
			dst_before = 'zero'
			fwd.transform_into(inp, mut spec, .forbid_overlap)!
			inv.transform_into(spec, mut rec, .forbid_overlap)!
			mut rec_re := []f64{len: n}
			defer {
				unsafe { rec_re.free() }
			}
			mut e_in := 0.0
			mut e_spec := 0.0
			mut rt_ok := true
			for i := 0; i < n; i++ {
				rec_re[i] = rec[i].re
				if math.abs(rec[i].re - inp[i].re) > tol || math.abs(rec[i].im) > tol {
					rt_ok = false
				}
				e_in += inp[i].abs_sq()
				e_spec += spec[i].abs_sq()
			}
			bool_out = rt_ok && math.abs(e_in - e_spec) <= tol
			dst_after = fmt_f64_sig(rec_re)
			observed_writes = ['dst']
		}
		'fft_bluestein' {
			n_prime := int(ctx.when_int(case_id, 'int_input')!)
			n_comp := int(ctx.when_int(case_id, 'int_arg')!)
			samples := decode_f64_list_sig(ctx.when_any(case_id, 'samples')!)!
			tol := ctx.when_any(case_id, 'float_tol')!.f64()
			defer {
				unsafe { samples.free() }
			}
			mut all_ok := true
			// Prime N = 7
			mut pf := signal.new_fft_plan(signal.FftConfig{
				len:            n_prime
				sample_rate_hz: 1000.0
				direction:      .forward
				normalization:  .unscaled
				nan_policy:     .reject
			})!
			defer {
				pf.destroy()
			}
			mut pi := signal.new_fft_plan(signal.FftConfig{
				len:            n_prime
				sample_rate_hz: 1000.0
				direction:      .inverse
				normalization:  .backward
				nan_policy:     .reject
			})!
			defer {
				pi.destroy()
			}
			mut inp7 := []signal.Complex{len: n_prime}
			mut spec7 := []signal.Complex{len: n_prime}
			mut rec7 := []signal.Complex{len: n_prime}
			defer {
				unsafe {
					inp7.free()
					spec7.free()
					rec7.free()
				}
			}
			for i := 0; i < n_prime; i++ {
				inp7[i] = signal.complex(samples[i], 0.0)
			}
			pf.transform_into(inp7, mut spec7, .forbid_overlap)!
			pi.transform_into(spec7, mut rec7, .forbid_overlap)!
			oracle7 := direct_dft_sig(inp7, false, 1.0)
			defer {
				unsafe { oracle7.free() }
			}
			for i := 0; i < n_prime; i++ {
				if math.abs(spec7[i].re - oracle7[i].re) > tol
					|| math.abs(spec7[i].im - oracle7[i].im) > tol
					|| math.abs(rec7[i].re - inp7[i].re) > tol || math.abs(rec7[i].im) > tol {
					all_ok = false
				}
			}
			// Composite N = 12
			mut cf := signal.new_fft_plan(signal.FftConfig{
				len:            n_comp
				sample_rate_hz: 1000.0
				direction:      .forward
				normalization:  .ortho
				nan_policy:     .reject
			})!
			defer {
				cf.destroy()
			}
			mut ci := signal.new_fft_plan(signal.FftConfig{
				len:            n_comp
				sample_rate_hz: 1000.0
				direction:      .inverse
				normalization:  .ortho
				nan_policy:     .reject
			})!
			defer {
				ci.destroy()
			}
			mut inp12 := []signal.Complex{len: n_comp}
			mut spec12 := []signal.Complex{len: n_comp}
			mut rec12 := []signal.Complex{len: n_comp}
			defer {
				unsafe {
					inp12.free()
					spec12.free()
					rec12.free()
				}
			}
			for i := 0; i < n_comp; i++ {
				inp12[i] = signal.complex(samples[i % samples.len], 0.0)
			}
			cf.transform_into(inp12, mut spec12, .forbid_overlap)!
			ci.transform_into(spec12, mut rec12, .forbid_overlap)!
			for i := 0; i < n_comp; i++ {
				if math.abs(rec12[i].re - inp12[i].re) > tol || math.abs(rec12[i].im) > tol {
					all_ok = false
				}
			}
			dst_before = 'zero'
			dst_after = '${spec7[0].re}'
			bool_out = all_ok
			observed_writes = ['dst']
		}
		'fft_sinusoid' {
			n := int(ctx.when_int(case_id, 'int_arg')!)
			fs := ctx.when_any(case_id, 'float_input')!.f64()
			f0 := ctx.when_any(case_id, 'float_arg')!.f64()
			tol := ctx.when_any(case_id, 'float_tol')!.f64()
			mut plan := signal.new_fft_plan(signal.FftConfig{
				len:            n
				sample_rate_hz: fs
				direction:      .forward
				normalization:  .unscaled
				nan_policy:     .reject
			})!
			defer {
				plan.destroy()
			}
			mut samples := []f64{len: n}
			mut spec := []signal.Complex{len: n}
			defer {
				unsafe {
					samples.free()
					spec.free()
				}
			}
			for i := 0; i < n; i++ {
				samples[i] = math.cos(2.0 * math.pi * f0 * f64(i) / fs)
			}
			dst_before = 'zero'
			plan.transform_real_into(samples, mut spec)!
			mut peak_bin := 0
			mut peak_mag := -1.0
			for k := 0; k <= n / 2; k++ {
				mag := spec[k].abs()
				if mag > peak_mag {
					peak_mag = mag
					peak_bin = k
				}
			}
			int_out = i64(peak_bin)
			float_out = plan.bin_freq_hz(peak_bin)!
			float_sec = plan.bin_freq_hz(n / 2)!
			bool_out = math.abs(peak_mag - f64(n) * 0.5) <= tol
			dst_after = '${peak_bin}:${peak_mag}'
			observed_writes = ['dst']
		}
		'fft_overlap_forbid' {
			samples := decode_f64_list_sig(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			n := samples.len
			mut plan := signal.new_fft_plan(signal.FftConfig{
				len:            n
				sample_rate_hz: 1000.0
				direction:      .forward
				normalization:  .unscaled
				nan_policy:     .reject
			})!
			defer {
				plan.destroy()
			}
			mut buf := []signal.Complex{len: n}
			defer {
				unsafe { buf.free() }
			}
			mut before_re_im := []f64{len: 2 * n}
			defer {
				unsafe { before_re_im.free() }
			}
			for i := 0; i < n; i++ {
				buf[i] = signal.complex(samples[i], -0.25 * samples[i])
				before_re_im[2 * i] = buf[i].re
				before_re_im[2 * i + 1] = buf[i].im
			}
			dst_before = fmt_f64_sig(before_re_im)
			if _ := plan.transform_into(buf, mut buf, .forbid_overlap) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			mut after_re_im := []f64{len: 2 * n}
			defer {
				unsafe { after_re_im.free() }
			}
			for i := 0; i < n; i++ {
				after_re_im[2 * i] = buf[i].re
				after_re_im[2 * i + 1] = buf[i].im
			}
			dst_after = fmt_f64_sig(after_re_im)
			bool_out = dst_before == dst_after
		}
		'window_hann_modes' {
			n := int(ctx.when_int(case_id, 'int_arg')!)
			tol := ctx.when_any(case_id, 'float_tol')!.f64()
			mut per := []f64{len: n}
			mut sym := []f64{len: n}
			defer {
				unsafe {
					per.free()
					sym.free()
				}
			}
			dst_before = 'zero'
			signal.window_into(mut per, .hann, .periodic)!
			signal.window_into(mut sym, .hann, .symmetric)!
			items = []f64{cap: 2 * n}
			for v in sym {
				items << math.round(v * 1e12) / 1e12
			}
			for v in per {
				items << math.round(v * 1e12) / 1e12
			}
			mut w2 := signal.hann(2, .symmetric)!
			defer {
				w2.destroy()
			}
			mut w4 := signal.hann(n, .periodic)!
			defer {
				w4.destroy()
			}
			enbw4 := w4.enbw() or { 0.0 }
			bool_out = w2.enbw() == none && math.abs(w4.coherent_gain() - 0.5) <= tol && enbw4 > 1.0
			dst_after = fmt_f64_sig(items)
			observed_writes = ['dst']
		}
		'fir_state_reset' {
			taps := decode_f64_list_sig(ctx.when_any(case_id, 'samples')!)!
			inp := decode_f64_list_sig(ctx.when_any(case_id, 'samples_b')!)!
			tol := ctx.when_any(case_id, 'float_tol')!.f64()
			defer {
				unsafe {
					taps.free()
					inp.free()
				}
			}
			mut f := signal.new_fir_filter(signal.FirConfig{
				sample_rate_hz: 1000.0
				taps:           taps
				nan_policy:     .reject
			})!
			defer {
				f.destroy()
			}
			dst_before = 'zero'
			state_before = 'zero'
			items = []f64{len: inp.len}
			f.process_into(inp, mut items, .forbid_overlap)!
			f.reset()
			float_out = f.process_sample(inp[0])!
			bool_out = math.abs(float_out - items[0]) <= tol
			dst_after = fmt_f64_sig(items)
			state_after = '${float_out}'
			observed_writes = ['dst', 'filter_state']
		}
		'fir_nan_atomic' {
			taps := decode_f64_list_sig(ctx.when_any(case_id, 'samples')!)!
			init_dst := decode_f64_list_sig(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					taps.free()
					init_dst.free()
				}
			}
			mut f := signal.new_fir_filter(signal.FirConfig{
				sample_rate_hz: 1000.0
				taps:           taps
				nan_policy:     .reject
			})!
			mut twin := signal.new_fir_filter(signal.FirConfig{
				sample_rate_hz: 1000.0
				taps:           taps
				nan_policy:     .reject
			})!
			defer {
				f.destroy()
				twin.destroy()
			}
			_ = f.process_sample(1.0)!
			_ = twin.process_sample(1.0)!
			mut dst := init_dst.clone()
			defer {
				unsafe { dst.free() }
			}
			dst_before = fmt_f64_sig(dst)
			// Use distinct first sample (7.0 != 1.0) so consuming it before hitting NaN corrupts state.
			bad_in := [7.0, math.nan()]
			defer {
				unsafe { bad_in.free() }
			}
			if _ := f.process_into(bad_in, mut dst, .forbid_overlap) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			dst_after = fmt_f64_sig(dst)
			probe_in := [0.25, -0.5]
			mut f_cont := [0.0, 0.0]
			mut t_cont := [0.0, 0.0]
			defer {
				unsafe {
					probe_in.free()
					f_cont.free()
					t_cont.free()
				}
			}
			f.process_into(probe_in, mut f_cont, .forbid_overlap)!
			twin.process_into(probe_in, mut t_cont, .forbid_overlap)!
			state_before = fmt_f64_sig(t_cont)
			state_after = fmt_f64_sig(f_cont)
			bool_out = dst_before == dst_after && state_before == state_after
		}
		'iir_stable' {
			b := decode_f64_list_sig(ctx.when_any(case_id, 'samples')!)!
			a := decode_f64_list_sig(ctx.when_any(case_id, 'samples_b')!)!
			margin := ctx.when_any(case_id, 'float_arg')!.f64()
			tol := ctx.when_any(case_id, 'float_tol')!.f64()
			defer {
				unsafe {
					b.free()
					a.free()
				}
			}
			mut f := signal.new_iir_filter(signal.IirConfig{
				sample_rate_hz:   1000.0
				b:                b
				a:                a
				stability_margin: margin
				nan_policy:       .reject
			})!
			defer {
				f.destroy()
			}
			imp := [1.0, 0.0, 0.0, 0.0]
			defer {
				unsafe { imp.free() }
			}
			dst_before = 'zero'
			state_before = 'zero'
			items = []f64{len: 4}
			f.process_into(imp, mut items, .forbid_overlap)!
			f.reset()
			y_reset := f.process_sample(1.0)!
			bool_out = math.abs(y_reset - 1.0) <= tol
			dst_after = fmt_f64_sig(items)
			state_after = 'reset_ok'
			observed_writes = ['dst', 'filter_state']
		}
		'iir_unstable' {
			a_unit := decode_f64_list_sig(ctx.when_any(case_id, 'samples')!)!
			a_marg := decode_f64_list_sig(ctx.when_any(case_id, 'samples_b')!)!
			margin := ctx.when_any(case_id, 'float_arg')!.f64()
			defer {
				unsafe {
					a_unit.free()
					a_marg.free()
				}
			}
			b := [1.0]
			a_zero := [0.0, -0.5]
			defer {
				unsafe {
					b.free()
					a_zero.free()
				}
			}
			mut c1 := ''
			if _ := (signal.IirConfig{
				sample_rate_hz:   1000.0
				b:                b
				a:                a_unit
				stability_margin: margin
				nan_policy:       .reject
			}).validate()
			{
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				c1 = err_code
				errors.destroy_error(err)
			}
			mut c2 := ''
			if _ := (signal.IirConfig{
				sample_rate_hz:   1000.0
				b:                b
				a:                a_marg
				stability_margin: margin
				nan_policy:       .reject
			}).validate()
			{
			} else {
				c2 = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut c3 := ''
			if _ := signal.new_iir_filter(signal.IirConfig{
				sample_rate_hz:   1000.0
				b:                b
				a:                a_zero
				stability_margin: margin
				nan_policy:       .reject
			})
			{
			} else {
				c3 = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'validate_unit=${c1}|validate_margin=${c2}|zero_a0=${c3}'
			unsafe {
				c2.free()
				c3.free()
			}
		}
		'resampler_dc_stream' {
			up_in := int(ctx.when_int(case_id, 'int_input')!)
			down_in := int(ctx.when_int(case_id, 'int_arg')!)
			fs := ctx.when_any(case_id, 'float_input')!.f64()
			tol := ctx.when_any(case_id, 'float_tol')!.f64()
			mut r := signal.new_resampler(signal.ResamplerConfig{
				in_rate_hz:     fs
				up:             up_in
				down:           down_in
				taps_per_phase: 24
				window_kind:    .blackman
				nan_policy:     .reject
			})!
			defer {
				r.destroy()
			}
			int_out = i64(r.up())
			int_sec = i64(r.down())
			float_out = r.out_rate_hz()
			mut dc_in := []f64{len: 64, init: 1.0}
			defer {
				unsafe { dc_in.free() }
			}
			n_out := r.max_output_len(dc_in.len)!
			mut out_all := []f64{len: n_out}
			defer {
				unsafe { out_all.free() }
			}
			dst_before = 'zero'
			state_before = 'zero'
			written := r.push_into(dc_in, mut out_all)!
			mut r2 := signal.new_resampler(signal.ResamplerConfig{
				in_rate_hz:     fs
				up:             up_in
				down:           down_in
				taps_per_phase: 24
				window_kind:    .blackman
				nan_policy:     .reject
			})!
			defer {
				r2.destroy()
			}
			mut out_split := []f64{len: n_out}
			defer {
				unsafe { out_split.free() }
			}
			w1 := r2.push_into(dc_in[0..25], mut out_split[0..n_out])!
			w2 := r2.push_into(dc_in[25..64], mut out_split[w1..n_out])!
			mut same := w1 + w2 == written
			for i := 0; i < written; i++ {
				if math.abs(out_all[i] - out_split[i]) > 1e-12 {
					same = false
				}
			}
			// Also verify actual downsampling anti-aliasing (up=2, down=3, tone above output Nyquist).
			mut r_aa := signal.new_resampler(signal.ResamplerConfig{
				in_rate_hz:     fs
				up:             2
				down:           3
				taps_per_phase: 24
				window_kind:    .blackman
				nan_policy:     .reject
			})!
			defer {
				r_aa.destroy()
			}
			mut tone := []f64{len: 120}
			defer {
				unsafe { tone.free() }
			}
			for i := 0; i < tone.len; i++ {
				tone[i] = math.sin(2.0 * math.pi * 0.45 * f64(i))
			}
			aa_need := r_aa.max_output_len(tone.len)!
			mut aa_out := []f64{len: aa_need}
			defer {
				unsafe { aa_out.free() }
			}
			aa_w := r_aa.push_into(tone, mut aa_out)!
			mut aa_max := 0.0
			for i := aa_w / 2; i < aa_w; i++ {
				if math.abs(aa_out[i]) > aa_max {
					aa_max = math.abs(aa_out[i])
				}
			}
			bool_out = same && math.abs(out_all[written - 1] - 1.0) <= tol && aa_w > 0
				&& aa_max < 0.05
			dst_after = '${out_all[written - 1]}'
			state_after = 'streamed'
			observed_writes = ['dst', 'filter_state']
		}
		'resampler_short_dst' {
			up_in := int(ctx.when_int(case_id, 'int_input')!)
			down_in := int(ctx.when_int(case_id, 'int_arg')!)
			samples := decode_f64_list_sig(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			mut r := signal.new_resampler(signal.ResamplerConfig{
				in_rate_hz:     1000.0
				up:             up_in
				down:           down_in
				taps_per_phase: 8
				window_kind:    .blackman
				nan_policy:     .reject
			})!
			mut twin := signal.new_resampler(signal.ResamplerConfig{
				in_rate_hz:     1000.0
				up:             up_in
				down:           down_in
				taps_per_phase: 8
				window_kind:    .blackman
				nan_policy:     .reject
			})!
			defer {
				r.destroy()
				twin.destroy()
			}
			// Prime both resamplers with non-constant history before testing short dst rejection.
			prime := [0.25, -0.75, 1.5]
			p_need := r.max_output_len(prime.len)!
			mut p_out1 := []f64{len: p_need}
			mut p_out2 := []f64{len: p_need}
			defer {
				unsafe {
					prime.free()
					p_out1.free()
					p_out2.free()
				}
			}
			_ = r.push_into(prime, mut p_out1)!
			_ = twin.push_into(prime, mut p_out2)!
			needed := r.max_output_len(samples.len)!
			mut short_dst := []f64{len: needed - 1, init: 7.0}
			defer {
				unsafe { short_dst.free() }
			}
			dst_before = fmt_f64_sig(short_dst)
			if _ := r.push_into(samples, mut short_dst) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			dst_after = fmt_f64_sig(short_dst)
			// Verify hidden resampler phase/history matches untouched twin on continuation.
			cont := [2.0, -1.0, 0.5]
			c_need := twin.max_output_len(cont.len)!
			mut c_r := []f64{len: c_need}
			mut c_t := []f64{len: c_need}
			defer {
				unsafe {
					cont.free()
					c_r.free()
					c_t.free()
				}
			}
			_ = r.push_into(cont, mut c_r)!
			_ = twin.push_into(cont, mut c_t)!
			state_before = fmt_f64_sig(c_t)
			state_after = fmt_f64_sig(c_r)
			bool_out = dst_before == dst_after && state_before == state_after
		}
		'signal_zero_unset' {
			mut c_fft := ''
			if _ := (signal.FftConfig{}).validate() {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				c_fft = err_code
				errors.destroy_error(err)
			}
			mut d1 := [0.0]
			defer {
				unsafe { d1.free() }
			}
			mut c_win := ''
			if _ := signal.window_into(mut d1, .unset, .periodic) {
			} else {
				c_win = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut z_fir := signal.FirFilter{}
			mut c_fir := ''
			if _ := z_fir.process_sample(1.0) {
			} else {
				c_fir = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut z_iir := signal.IirFilter{}
			mut c_iir := ''
			if _ := z_iir.process_sample(1.0) {
			} else {
				c_iir = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut z_res := signal.Resampler{}
			mut c_res := ''
			if _ := z_res.max_output_len(1) {
			} else {
				c_res = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'fft=${c_fft}|win=${c_win}|fir=${c_fir}|iir=${c_iir}|res=${c_res}'
			unsafe {
				c_win.free()
				c_fir.free()
				c_iir.free()
				c_res.free()
			}
		}
		'fft_fir_stream_flush' {
			fft_sz := int(ctx.when_int(case_id, 'int_arg')!)
			taps := decode_f64_list_sig(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { taps.free() }
			}
			inp := decode_f64_list_sig(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe { inp.free() }
			}
			tol := ctx.when_any(case_id, 'float_tol')!.f64()
			mut dir := signal.new_fir_filter(signal.FirConfig{
				sample_rate_hz: 1000.0
				taps:           taps
				nan_policy:     .reject
			})!
			defer {
				dir.destroy()
			}
			mut ols := signal.new_fft_fir_filter(signal.FftFirConfig{
				sample_rate_hz: 1000.0
				taps:           taps
				fft_size:       fft_sz
				nan_policy:     .reject
			})!
			defer {
				ols.destroy()
			}
			int_out = i64(ols.block_size())
			int_sec = i64(ols.order())
			mut y_dir := []f64{len: inp.len}
			defer {
				unsafe { y_dir.free() }
			}
			mut y_ols := []f64{len: inp.len}
			defer {
				unsafe { y_ols.free() }
			}
			mut y_reset := []f64{len: inp.len}
			defer {
				unsafe { y_reset.free() }
			}
			ov := taps.len - 1
			mut zeros := []f64{len: ov, init: 0.0}
			defer {
				unsafe { zeros.free() }
			}
			mut tail_dir := []f64{len: ov}
			defer {
				unsafe { tail_dir.free() }
			}
			mut tail_ols := []f64{len: ov}
			defer {
				unsafe { tail_ols.free() }
			}
			mut tail_ols2 := []f64{len: ov}
			defer {
				unsafe { tail_ols2.free() }
			}
			dst_before = 'zero'
			state_before = 'zero'
			dir.process_into(inp, mut y_dir, .forbid_overlap)!
			// Stream arbitrary chunk sizes: 1-sample, 2-sample (< M), remainder.
			ols.process_into(inp[0..1], mut y_ols[0..1], .forbid_overlap)!
			ols.process_into(inp[1..3], mut y_ols[1..3], .forbid_overlap)!
			ols.process_into(inp[3..inp.len], mut y_ols[3..inp.len], .forbid_overlap)!
			// Verify reset() on deliberately primed (non-zero) history before flushing.
			ols.reset()
			ols.process_into(inp, mut y_reset, .forbid_overlap)!
			dir.process_into(zeros, mut tail_dir, .forbid_overlap)!
			ols.flush_into(mut tail_ols)!
			ols.flush_into(mut tail_ols2)!
			mut all_ok := ols.fft_size() == fft_sz && ols.tap_count() == taps.len
			for i := 0; i < inp.len; i++ {
				if !(math.is_finite(y_ols[i]) && math.abs(y_ols[i] - y_dir[i]) <= tol)
					|| !(math.is_finite(y_reset[i]) && math.abs(y_reset[i] - y_dir[i]) <= tol) {
					all_ok = false
				}
			}
			for i := 0; i < ov; i++ {
				if !(math.is_finite(tail_ols[i]) && math.abs(tail_ols[i] - tail_dir[i]) <= tol)
					|| !(math.is_finite(tail_ols2[i]) && math.abs(tail_ols2[i]) <= tol) {
					all_ok = false
				}
			}
			bool_out = all_ok
			dst_after = fmt_f64_sig(y_ols)
			state_after = fmt_f64_sig(tail_ols)
			observed_writes = ['dst', 'filter_state']
		}
		'fft_fir_nan_and_config' {
			fft_sz := int(ctx.when_int(case_id, 'int_arg')!)
			taps := decode_f64_list_sig(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { taps.free() }
			}
			init_dst := decode_f64_list_sig(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe { init_dst.free() }
			}
			mut c_cfg := ''
			defer {
				unsafe {
					if c_cfg != '' {
						c_cfg.free()
					}
				}
			}
			if _ := (signal.FftFirConfig{}).validate() {
			} else {
				c_cfg = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut c_np2 := ''
			defer {
				unsafe {
					if c_np2 != '' {
						c_np2.free()
					}
				}
			}
			if _ := (signal.FftFirConfig{
				sample_rate_hz: 1000.0
				taps:           taps
				fft_size:       6
				nan_policy:     .reject
			}).validate()
			{
			} else {
				c_np2 = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut c_short := ''
			defer {
				unsafe {
					if c_short != '' {
						c_short.free()
					}
				}
			}
			if _ := (signal.FftFirConfig{
				sample_rate_hz: 1000.0
				taps:           taps
				fft_size:       2
				nan_policy:     .reject
			}).validate()
			{
			} else {
				c_short = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut zf := signal.FftFirFilter{}
			mut d1 := [1.0]
			defer {
				unsafe { d1.free() }
			}
			mut c_zero := ''
			defer {
				unsafe {
					if c_zero != '' {
						c_zero.free()
					}
				}
			}
			if _ := zf.process_into(d1, mut d1, .allow_overlap) {
			} else {
				c_zero = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut f := signal.new_fft_fir_filter(signal.FftFirConfig{
				sample_rate_hz: 1000.0
				taps:           taps
				fft_size:       fft_sz
				nan_policy:     .reject
			})!
			defer {
				f.destroy()
			}
			mut twin := signal.new_fft_fir_filter(signal.FftFirConfig{
				sample_rate_hz: 1000.0
				taps:           taps
				fft_size:       fft_sz
				nan_policy:     .reject
			})!
			defer {
				twin.destroy()
			}
			prime := [1.0, -0.5]
			defer {
				unsafe { prime.free() }
			}
			mut po1 := [0.0, 0.0]
			defer {
				unsafe { po1.free() }
			}
			mut po2 := [0.0, 0.0]
			defer {
				unsafe { po2.free() }
			}
			f.process_into(prime, mut po1, .forbid_overlap)!
			twin.process_into(prime, mut po2, .forbid_overlap)!
			mut ov_buf := [1.0, 2.0]
			defer {
				unsafe { ov_buf.free() }
			}
			ov_b0 := math.f64_bits(ov_buf[0])
			ov_b1 := math.f64_bits(ov_buf[1])
			mut c_ov := ''
			defer {
				unsafe {
					if c_ov != '' {
						c_ov.free()
					}
				}
			}
			if _ := f.process_into(ov_buf, mut ov_buf, .forbid_overlap) {
			} else {
				c_ov = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut atomic_ok := math.f64_bits(ov_buf[0]) == ov_b0 && math.f64_bits(ov_buf[1]) == ov_b1
			mut bad_flush := [7.0]
			defer {
				unsafe { bad_flush.free() }
			}
			fl_b0 := math.f64_bits(bad_flush[0])
			mut c_fl := ''
			defer {
				unsafe {
					if c_fl != '' {
						c_fl.free()
					}
				}
			}
			if _ := f.flush_into(mut bad_flush) {
			} else {
				c_fl = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			atomic_ok = atomic_ok && math.f64_bits(bad_flush[0]) == fl_b0
			mut dst := init_dst.clone()
			defer {
				unsafe { dst.free() }
			}
			dst_before = fmt_f64_sig(dst)
			bad_in := [7.0, math.nan()]
			defer {
				unsafe { bad_in.free() }
			}
			if _ := f.process_into(bad_in, mut dst, .forbid_overlap) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			dst_after = fmt_f64_sig(dst)
			for i := 0; i < dst.len; i++ {
				if math.f64_bits(dst[i]) != math.f64_bits(init_dst[i]) {
					atomic_ok = false
				}
			}
			probe_in := [0.25, -0.5]
			defer {
				unsafe { probe_in.free() }
			}
			mut f_cont := [0.0, 0.0]
			defer {
				unsafe { f_cont.free() }
			}
			mut t_cont := [0.0, 0.0]
			defer {
				unsafe { t_cont.free() }
			}
			f.process_into(probe_in, mut f_cont, .forbid_overlap)!
			twin.process_into(probe_in, mut t_cont, .forbid_overlap)!
			state_before = fmt_f64_sig(t_cont)
			state_after = fmt_f64_sig(f_cont)
			for i := 0; i < f_cont.len; i++ {
				if math.f64_bits(f_cont[i]) != math.f64_bits(t_cont[i]) {
					atomic_ok = false
				}
			}
			bool_out = atomic_ok && dst_before == dst_after && state_before == state_after
			text_out = 'cfg=${c_cfg}|nonpow2=${c_np2}|short_fft=${c_short}|zero=${c_zero}|overlap=${c_ov}|flush_len=${c_fl}'
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	mut dst_frame := map[string]json2.Any{}
	dst_frame['before'] = json2.Any(dst_before)
	dst_frame['after'] = json2.Any(dst_after)
	mut state_frame := map[string]json2.Any{}
	state_frame['before'] = json2.Any(state_before)
	state_frame['after'] = json2.Any(state_after)
	mut frame_map := map[string]json2.Any{}
	frame_map['dst'] = json2.Any(dst_frame)
	frame_map['filter_state'] = json2.Any(state_frame)
	frame_json := json2.Any(frame_map).json_str()
	defer {
		unsafe { frame_json.free() }
	}
	ctx.check_frame(case_id, frame_json)!

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['int_output'] = json2.Any(int_out)
	obs_map['int_secondary'] = json2.Any(int_sec)
	obs_map['float_output'] = json2.Any(float_out)
	obs_map['float_secondary'] = json2.Any(float_sec)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['text_output'] = json2.Any(text_out)
	mut item_arr := []json2.Any{cap: items.len}
	for v in items {
		item_arr << json2.Any(v)
	}
	obs_map['items'] = json2.Any(item_arr)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			obs.free()
			if err_code != '' {
				err_code.free()
			}
			if text_out != '' {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, observed_writes)
	}
}

fn test_linalg_signal_contract() ! {
	cases := [
		'fft-radix2-roundtrip-and-parseval-ortho',
		'fft-bluestein-prime-and-composite',
		'fft-real-sinusoid-peak-and-bin-freq',
		'fft-forbid-overlap-rejected-atomic',
		'window-periodic-vs-symmetric-hann-weights',
		'fir-filter-convolution-state-and-reset',
		'fir-nan-reject-error-atomic',
		'iir-stable-impulse-response-and-reset',
		'iir-unstable-poles-and-zero-a0-rejected',
		'resampler-rational-ratio-dc-antialias-and-stream',
		'resampler-short-dst-rejected-atomic',
		'signal-unset-and-zero-value-fail-closed',
		'fft-fir-overlap-save-stream-flush-and-reset',
		'fft-fir-nan-and-config-fail-closed-atomic',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'linalg-signal'
		test:     'tools.drift.tests.linalg_signal_drift_test#test_linalg_signal_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_linalg_signal_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
