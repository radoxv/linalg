module main

import base.errors
import linalg.signal
import math

fn run() ! {
	// 1. Window + real FFT of a 300 Hz cosine at 1600 Hz
	n := 16
	mut win := signal.hann(n, .periodic)!
	defer {
		win.destroy()
	}
	mut samples := []f64{len: n}
	defer {
		unsafe { samples.free() }
	}
	for i := 0; i < n; i++ {
		samples[i] = math.cos(2.0 * math.pi * 300.0 * f64(i) / 1600.0)
	}
	win.apply_into(samples, mut samples, .allow_overlap, .reject)!

	mut plan := signal.new_fft_plan(signal.FftConfig{
		len:            n
		sample_rate_hz: 1600.0
		direction:      .forward
		normalization:  .ortho
		nan_policy:     .reject
	})!
	defer {
		plan.destroy()
	}
	mut spec := []signal.Complex{len: n}
	defer {
		unsafe { spec.free() }
	}
	plan.transform_real_into(samples, mut spec)!
	peak_freq := plan.bin_freq_hz(3)!
	assert math.abs(peak_freq - 300.0) < 1e-12

	// 2. Stateful FIR + BIBO-stable IIR + rational Resampler
	taps := [0.5, 0.5]
	defer {
		unsafe { taps.free() }
	}
	mut fir := signal.new_fir_filter(signal.FirConfig{
		sample_rate_hz: 1600.0
		taps:           taps
		nan_policy:     .reject
	})!
	defer {
		fir.destroy()
	}
	_ = fir.process_sample(1.0)!

	b := [1.0]
	a := [1.0, -0.5]
	defer {
		unsafe {
			b.free()
			a.free()
		}
	}
	mut iir := signal.new_iir_filter(signal.IirConfig{
		sample_rate_hz:   1600.0
		b:                b
		a:                a
		stability_margin: 0.25
		nan_policy:       .reject
	})!
	defer {
		iir.destroy()
	}
	_ = iir.process_sample(1.0)!

	mut res := signal.new_resampler(signal.ResamplerConfig{
		in_rate_hz:     1000.0
		up:             3
		down:           2
		taps_per_phase: 8
		window_kind:    .blackman
		nan_policy:     .reject
	})!
	defer {
		res.destroy()
	}
	r_in := [1.0, 1.0, 1.0, 1.0]
	defer {
		unsafe { r_in.free() }
	}
	r_need := res.max_output_len(r_in.len)!
	mut r_out := []f64{len: r_need}
	defer {
		unsafe { r_out.free() }
	}
	_ = res.push_into(r_in, mut r_out)!
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('signal example failed')
		exit(1)
	}
}
