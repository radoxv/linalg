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
// repeated FFT execution of fixed length len (radix-2, 5-smooth mixed-radix 2/3/5,
// or Bluestein chirp-z fallback).
// Single owner; call destroy() idempotently under -gc none.
pub struct FftPlan {
mut:
	cfg             FftConfig
	is_pow2         bool
	has_mixed_radix bool
	stage_count     int
	pad_len         int
	factors         memory.Buffer[int]
	twiddles        memory.Buffer[Complex]
	chirp           memory.Buffer[Complex]
	chirp_fft       memory.Buffer[Complex]
	scratch_a       memory.Buffer[Complex]
	scratch_b       memory.Buffer[Complex]
	has_bluestein   bool
	valid           bool
}

const fft_r3_sin = 0.86602540378443864676
const fft_r5_sqrt5_div4 = 0.55901699437494742410
const fft_r5_sin1 = 0.95105651629515357212
const fft_r5_sin2 = 0.58778525229247312917
const fft_prescale_thresh = 1e270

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

// factor_5smooth_count returns the number of Stockham stages (radices 5, 4, 3, 2)
// if n = 2^a * 3^b * 5^c, or 0 if n has any prime factor > 5.
fn factor_5smooth_count(n int) int {
	mut rem := n
	mut count := 0
	for rem % 5 == 0 {
		rem /= 5
		count++
	}
	for rem % 4 == 0 {
		rem /= 4
		count++
	}
	for rem % 3 == 0 {
		rem /= 3
		count++
	}
	for rem % 2 == 0 {
		rem /= 2
		count++
	}
	if rem != 1 {
		return 0
	}
	return count
}

fn fill_5smooth_factors(n int, mut factors memory.Buffer[int]) ! {
	mut rem := n
	mut idx := 0
	for rem % 5 == 0 {
		factors.set(idx, 5) or { return translate_memory_error(err) }
		rem /= 5
		idx++
	}
	for rem % 4 == 0 {
		factors.set(idx, 4) or { return translate_memory_error(err) }
		rem /= 4
		idx++
	}
	for rem % 3 == 0 {
		factors.set(idx, 3) or { return translate_memory_error(err) }
		rem /= 3
		idx++
	}
	for rem % 2 == 0 {
		factors.set(idx, 2) or { return translate_memory_error(err) }
		rem /= 2
		idx++
	}
}

// stockham_stage_radix2 handles the final radix-2 stage. Because 5-smooth
// factorization extracts all factors of 4 before a single trailing 2, this stage
// always runs last with m_next == 1 (out_stride == l).
fn stockham_stage_radix2(src &Complex, mut dst &Complex, tw &Complex, tw_off int, l int) {
	unsafe {
		z0_0 := src[0]
		z1_0 := src[1]
		dst[0] = Complex{
			re: z0_0.re + z1_0.re
			im: z0_0.im + z1_0.im
		}
		dst[l] = Complex{
			re: z0_0.re - z1_0.re
			im: z0_0.im - z1_0.im
		}
		for k := 1; k < l; k++ {
			w1 := tw[tw_off + k]
			sb := k * 2
			z0 := src[sb]
			s1 := src[sb + 1]
			z1_re := w1.re * s1.re - w1.im * s1.im
			z1_im := w1.re * s1.im + w1.im * s1.re
			dst[k] = Complex{
				re: z0.re + z1_re
				im: z0.im + z1_im
			}
			dst[l + k] = Complex{
				re: z0.re - z1_re
				im: z0.im - z1_im
			}
		}
	}
}

fn stockham_stage_radix3(src &Complex, mut dst &Complex, tw &Complex, tw_off int, l int, m_next int, inverse bool) {
	m := 3 * m_next
	m2 := 2 * m_next
	out_stride := l * m_next
	out_stride2 := 2 * out_stride
	s3 := if inverse { fft_r3_sin } else { -fft_r3_sin }
	unsafe {
		for p := 0; p < m_next; p++ {
			z0 := src[p]
			z1 := src[m_next + p]
			z2 := src[m2 + p]
			t1_re := z1.re + z2.re
			t1_im := z1.im + z2.im
			t2_re := z1.re - z2.re
			t2_im := z1.im - z2.im
			dst[p] = Complex{
				re: z0.re + t1_re
				im: z0.im + t1_im
			}
			m1_re := z0.re - 0.5 * t1_re
			m1_im := z0.im - 0.5 * t1_im
			m2_re := -s3 * t2_im
			m2_im := s3 * t2_re
			dst[out_stride + p] = Complex{
				re: m1_re + m2_re
				im: m1_im + m2_im
			}
			dst[out_stride2 + p] = Complex{
				re: m1_re - m2_re
				im: m1_im - m2_im
			}
		}
		if m_next == 1 {
			for k := 1; k < l; k++ {
				tw_idx := tw_off + k * 2
				w1 := tw[tw_idx]
				w2 := tw[tw_idx + 1]
				sb := k * 3
				z0 := src[sb]
				s1 := src[sb + 1]
				s2 := src[sb + 2]
				z1_re := w1.re * s1.re - w1.im * s1.im
				z1_im := w1.re * s1.im + w1.im * s1.re
				z2_re := w2.re * s2.re - w2.im * s2.im
				z2_im := w2.re * s2.im + w2.im * s2.re
				t1_re := z1_re + z2_re
				t1_im := z1_im + z2_im
				t2_re := z1_re - z2_re
				t2_im := z1_im - z2_im
				dst[k] = Complex{
					re: z0.re + t1_re
					im: z0.im + t1_im
				}
				m1_re := z0.re - 0.5 * t1_re
				m1_im := z0.im - 0.5 * t1_im
				m2_re := -s3 * t2_im
				m2_im := s3 * t2_re
				dst[out_stride + k] = Complex{
					re: m1_re + m2_re
					im: m1_im + m2_im
				}
				dst[out_stride2 + k] = Complex{
					re: m1_re - m2_re
					im: m1_im - m2_im
				}
			}
			return
		}
		for k := 1; k < l; k++ {
			tw_idx := tw_off + k * 2
			w1 := tw[tw_idx]
			w2 := tw[tw_idx + 1]
			sb := k * m
			db := k * m_next
			for p := 0; p < m_next; p++ {
				z0 := src[sb + p]
				s1 := src[sb + m_next + p]
				s2 := src[sb + m2 + p]
				z1_re := w1.re * s1.re - w1.im * s1.im
				z1_im := w1.re * s1.im + w1.im * s1.re
				z2_re := w2.re * s2.re - w2.im * s2.im
				z2_im := w2.re * s2.im + w2.im * s2.re
				t1_re := z1_re + z2_re
				t1_im := z1_im + z2_im
				t2_re := z1_re - z2_re
				t2_im := z1_im - z2_im
				dst[db + p] = Complex{
					re: z0.re + t1_re
					im: z0.im + t1_im
				}
				m1_re := z0.re - 0.5 * t1_re
				m1_im := z0.im - 0.5 * t1_im
				m2_re := -s3 * t2_im
				m2_im := s3 * t2_re
				dst[db + out_stride + p] = Complex{
					re: m1_re + m2_re
					im: m1_im + m2_im
				}
				dst[db + out_stride2 + p] = Complex{
					re: m1_re - m2_re
					im: m1_im - m2_im
				}
			}
		}
	}
}

fn stockham_stage_radix4(src &Complex, mut dst &Complex, tw &Complex, tw_off int, l int, m_next int, inverse bool) {
	m := 4 * m_next
	m2 := 2 * m_next
	m3 := 3 * m_next
	out_stride := l * m_next
	out_stride2 := 2 * out_stride
	out_stride3 := 3 * out_stride
	dir := if inverse { 1.0 } else { -1.0 }
	neg_dir := -dir
	unsafe {
		for p := 0; p < m_next; p++ {
			z0 := src[p]
			z1 := src[m_next + p]
			z2 := src[m2 + p]
			z3 := src[m3 + p]
			t0_re := z0.re + z2.re
			t0_im := z0.im + z2.im
			t1_re := z0.re - z2.re
			t1_im := z0.im - z2.im
			t2_re := z1.re + z3.re
			t2_im := z1.im + z3.im
			t3_re := z1.re - z3.re
			t3_im := z1.im - z3.im
			u3_re := neg_dir * t3_im
			u3_im := dir * t3_re
			dst[p] = Complex{
				re: t0_re + t2_re
				im: t0_im + t2_im
			}
			dst[out_stride + p] = Complex{
				re: t1_re + u3_re
				im: t1_im + u3_im
			}
			dst[out_stride2 + p] = Complex{
				re: t0_re - t2_re
				im: t0_im - t2_im
			}
			dst[out_stride3 + p] = Complex{
				re: t1_re - u3_re
				im: t1_im - u3_im
			}
		}
		if m_next == 1 {
			for k := 1; k < l; k++ {
				tw_idx := tw_off + k * 3
				w1 := tw[tw_idx]
				w2 := tw[tw_idx + 1]
				w3 := tw[tw_idx + 2]
				sb := k * 4
				z0 := src[sb]
				s1 := src[sb + 1]
				s2 := src[sb + 2]
				s3 := src[sb + 3]
				z1_re := w1.re * s1.re - w1.im * s1.im
				z1_im := w1.re * s1.im + w1.im * s1.re
				z2_re := w2.re * s2.re - w2.im * s2.im
				z2_im := w2.re * s2.im + w2.im * s2.re
				z3_re := w3.re * s3.re - w3.im * s3.im
				z3_im := w3.re * s3.im + w3.im * s3.re
				t0_re := z0.re + z2_re
				t0_im := z0.im + z2_im
				t1_re := z0.re - z2_re
				t1_im := z0.im - z2_im
				t2_re := z1_re + z3_re
				t2_im := z1_im + z3_im
				t3_re := z1_re - z3_re
				t3_im := z1_im - z3_im
				u3_re := neg_dir * t3_im
				u3_im := dir * t3_re
				dst[k] = Complex{
					re: t0_re + t2_re
					im: t0_im + t2_im
				}
				dst[out_stride + k] = Complex{
					re: t1_re + u3_re
					im: t1_im + u3_im
				}
				dst[out_stride2 + k] = Complex{
					re: t0_re - t2_re
					im: t0_im - t2_im
				}
				dst[out_stride3 + k] = Complex{
					re: t1_re - u3_re
					im: t1_im - u3_im
				}
			}
			return
		}
		for k := 1; k < l; k++ {
			tw_idx := tw_off + k * 3
			w1 := tw[tw_idx]
			w2 := tw[tw_idx + 1]
			w3 := tw[tw_idx + 2]
			sb := k * m
			db := k * m_next
			for p := 0; p < m_next; p++ {
				z0 := src[sb + p]
				s1 := src[sb + m_next + p]
				s2 := src[sb + m2 + p]
				s3 := src[sb + m3 + p]
				z1_re := w1.re * s1.re - w1.im * s1.im
				z1_im := w1.re * s1.im + w1.im * s1.re
				z2_re := w2.re * s2.re - w2.im * s2.im
				z2_im := w2.re * s2.im + w2.im * s2.re
				z3_re := w3.re * s3.re - w3.im * s3.im
				z3_im := w3.re * s3.im + w3.im * s3.re
				t0_re := z0.re + z2_re
				t0_im := z0.im + z2_im
				t1_re := z0.re - z2_re
				t1_im := z0.im - z2_im
				t2_re := z1_re + z3_re
				t2_im := z1_im + z3_im
				t3_re := z1_re - z3_re
				t3_im := z1_im - z3_im
				u3_re := neg_dir * t3_im
				u3_im := dir * t3_re
				dst[db + p] = Complex{
					re: t0_re + t2_re
					im: t0_im + t2_im
				}
				dst[db + out_stride + p] = Complex{
					re: t1_re + u3_re
					im: t1_im + u3_im
				}
				dst[db + out_stride2 + p] = Complex{
					re: t0_re - t2_re
					im: t0_im - t2_im
				}
				dst[db + out_stride3 + p] = Complex{
					re: t1_re - u3_re
					im: t1_im - u3_im
				}
			}
		}
	}
}

fn stockham_stage_radix5(src &Complex, mut dst &Complex, tw &Complex, tw_off int, l int, m_next int, inverse bool) {
	m := 5 * m_next
	m2 := 2 * m_next
	m3 := 3 * m_next
	m4 := 4 * m_next
	out_stride := l * m_next
	out_stride2 := 2 * out_stride
	out_stride3 := 3 * out_stride
	out_stride4 := 4 * out_stride
	s1 := if inverse { fft_r5_sin1 } else { -fft_r5_sin1 }
	s2 := if inverse { fft_r5_sin2 } else { -fft_r5_sin2 }
	unsafe {
		for p := 0; p < m_next; p++ {
			z0 := src[p]
			z1 := src[m_next + p]
			z2 := src[m2 + p]
			z3 := src[m3 + p]
			z4 := src[m4 + p]
			t1_re := z1.re + z4.re
			t1_im := z1.im + z4.im
			t2_re := z2.re + z3.re
			t2_im := z2.im + z3.im
			t3_re := z1.re - z4.re
			t3_im := z1.im - z4.im
			t4_re := z2.re - z3.re
			t4_im := z2.im - z3.im
			t5_re := t1_re + t2_re
			t5_im := t1_im + t2_im
			dst[p] = Complex{
				re: z0.re + t5_re
				im: z0.im + t5_im
			}
			t0_re := z0.re - 0.25 * t5_re
			t0_im := z0.im - 0.25 * t5_im
			d_re := fft_r5_sqrt5_div4 * (t1_re - t2_re)
			d_im := fft_r5_sqrt5_div4 * (t1_im - t2_im)
			m1_re := t0_re + d_re
			m1_im := t0_im + d_im
			m2_re := t0_re - d_re
			m2_im := t0_im - d_im
			b1_re := -(s1 * t3_im + s2 * t4_im)
			b1_im := s1 * t3_re + s2 * t4_re
			b2_re := -(s2 * t3_im - s1 * t4_im)
			b2_im := s2 * t3_re - s1 * t4_re
			dst[out_stride + p] = Complex{
				re: m1_re + b1_re
				im: m1_im + b1_im
			}
			dst[out_stride4 + p] = Complex{
				re: m1_re - b1_re
				im: m1_im - b1_im
			}
			dst[out_stride2 + p] = Complex{
				re: m2_re + b2_re
				im: m2_im + b2_im
			}
			dst[out_stride3 + p] = Complex{
				re: m2_re - b2_re
				im: m2_im - b2_im
			}
		}
		if m_next == 1 {
			for k := 1; k < l; k++ {
				tw_idx := tw_off + k * 4
				w1 := tw[tw_idx]
				w2 := tw[tw_idx + 1]
				w3 := tw[tw_idx + 2]
				w4 := tw[tw_idx + 3]
				sb := k * 5
				z0 := src[sb]
				x1 := src[sb + 1]
				x2 := src[sb + 2]
				x3 := src[sb + 3]
				x4 := src[sb + 4]
				z1_re := w1.re * x1.re - w1.im * x1.im
				z1_im := w1.re * x1.im + w1.im * x1.re
				z2_re := w2.re * x2.re - w2.im * x2.im
				z2_im := w2.re * x2.im + w2.im * x2.re
				z3_re := w3.re * x3.re - w3.im * x3.im
				z3_im := w3.re * x3.im + w3.im * x3.re
				z4_re := w4.re * x4.re - w4.im * x4.im
				z4_im := w4.re * x4.im + w4.im * x4.re
				t1_re := z1_re + z4_re
				t1_im := z1_im + z4_im
				t2_re := z2_re + z3_re
				t2_im := z2_im + z3_im
				t3_re := z1_re - z4_re
				t3_im := z1_im - z4_im
				t4_re := z2_re - z3_re
				t4_im := z2_im - z3_im
				t5_re := t1_re + t2_re
				t5_im := t1_im + t2_im
				dst[k] = Complex{
					re: z0.re + t5_re
					im: z0.im + t5_im
				}
				t0_re := z0.re - 0.25 * t5_re
				t0_im := z0.im - 0.25 * t5_im
				d_re := fft_r5_sqrt5_div4 * (t1_re - t2_re)
				d_im := fft_r5_sqrt5_div4 * (t1_im - t2_im)
				m1_re := t0_re + d_re
				m1_im := t0_im + d_im
				m2_re := t0_re - d_re
				m2_im := t0_im - d_im
				b1_re := -(s1 * t3_im + s2 * t4_im)
				b1_im := s1 * t3_re + s2 * t4_re
				b2_re := -(s2 * t3_im - s1 * t4_im)
				b2_im := s2 * t3_re - s1 * t4_re
				dst[out_stride + k] = Complex{
					re: m1_re + b1_re
					im: m1_im + b1_im
				}
				dst[out_stride4 + k] = Complex{
					re: m1_re - b1_re
					im: m1_im - b1_im
				}
				dst[out_stride2 + k] = Complex{
					re: m2_re + b2_re
					im: m2_im + b2_im
				}
				dst[out_stride3 + k] = Complex{
					re: m2_re - b2_re
					im: m2_im - b2_im
				}
			}
			return
		}
		for k := 1; k < l; k++ {
			tw_idx := tw_off + k * 4
			w1 := tw[tw_idx]
			w2 := tw[tw_idx + 1]
			w3 := tw[tw_idx + 2]
			w4 := tw[tw_idx + 3]
			sb := k * m
			db := k * m_next
			for p := 0; p < m_next; p++ {
				z0 := src[sb + p]
				x1 := src[sb + m_next + p]
				x2 := src[sb + m2 + p]
				x3 := src[sb + m3 + p]
				x4 := src[sb + m4 + p]
				z1_re := w1.re * x1.re - w1.im * x1.im
				z1_im := w1.re * x1.im + w1.im * x1.re
				z2_re := w2.re * x2.re - w2.im * x2.im
				z2_im := w2.re * x2.im + w2.im * x2.re
				z3_re := w3.re * x3.re - w3.im * x3.im
				z3_im := w3.re * x3.im + w3.im * x3.re
				z4_re := w4.re * x4.re - w4.im * x4.im
				z4_im := w4.re * x4.im + w4.im * x4.re
				t1_re := z1_re + z4_re
				t1_im := z1_im + z4_im
				t2_re := z2_re + z3_re
				t2_im := z2_im + z3_im
				t3_re := z1_re - z4_re
				t3_im := z1_im - z4_im
				t4_re := z2_re - z3_re
				t4_im := z2_im - z3_im
				t5_re := t1_re + t2_re
				t5_im := t1_im + t2_im
				dst[db + p] = Complex{
					re: z0.re + t5_re
					im: z0.im + t5_im
				}
				t0_re := z0.re - 0.25 * t5_re
				t0_im := z0.im - 0.25 * t5_im
				d_re := fft_r5_sqrt5_div4 * (t1_re - t2_re)
				d_im := fft_r5_sqrt5_div4 * (t1_im - t2_im)
				m1_re := t0_re + d_re
				m1_im := t0_im + d_im
				m2_re := t0_re - d_re
				m2_im := t0_im - d_im
				b1_re := -(s1 * t3_im + s2 * t4_im)
				b1_im := s1 * t3_re + s2 * t4_re
				b2_re := -(s2 * t3_im - s1 * t4_im)
				b2_im := s2 * t3_re - s1 * t4_re
				dst[db + out_stride + p] = Complex{
					re: m1_re + b1_re
					im: m1_im + b1_im
				}
				dst[db + out_stride4 + p] = Complex{
					re: m1_re - b1_re
					im: m1_im - b1_im
				}
				dst[db + out_stride2 + p] = Complex{
					re: m2_re + b2_re
					im: m2_im + b2_im
				}
				dst[db + out_stride3 + p] = Complex{
					re: m2_re - b2_re
					im: m2_im - b2_im
				}
			}
		}
	}
}

fn mixed_radix_fft_stockham(mut buf_a memory.Buffer[Complex], mut buf_b memory.Buffer[Complex], factors &memory.Buffer[int], twiddles &memory.Buffer[Complex], n int, stage_count int, inverse bool) ! {
	mut a_view := buf_a.as_mut_view() or { return translate_memory_error(err) }
	mut b_view := buf_b.as_mut_view() or { return translate_memory_error(err) }
	f_view := factors.as_view() or { return translate_memory_error(err) }
	tw_view := twiddles.as_view() or { return translate_memory_error(err) }
	unsafe {
		mut src := &Complex(a_view.raw_mut_ptr())
		mut dst := &Complex(b_view.raw_mut_ptr())
		facs := &int(f_view.raw_ptr())
		tw := &Complex(tw_view.raw_ptr())
		mut l := 1
		mut m := n
		mut tw_off := 0
		for s := 0; s < stage_count; s++ {
			r := facs[s]
			m_next := m / r
			match r {
				2 { stockham_stage_radix2(src, mut dst, tw, tw_off, l) }
				3 { stockham_stage_radix3(src, mut dst, tw, tw_off, l, m_next, inverse) }
				4 { stockham_stage_radix4(src, mut dst, tw, tw_off, l, m_next, inverse) }
				5 { stockham_stage_radix5(src, mut dst, tw, tw_off, l, m_next, inverse) }
				else {}
			}
			tw_off += l * (r - 1)
			l *= r
			m = m_next
			tmp := src
			src = dst
			dst = tmp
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
	stage_count := factor_5smooth_count(n)
	if stage_count > 0 {
		plan.pad_len = n
		plan.has_mixed_radix = true
		plan.stage_count = stage_count
		plan.factors = memory.buffer[int](stage_count) or { return translate_memory_error(err) }
		fill_5smooth_factors(n, mut plan.factors)!
		tw_len := n - 1
		plan.twiddles = memory.buffer[Complex](tw_len) or { return translate_memory_error(err) }
		plan.scratch_a = memory.buffer[Complex](n) or { return translate_memory_error(err) }
		plan.scratch_b = memory.buffer[Complex](n) or { return translate_memory_error(err) }
		dir_sign := if cfg.direction == .forward { -1.0 } else { 1.0 }
		mut l := 1
		mut tw_off := 0
		for s := 0; s < stage_count; s++ {
			r := plan.factors.at(s) or { return translate_memory_error(err) }
			next_l := l * r
			for k := 0; k < l; k++ {
				if k == 0 {
					for q := 1; q < r; q++ {
						plan.twiddles.set(tw_off, complex(1.0, 0.0)) or {
							return translate_memory_error(err)
						}
						tw_off++
					}
				} else {
					for q := 1; q < r; q++ {
						angle := dir_sign * 2.0 * math.pi * f64(k * q) / f64(next_l)
						plan.twiddles.set(tw_off, complex(math.cos(angle), math.sin(angle))) or {
							return translate_memory_error(err)
						}
						tw_off++
					}
				}
			}
			l = next_l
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

fn (p &FftPlan) output_is_scratch_b() bool {
	return p.has_mixed_radix && (p.stage_count & 1) != 0
}

fn (mut p FftPlan) copy_output_to(mut dst []Complex) ! {
	n := p.cfg.len
	out_view := if p.output_is_scratch_b() {
		p.scratch_b.as_view() or { return translate_memory_error(err) }
	} else {
		p.scratch_a.as_view() or { return translate_memory_error(err) }
	}
	unsafe {
		out := &Complex(out_view.raw_ptr())
		for k := 0; k < n; k++ {
			dst[k] = out[k]
		}
	}
}

fn (mut p FftPlan) execute_scratch_a(has_huge bool) ! {
	n := p.cfg.len
	// Use exact binary-exponent pre-scaling (2^-shift / 2^+shift) whenever inputs
	// exceed fft_prescale_thresh so intermediate butterflies cannot spuriously
	// overflow representable results (under any normalization), without subnormal
	// reciprocal rounding or erasing representable small components.
	shift := if has_huge && n > 1 {
		if p.has_bluestein { 96 } else { 64 }
	} else {
		0
	}
	if shift > 0 {
		down := math.ldexp(1.0, -shift)
		mut sa_pre := p.scratch_a.as_mut_view() or { return translate_memory_error(err) }
		unsafe {
			mut sa := &Complex(sa_pre.raw_mut_ptr())
			for k := 0; k < n; k++ {
				sa[k] = sa[k].scale(down)
			}
		}
	}
	if p.is_pow2 {
		radix2_fft_inplace(mut p.scratch_a, &p.twiddles, n, p.cfg.direction == .inverse)!
	} else if p.has_mixed_radix {
		mixed_radix_fft_stockham(mut p.scratch_a, mut p.scratch_b, &p.factors, &p.twiddles,
			n, p.stage_count, p.cfg.direction == .inverse)!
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
	mut out_view := if p.output_is_scratch_b() {
		p.scratch_b.as_mut_view() or { return translate_memory_error(err) }
	} else {
		p.scratch_a.as_mut_view() or { return translate_memory_error(err) }
	}
	unsafe {
		mut out := &Complex(out_view.raw_mut_ptr())
		if shift > 0 {
			up := math.ldexp(1.0, shift)
			norm_div := match p.cfg.normalization {
				.backward {
					if p.cfg.direction == .inverse { f64(n) } else { 1.0 }
				}
				.ortho {
					math.sqrt(f64(n))
				}
				else {
					1.0
				}
			}
			if norm_div != 1.0 {
				for k := 0; k < n; k++ {
					out[k] = Complex{
						re: (out[k].re / norm_div) * up
						im: (out[k].im / norm_div) * up
					}
				}
			} else {
				for k := 0; k < n; k++ {
					out[k] = out[k].scale(up)
				}
			}
		} else {
			norm_s := p.norm_scale()
			if norm_s != 1.0 {
				for k := 0; k < n; k++ {
					out[k] = out[k].scale(norm_s)
				}
			}
		}
		if p.cfg.nan_policy == .reject {
			for k := 0; k < n; k++ {
				if !out[k].is_finite() {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite FFT output')
				}
			}
		}
	}
}

// transform_into executes the planned complex FFT from input into dst with 0 heap allocations
// on successful calls (errors return caller-owned IError).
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
	mut has_huge := false
	mut sa_view := p.scratch_a.as_mut_view() or { return translate_memory_error(err) }
	unsafe {
		mut sa := &Complex(sa_view.raw_mut_ptr())
		for k := 0; k < n; k++ {
			v := input[k]
			if math.abs(v.re) > fft_prescale_thresh || math.abs(v.im) > fft_prescale_thresh {
				has_huge = true
			}
			sa[k] = v
		}
	}
	p.execute_scratch_a(has_huge)!
	p.copy_output_to(mut dst)!
}

// transform_real_into executes a forward FFT on real-valued f64 samples into complex dst
// with 0 heap allocations on successful calls.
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
	mut has_huge := false
	mut sa_view := p.scratch_a.as_mut_view() or { return translate_memory_error(err) }
	unsafe {
		mut sa := &Complex(sa_view.raw_mut_ptr())
		for k := 0; k < n; k++ {
			v := samples[k]
			if math.abs(v) > fft_prescale_thresh {
				has_huge = true
			}
			sa[k] = complex(v, 0.0)
		}
	}
	p.execute_scratch_a(has_huge)!
	p.copy_output_to(mut dst)!
}

// transform_tensor_into executes a forward FFT on a 1D CPU tensor.TensorView[f64]
// with 0 heap allocations on successful calls.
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
	mut has_huge := false
	mut sa_view := p.scratch_a.as_mut_view() or { return translate_memory_error(err) }
	unsafe {
		mut sa := &Complex(sa_view.raw_mut_ptr())
		for k := 0; k < n; k++ {
			val := samples.at_1d(i64(k)) or { return translate_tensor_error(err) }
			if p.cfg.nan_policy == .reject && !math.is_finite(val) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite tensor FFT sample')
			}
			if math.abs(val) > fft_prescale_thresh {
				has_huge = true
			}
			sa[k] = complex(val, 0.0)
		}
	}
	p.execute_scratch_a(has_huge)!
	p.copy_output_to(mut dst)!
}

// destroy releases precomputed twiddle and scratch buffers idempotently
// (safe on zero or partially initialized values).
pub fn (mut p FftPlan) destroy() {
	p.factors.destroy()
	p.twiddles.destroy()
	p.chirp.destroy()
	p.chirp_fft.destroy()
	p.scratch_a.destroy()
	p.scratch_b.destroy()
	p = FftPlan{}
}
