module linalg

import base.errors
import kernels
import math
import memory
import tensor

// SolveReport summarizes residual and conditioning diagnostics for a direct linear solve.
pub struct SolveReport {
pub:
	method       SolveMethod
	residual_l2  f64
	rel_residual f64
	rcond        f64
	rank         int
}

fn view_norm_l2_or_fro(v tensor.TensorView[f64], nan_policy kernels.NanPolicy) !f64 {
	if v.rank() == 1 {
		return vector_norm(v, .l2, nan_policy)
	}
	return matrix_norm(v, .frobenius, nan_policy)
}

fn solve_into_lu(a tensor.TensorView[f64], b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64], cfg FactorConfig) !(f64, int) {
	mut f := lu(a, cfg)!
	defer {
		f.destroy()
	}
	f.solve_into(b, mut dst)!
	rc := f.rcond_l1()!
	return rc, f.dim()
}

fn solve_into_cholesky(a tensor.TensorView[f64], b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64], cfg FactorConfig) !(f64, int) {
	mut f := cholesky(a, cfg)!
	defer {
		f.destroy()
	}
	f.solve_into(b, mut dst)!
	rc := f.rcond_l1()!
	return rc, f.dim()
}

fn solve_into_qr(a tensor.TensorView[f64], b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64], cfg FactorConfig) !(f64, int) {
	mut f := qr(a, cfg)!
	defer {
		f.destroy()
	}
	f.solve_least_squares_into(b, mut dst)!
	dmax := f.r_diag_max()!
	dmin := f.r_diag_min()!
	rcond := if dmax == 0.0 { 0.0 } else { dmin / dmax }
	return rcond, f.rank()
}

fn solve_into_impl(a tensor.TensorView[f64], b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64], method SolveMethod, cfg FactorConfig, mut out SolveReport) ! {
	if method == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset solve method')
	}
	cfg.validate()!
	am, an := validate_view_2d(a)!
	br, bm, bn := validate_view_1d_or_2d(b)!
	dr, dm, dn := validate_mut_view_1d_or_2d(dst)!
	if br != dr || bm != am || dm != an || bn != dn {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'incompatible shapes in solve_into')
	}
	dst_v := dst.as_view() or { return translate_tensor_error(err) }
	if tensor.views_overlap(dst_v, a) || tensor.views_overlap(dst_v, b) {
		return errors.new_literal(err_overlap_denied, .conflict, 'dst overlaps input view in solve_into')
	}
	// Stage the solve and compute all fallible diagnostics before committing to dst
	// so any norm/residual overflow leaves dst bit-for-bit unchanged.
	mut stage := if br == 1 {
		new_vector_zeros(an)!
	} else {
		new_matrix_zeros(an, bn, .row_major)!
	}
	defer {
		stage.destroy()
	}
	mut stage_mv := stage.as_mut_view() or { return translate_tensor_error(err) }
	mut rcond := 0.0
	mut rank := 0
	match method {
		.lu {
			rcond, rank = solve_into_lu(a, b, mut stage_mv, cfg)!
		}
		.cholesky {
			rcond, rank = solve_into_cholesky(a, b, mut stage_mv, cfg)!
		}
		.qr {
			rcond, rank = solve_into_qr(a, b, mut stage_mv, cfg)!
		}
		else {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unsupported solve method')
		}
	}
	stage_v := stage.as_view() or { return translate_tensor_error(err) }
	res_l2 := residual_l2(a, stage_v, b, cfg.nan_policy)!
	norm_a := matrix_norm(a, .frobenius, cfg.nan_policy)!
	norm_x := view_norm_l2_or_fro(stage_v, cfg.nan_policy)!
	norm_b := view_norm_l2_or_fro(b, cfg.nan_policy)!
	denom := norm_a * norm_x + norm_b
	mut rel_res := 0.0
	if denom == 0.0 {
		rel_res = 0.0
	} else if math.is_finite(denom) {
		rel_res = res_l2 / denom
	} else if norm_x >= norm_a && norm_x > 0.0 {
		rel_res = (res_l2 / norm_x) / (norm_a + norm_b / norm_x)
	} else if norm_a > 0.0 {
		rel_res = (res_l2 / norm_a) / (norm_x + norm_b / norm_a)
	}
	for i := i64(0); i < an; i++ {
		if dr == 1 {
			val := stage.at_1d(i) or { return translate_tensor_error(err) }
			dst.set_1d(i, val) or { return translate_tensor_error(err) }
		} else {
			for col := i64(0); col < bn; col++ {
				val := stage.at_2d(i, col) or { return translate_tensor_error(err) }
				dst.set_2d(i, col, val) or { return translate_tensor_error(err) }
			}
		}
	}
	out = SolveReport{
		method:       method
		residual_l2:  res_l2
		rel_residual: rel_res
		rcond:        rcond
		rank:         rank
	}
}

// solve_into solves A * dst = b using the requested direct factorization method
// without forming A^-1, returning diagnostic SolveReport (error-atomic).
// For .qr, supports both square and overdetermined m >= n full-rank systems.
pub fn solve_into(a tensor.TensorView[f64], b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64], method SolveMethod, cfg FactorConfig) !SolveReport {
	mut out := SolveReport{}
	solve_into_impl(a, b, mut dst, method, cfg, mut out)!
	return out
}

// solve allocates and returns a tensor.Tensor[f64] solving A * x = b via method.
pub fn solve(a tensor.TensorView[f64], b tensor.TensorView[f64], method SolveMethod, cfg FactorConfig) !tensor.Tensor[f64] {
	if method == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset solve method')
	}
	cfg.validate()!
	am, an := validate_view_2d(a)!
	br, bm, bn := validate_view_1d_or_2d(b)!
	if bm != am {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'incompatible b shape in solve')
	}
	mut out := if br == 1 {
		new_vector_zeros(an)!
	} else {
		new_matrix_zeros(an, bn, .row_major)!
	}
	mut ok := false
	defer {
		if !ok {
			out.destroy()
		}
	}
	mut mv := out.as_mut_view() or { return translate_tensor_error(err) }
	_ = solve_into(a, b, mut mv, method, cfg)!
	ok = true
	return out
}

// solve_least_squares allocates and returns the Householder QR least-squares solution
// minimizing ||A * x - b||_2 for full-rank m x n A (m >= n >= 1).
pub fn solve_least_squares(a tensor.TensorView[f64], b tensor.TensorView[f64], cfg FactorConfig) !tensor.Tensor[f64] {
	return solve(a, b, .qr, cfg)
}

// residual_l2 computes ||A * x - b||_2 (Frobenius norm for 2D multi-RHS) directly.
pub fn residual_l2(a tensor.TensorView[f64], x tensor.TensorView[f64], b tensor.TensorView[f64], nan_policy kernels.NanPolicy) !f64 {
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy')
	}
	am, an := validate_view_2d(a)!
	xr, xm, xn := validate_view_1d_or_2d(x)!
	br, bm, bn := validate_view_1d_or_2d(b)!
	if xr != br || xm != an || bm != am || xn != bn {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'incompatible shapes in residual_l2')
	}
	m := checked_dim_int(am)!
	n := checked_dim_int(an)!
	k := checked_dim_int(xn)!
	if nan_policy == .reject {
		for i in 0 .. m {
			for j in 0 .. n {
				av := a.at_2d(i64(i), i64(j)) or { return translate_tensor_error(err) }
				if !math.is_finite(av) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite A in residual_l2')
				}
			}
		}
		for i in 0 .. n {
			for col in 0 .. k {
				xv := if xr == 1 {
					x.at_1d(i64(i)) or { return translate_tensor_error(err) }
				} else {
					x.at_2d(i64(i), i64(col)) or { return translate_tensor_error(err) }
				}
				if !math.is_finite(xv) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite x in residual_l2')
				}
			}
		}
		for i in 0 .. m {
			for col in 0 .. k {
				bv := if br == 1 {
					b.at_1d(i64(i)) or { return translate_tensor_error(err) }
				} else {
					b.at_2d(i64(i), i64(col)) or { return translate_tensor_error(err) }
				}
				if !math.is_finite(bv) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite b in residual_l2')
				}
			}
		}
	}
	if m == 0 || k == 0 {
		return 0.0
	}
	total := checked_mul_dim(m, k)!
	mut stage := memory.buffer[f64](total) or { return translate_memory_error(err) }
	defer {
		stage.destroy()
	}
	mut scale := 0.0
	for i in 0 .. m {
		for col in 0 .. k {
			mut sum := 0.0
			for j in 0 .. n {
				av := a.at_2d(i64(i), i64(j)) or { return translate_tensor_error(err) }
				xj := if xr == 1 {
					x.at_1d(i64(j)) or { return translate_tensor_error(err) }
				} else {
					x.at_2d(i64(j), i64(col)) or { return translate_tensor_error(err) }
				}
				sum = math.fma(av, xj, sum)
			}
			bv := if br == 1 {
				b.at_1d(i64(i)) or { return translate_tensor_error(err) }
			} else {
				b.at_2d(i64(i), i64(col)) or { return translate_tensor_error(err) }
			}
			r := sum - bv
			if nan_policy == .reject && !math.is_finite(r) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite residual in residual_l2')
			}
			stage.set(i * k + col, r) or { return translate_memory_error(err) }
			ar := math.abs(r)
			if ar > scale || math.is_nan(ar) {
				scale = ar
			}
		}
	}
	if scale == 0.0 || !math.is_finite(scale) {
		return scale
	}
	mut sum_sq := 0.0
	for idx in 0 .. total {
		r := (stage.at(idx) or { return translate_memory_error(err) }) / scale
		sum_sq += r * r
	}
	res := scale * math.sqrt(sum_sq)
	if nan_policy == .reject && !math.is_finite(res) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite residual norm')
	}
	return res
}
