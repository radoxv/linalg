module linalg

import base.errors
import kernels
import math
import memory
import tensor

@[noinline]
fn mul_f64_unfused(a f64, b f64) f64 {
	return a * b
}

@[inline]
fn mul_add_f64(a f64, b f64, acc f64, mode kernels.FpMode) f64 {
	if mode == .strict {
		return math.fma(a, b, acc)
	}
	return mul_f64_unfused(a, b) + acc
}

fn checked_dim_int(n i64) !int {
	if n < 0 || n > i64(max_int) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'dimension exceeds max_int')
	}
	return int(n)
}

fn checked_mul_dim(a int, b int) !int {
	prod := memory.checked_mul_u64(u64(a), u64(b)) or { return translate_memory_error(err) }
	if prod > u64(max_int) || !memory.check_array_metadata_cap(int(prod), u64(sizeof(f64))) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'matrix element count exceeds capacity limit')
	}
	return int(prod)
}

fn validate_view_1d(v tensor.TensorView[f64]) !i64 {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized 1D view')
	}
	if !v.device().is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU view unsupported')
	}
	if v.rank() != 1 {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'expected 1D view')
	}
	return v.shape().dim(0) or { return translate_tensor_error(err) }
}

fn validate_view_2d(a tensor.TensorView[f64]) !(i64, i64) {
	if !a.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized 2D view')
	}
	if !a.device().is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU view unsupported')
	}
	if a.rank() != 2 {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'expected 2D view')
	}
	r := a.shape().dim(0) or { return translate_tensor_error(err) }
	c := a.shape().dim(1) or { return translate_tensor_error(err) }
	return r, c
}

fn validate_mut_view_1d(dst tensor.TensorMutView[f64]) !i64 {
	if !dst.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized 1D mutable view')
	}
	if !dst.device().is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU mutable view unsupported')
	}
	if dst.rank() != 1 {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'expected 1D mutable view')
	}
	return dst.shape().dim(0) or { return translate_tensor_error(err) }
}

fn validate_mut_view_2d(dst tensor.TensorMutView[f64]) !(i64, i64) {
	if !dst.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized 2D mutable view')
	}
	if !dst.device().is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU mutable view unsupported')
	}
	if dst.rank() != 2 {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'expected 2D mutable view')
	}
	r := dst.shape().dim(0) or { return translate_tensor_error(err) }
	c := dst.shape().dim(1) or { return translate_tensor_error(err) }
	return r, c
}

fn validate_view_1d_or_2d(v tensor.TensorView[f64]) !(int, i64, i64) {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	if !v.device().is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU view unsupported')
	}
	r := v.rank()
	if r == 1 {
		d0 := v.shape().dim(0) or { return translate_tensor_error(err) }
		return 1, d0, 1
	}
	if r == 2 {
		d0 := v.shape().dim(0) or { return translate_tensor_error(err) }
		d1 := v.shape().dim(1) or { return translate_tensor_error(err) }
		return 2, d0, d1
	}
	return errors.new_literal(err_shape_mismatch, .invalid_input, 'expected 1D or 2D view')
}

fn validate_mut_view_1d_or_2d(dst tensor.TensorMutView[f64]) !(int, i64, i64) {
	if !dst.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized mutable view')
	}
	if !dst.device().is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU mutable view unsupported')
	}
	r := dst.rank()
	if r == 1 {
		d0 := dst.shape().dim(0) or { return translate_tensor_error(err) }
		return 1, d0, 1
	}
	if r == 2 {
		d0 := dst.shape().dim(0) or { return translate_tensor_error(err) }
		d1 := dst.shape().dim(1) or { return translate_tensor_error(err) }
		return 2, d0, d1
	}
	return errors.new_literal(err_shape_mismatch, .invalid_input, 'expected 1D or 2D mutable view')
}

// dot computes the inner product of two equal-length 1D CPU views, delegating
// to tensor.dot_f64 under explicit FpMode and NanPolicy.
pub fn dot(a tensor.TensorView[f64], b tensor.TensorView[f64], mode kernels.FpMode, nan_policy kernels.NanPolicy) !f64 {
	return tensor.dot_f64(a, b, mode, nan_policy) or { return translate_tensor_error(err) }
}

// dot_compensated computes an Ogita-Rump-Oishi Dot2 inner product of two
// equal-length 1D CPU views via tensor.dot_compensated_f64.
pub fn dot_compensated(a tensor.TensorView[f64], b tensor.TensorView[f64], nan_policy kernels.NanPolicy) !f64 {
	return tensor.dot_compensated_f64(a, b, nan_policy) or { return translate_tensor_error(err) }
}

// vector_norm computes the l1, overflow-safe scaled l2, or linf norm of a 1D CPU view.
// Rejects .unset and .frobenius with err_invalid_policy.
pub fn vector_norm(v tensor.TensorView[f64], kind NormKind, nan_policy kernels.NanPolicy) !f64 {
	if kind == .unset || kind == .frobenius || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid norm kind or nan_policy for vector_norm')
	}
	n := validate_view_1d(v)!
	if n == 0 {
		return 0.0
	}
	match kind {
		.l1 {
			mut sum := 0.0
			for i := i64(0); i < n; i++ {
				val := v.at_1d(i) or { return translate_tensor_error(err) }
				if nan_policy == .reject && !math.is_finite(val) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite element in vector_norm')
				}
				sum += math.abs(val)
			}
			if nan_policy == .reject && !math.is_finite(sum) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite vector_norm result')
			}
			return sum
		}
		.linf {
			mut max_val := 0.0
			for i := i64(0); i < n; i++ {
				val := v.at_1d(i) or { return translate_tensor_error(err) }
				if nan_policy == .reject && !math.is_finite(val) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite element in vector_norm')
				}
				av := math.abs(val)
				if av > max_val || math.is_nan(av) {
					max_val = av
				}
			}
			if nan_policy == .reject && !math.is_finite(max_val) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite vector_norm result')
			}
			return max_val
		}
		.l2 {
			mut scale := 0.0
			for i := i64(0); i < n; i++ {
				val := v.at_1d(i) or { return translate_tensor_error(err) }
				if nan_policy == .reject && !math.is_finite(val) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite element in vector_norm')
				}
				av := math.abs(val)
				if av > scale || math.is_nan(av) {
					scale = av
				}
			}
			if scale == 0.0 || !math.is_finite(scale) {
				return scale
			}
			mut sum_sq := 0.0
			for i := i64(0); i < n; i++ {
				val := v.at_1d(i) or { return translate_tensor_error(err) }
				r := val / scale
				sum_sq += r * r
			}
			res := scale * math.sqrt(sum_sq)
			if nan_policy == .reject && !math.is_finite(res) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite vector_norm result')
			}
			return res
		}
		else {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unsupported vector norm kind')
		}
	}
}

// matrix_norm computes the l1 (max column sum), linf (max row sum), or
// overflow-safe Frobenius norm of a 2D CPU view. Rejects .unset and .l2.
pub fn matrix_norm(a tensor.TensorView[f64], kind NormKind, nan_policy kernels.NanPolicy) !f64 {
	if kind == .unset || kind == .l2 || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid norm kind or nan_policy for matrix_norm')
	}
	m, n := validate_view_2d(a)!
	if m == 0 || n == 0 {
		return 0.0
	}
	match kind {
		.l1 {
			mut max_col := 0.0
			for j := i64(0); j < n; j++ {
				mut col_sum := 0.0
				for i := i64(0); i < m; i++ {
					val := a.at_2d(i, j) or { return translate_tensor_error(err) }
					if nan_policy == .reject && !math.is_finite(val) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite element in matrix_norm')
					}
					col_sum += math.abs(val)
				}
				if nan_policy == .reject && !math.is_finite(col_sum) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite column sum in matrix_norm')
				}
				if col_sum > max_col || math.is_nan(col_sum) {
					max_col = col_sum
				}
			}
			return max_col
		}
		.linf {
			mut max_row := 0.0
			for i := i64(0); i < m; i++ {
				mut row_sum := 0.0
				for j := i64(0); j < n; j++ {
					val := a.at_2d(i, j) or { return translate_tensor_error(err) }
					if nan_policy == .reject && !math.is_finite(val) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite element in matrix_norm')
					}
					row_sum += math.abs(val)
				}
				if nan_policy == .reject && !math.is_finite(row_sum) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in matrix_norm')
				}
				if row_sum > max_row || math.is_nan(row_sum) {
					max_row = row_sum
				}
			}
			return max_row
		}
		.frobenius {
			mut scale := 0.0
			for i := i64(0); i < m; i++ {
				for j := i64(0); j < n; j++ {
					val := a.at_2d(i, j) or { return translate_tensor_error(err) }
					if nan_policy == .reject && !math.is_finite(val) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite element in matrix_norm')
					}
					av := math.abs(val)
					if av > scale || math.is_nan(av) {
						scale = av
					}
				}
			}
			if scale == 0.0 || !math.is_finite(scale) {
				return scale
			}
			mut sum_sq := 0.0
			for i := i64(0); i < m; i++ {
				for j := i64(0); j < n; j++ {
					val := a.at_2d(i, j) or { return translate_tensor_error(err) }
					r := val / scale
					sum_sq += r * r
				}
			}
			res := scale * math.sqrt(sum_sq)
			if nan_policy == .reject && !math.is_finite(res) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite matrix_norm result')
			}
			return res
		}
		else {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unsupported matrix norm kind')
		}
	}
}

// gemv_into computes dst = alpha * op(a) * x + beta * dst for 2D view a and 1D views x and dst.
// When beta == 0.0, existing dst entries are not read. Requires dst strictly disjoint from a and x.
// Error-atomic on any rejection.
pub fn gemv_into(a tensor.TensorView[f64], x tensor.TensorView[f64], mut dst tensor.TensorMutView[f64], trans TransposeOp, alpha f64, beta f64, mode kernels.FpMode, nan_policy kernels.NanPolicy) ! {
	if trans == .unset || mode == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset policy in gemv_into')
	}
	if nan_policy == .reject && (!math.is_finite(alpha) || !math.is_finite(beta)) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite alpha or beta in gemv_into')
	}
	m, n := validate_view_2d(a)!
	x_len := validate_view_1d(x)!
	dst_len := validate_mut_view_1d(dst)!
	eff_rows := if trans == .no_trans { m } else { n }
	eff_cols := if trans == .no_trans { n } else { m }
	if x_len != eff_cols || dst_len != eff_rows {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'incompatible dimensions in gemv_into')
	}
	dst_v := dst.as_view() or { return translate_tensor_error(err) }
	if tensor.views_overlap(dst_v, a) || tensor.views_overlap(dst_v, x) {
		return errors.new_literal(err_overlap_denied, .conflict, 'dst overlaps input view in gemv_into')
	}
	if eff_rows == 0 {
		if nan_policy == .reject {
			for j := i64(0); j < x_len; j++ {
				xv := x.at_1d(j) or { return translate_tensor_error(err) }
				if !math.is_finite(xv) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite x in gemv_into')
				}
			}
		}
		return
	}
	rows_i := checked_dim_int(eff_rows)!
	mut stage := memory.buffer[f64](rows_i) or { return translate_memory_error(err) }
	defer {
		stage.destroy()
	}
	if nan_policy == .reject {
		for j := i64(0); j < eff_cols; j++ {
			xv := x.at_1d(j) or { return translate_tensor_error(err) }
			if !math.is_finite(xv) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite x in gemv_into')
			}
		}
	}
	for i := i64(0); i < eff_rows; i++ {
		mut acc := 0.0
		for j := i64(0); j < eff_cols; j++ {
			av := if trans == .no_trans {
				a.at_2d(i, j) or { return translate_tensor_error(err) }
			} else {
				a.at_2d(j, i) or { return translate_tensor_error(err) }
			}
			if nan_policy == .reject && !math.is_finite(av) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite matrix entry in gemv_into')
			}
			xv := x.at_1d(j) or { return translate_tensor_error(err) }
			acc = mul_add_f64(av, xv, acc, mode)
		}
		mut val := mul_f64_unfused(alpha, acc)
		if beta != 0.0 {
			dv := dst_v.at_1d(i) or { return translate_tensor_error(err) }
			if nan_policy == .reject && !math.is_finite(dv) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite dst entry in gemv_into')
			}
			val = mul_add_f64(beta, dv, val, mode)
		}
		if nan_policy == .reject && !math.is_finite(val) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite output in gemv_into')
		}
		stage.set(int(i), val) or { return translate_memory_error(err) }
	}
	for i := i64(0); i < eff_rows; i++ {
		val := stage.at(int(i)) or { return translate_memory_error(err) }
		dst.set_1d(i, val) or { return translate_tensor_error(err) }
	}
}

// gemm_into computes cache-blocked dst = alpha * op(a) * op(b) + beta * dst over 2D CPU views.
// When beta == 0.0, existing dst entries are not read. Requires dst strictly disjoint from a and b.
// Error-atomic on any rejection.
pub fn gemm_into(a tensor.TensorView[f64], b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64], cfg GemmConfig) ! {
	cfg.validate()!
	am, an := validate_view_2d(a)!
	bm, bn := validate_view_2d(b)!
	dm, dn := validate_mut_view_2d(dst)!
	m := if cfg.trans_a == .no_trans { am } else { an }
	k := if cfg.trans_a == .no_trans { an } else { am }
	kb := if cfg.trans_b == .no_trans { bm } else { bn }
	n := if cfg.trans_b == .no_trans { bn } else { bm }
	if k != kb || dm != m || dn != n {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'incompatible matrix dimensions in gemm_into')
	}
	dst_v := dst.as_view() or { return translate_tensor_error(err) }
	if tensor.views_overlap(dst_v, a) || tensor.views_overlap(dst_v, b) {
		return errors.new_literal(err_overlap_denied, .conflict, 'dst overlaps input view in gemm_into')
	}
	if m == 0 || n == 0 {
		return
	}
	mi := checked_dim_int(m)!
	ni := checked_dim_int(n)!
	total := checked_mul_dim(mi, ni)!
	mut stage := memory.buffer[f64](total) or { return translate_memory_error(err) }
	defer {
		stage.destroy()
	}
	if cfg.beta != 0.0 && cfg.nan_policy == .reject {
		for i := i64(0); i < m; i++ {
			for j := i64(0); j < n; j++ {
				dv := dst_v.at_2d(i, j) or { return translate_tensor_error(err) }
				if !math.is_finite(dv) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite dst entry in gemm_into')
				}
			}
		}
	}
	stage.fill(0.0) or { return translate_memory_error(err) }
	if k > 0 {
		if cfg.nan_policy == .reject {
			for i := i64(0); i < am; i++ {
				for j := i64(0); j < an; j++ {
					av := a.at_2d(i, j) or { return translate_tensor_error(err) }
					if !math.is_finite(av) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite entry in A')
					}
				}
			}
			for i := i64(0); i < bm; i++ {
				for j := i64(0); j < bn; j++ {
					bv := b.at_2d(i, j) or { return translate_tensor_error(err) }
					if !math.is_finite(bv) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite entry in B')
					}
				}
			}
		}
		if cfg.alpha != 0.0 {
			bs := i64(cfg.block_size)
			for i0 := i64(0); i0 < m; i0 += bs {
				i1 := if i0 + bs < m { i0 + bs } else { m }
				for p0 := i64(0); p0 < k; p0 += bs {
					p1 := if p0 + bs < k { p0 + bs } else { k }
					for j0 := i64(0); j0 < n; j0 += bs {
						j1 := if j0 + bs < n { j0 + bs } else { n }
						for i := i0; i < i1; i++ {
							row_off := int(i) * ni
							for p := p0; p < p1; p++ {
								av := if cfg.trans_a == .no_trans {
									a.at_2d(i, p) or { return translate_tensor_error(err) }
								} else {
									a.at_2d(p, i) or { return translate_tensor_error(err) }
								}
								for j := j0; j < j1; j++ {
									bv := if cfg.trans_b == .no_trans {
										b.at_2d(p, j) or { return translate_tensor_error(err) }
									} else {
										b.at_2d(j, p) or { return translate_tensor_error(err) }
									}
									idx := row_off + int(j)
									cur := stage.at(idx) or { return translate_memory_error(err) }
									next := mul_add_f64(av, bv, cur, cfg.fp_mode)
									stage.set(idx, next) or { return translate_memory_error(err) }
								}
							}
						}
					}
				}
			}
		}
	}
	for i := i64(0); i < m; i++ {
		row_off := int(i) * ni
		for j := i64(0); j < n; j++ {
			idx := row_off + int(j)
			prod := stage.at(idx) or { return translate_memory_error(err) }
			mut val := if cfg.alpha == 0.0 { 0.0 } else { mul_f64_unfused(cfg.alpha, prod) }
			if cfg.beta != 0.0 {
				dv := dst_v.at_2d(i, j) or { return translate_tensor_error(err) }
				val = mul_add_f64(cfg.beta, dv, val, cfg.fp_mode)
			}
			if cfg.nan_policy == .reject && !math.is_finite(val) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite output in gemm_into')
			}
			stage.set(idx, val) or { return translate_memory_error(err) }
		}
	}
	for i := i64(0); i < m; i++ {
		row_off := int(i) * ni
		for j := i64(0); j < n; j++ {
			val := stage.at(row_off + int(j)) or { return translate_memory_error(err) }
			dst.set_2d(i, j, val) or { return translate_tensor_error(err) }
		}
	}
}

// gemm allocates and returns a new 2D tensor.Tensor[f64] containing alpha * op(a) * op(b).
// Fails closed with err_invalid_policy if cfg.beta != 0.0 (no initial destination C exists).
pub fn gemm(a tensor.TensorView[f64], b tensor.TensorView[f64], cfg GemmConfig, order tensor.MemoryOrder) !tensor.Tensor[f64] {
	cfg.validate()!
	if cfg.beta != 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'allocating gemm requires cfg.beta == 0.0')
	}
	am, an := validate_view_2d(a)!
	bm, bn := validate_view_2d(b)!
	m := if cfg.trans_a == .no_trans { am } else { an }
	k := if cfg.trans_a == .no_trans { an } else { am }
	kb := if cfg.trans_b == .no_trans { bm } else { bn }
	n := if cfg.trans_b == .no_trans { bn } else { bm }
	if k != kb {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'incompatible matrix dimensions in gemm')
	}
	mut out := new_matrix_zeros(m, n, order)!
	mut ok := false
	defer {
		if !ok {
			out.destroy()
		}
	}
	mut mv := out.as_mut_view() or { return translate_tensor_error(err) }
	gemm_into(a, b, mut mv, cfg)!
	ok = true
	return out
}

// trsv_into solves op(T) * dst = b for a square 2D triangular view a and 1D views b and dst.
// When diag == .unit, stored diagonal entries of a are ignored (treated as 1.0).
// Requires dst strictly disjoint from a and b. Fails closed on singular diagonal entries
// without mutating dst.
pub fn trsv_into(a tensor.TensorView[f64], b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64], tri TriangularKind, diag DiagonalKind, trans TransposeOp, cfg FactorConfig) ! {
	cfg.validate()!
	if tri == .unset || diag == .unset || trans == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset triangular, diagonal, or transpose policy in trsv_into')
	}
	m, n := validate_view_2d(a)!
	bn := validate_view_1d(b)!
	dn := validate_mut_view_1d(dst)!
	if m != n || n <= 0 || bn != n || dn != n {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'incompatible dimensions in trsv_into')
	}
	dst_v := dst.as_view() or { return translate_tensor_error(err) }
	if tensor.views_overlap(dst_v, a) || tensor.views_overlap(dst_v, b) {
		return errors.new_literal(err_overlap_denied, .conflict, 'dst overlaps input view in trsv_into')
	}
	// Compute ||T||_inf and validate finiteness strictly over the referenced triangle,
	// ignoring the unreferenced triangle and ignoring stored diagonal entries when diag == .unit.
	mut s := 0.0
	for i := i64(0); i < n; i++ {
		mut row_sum := if diag == .unit { 1.0 } else { 0.0 }
		j_start := if tri == .lower { i64(0) } else { i }
		j_end := if tri == .lower { i + 1 } else { n }
		for j := j_start; j < j_end; j++ {
			if i == j && diag == .unit {
				continue
			}
			av := a.at_2d(i, j) or { return translate_tensor_error(err) }
			if cfg.nan_policy == .reject && !math.is_finite(av) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite triangular entry in trsv_into')
			}
			row_sum += math.abs(av)
		}
		if cfg.nan_policy == .reject && !math.is_finite(row_sum) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row norm in trsv_into')
		}
		if row_sum > s {
			s = row_sum
		}
	}
	if cfg.nan_policy == .reject {
		for i := i64(0); i < n; i++ {
			bv := b.at_1d(i) or { return translate_tensor_error(err) }
			if !math.is_finite(bv) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite b entry in trsv_into')
			}
		}
	}
	if diag == .non_unit {
		if s == 0.0 {
			return errors.new_literal(err_singular_matrix, .invalid_input, 'zero matrix in trsv_into')
		}
		thresh := cfg.pivot_tol * s
		for i := i64(0); i < n; i++ {
			d := a.at_2d(i, i) or { return translate_tensor_error(err) }
			if math.abs(d) <= thresh {
				return errors.new_literal(err_singular_matrix, .invalid_input, 'singular diagonal in trsv_into')
			}
		}
	}
	ni := checked_dim_int(n)!
	mut stage := memory.buffer[f64](ni) or { return translate_memory_error(err) }
	defer {
		stage.destroy()
	}
	is_lower := (tri == .lower && trans == .no_trans) || (tri == .upper && trans == .trans)
	if is_lower {
		for i := i64(0); i < n; i++ {
			mut sum := 0.0
			for j := i64(0); j < i; j++ {
				aij := if trans == .no_trans {
					a.at_2d(i, j) or { return translate_tensor_error(err) }
				} else {
					a.at_2d(j, i) or { return translate_tensor_error(err) }
				}
				xj := stage.at(int(j)) or { return translate_memory_error(err) }
				sum = mul_add_f64(aij, xj, sum, cfg.fp_mode)
			}
			rhs := (b.at_1d(i) or { return translate_tensor_error(err) }) - sum
			xi := if diag == .unit {
				rhs
			} else {
				rhs / (a.at_2d(i, i) or { return translate_tensor_error(err) })
			}
			if cfg.nan_policy == .reject && !math.is_finite(xi) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite solution in trsv_into')
			}
			stage.set(int(i), xi) or { return translate_memory_error(err) }
		}
	} else {
		for i := n - 1; i >= 0; i-- {
			mut sum := 0.0
			for j := i + 1; j < n; j++ {
				aij := if trans == .no_trans {
					a.at_2d(i, j) or { return translate_tensor_error(err) }
				} else {
					a.at_2d(j, i) or { return translate_tensor_error(err) }
				}
				xj := stage.at(int(j)) or { return translate_memory_error(err) }
				sum = mul_add_f64(aij, xj, sum, cfg.fp_mode)
			}
			rhs := (b.at_1d(i) or { return translate_tensor_error(err) }) - sum
			xi := if diag == .unit {
				rhs
			} else {
				rhs / (a.at_2d(i, i) or { return translate_tensor_error(err) })
			}
			if cfg.nan_policy == .reject && !math.is_finite(xi) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite solution in trsv_into')
			}
			stage.set(int(i), xi) or { return translate_memory_error(err) }
		}
	}
	for i := i64(0); i < n; i++ {
		val := stage.at(int(i)) or { return translate_memory_error(err) }
		dst.set_1d(i, val) or { return translate_tensor_error(err) }
	}
}
