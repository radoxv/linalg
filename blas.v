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

const gemm_mr = 4
const gemm_nr = 4
const gemm_mc = 64
const gemm_kc = 256
const gemm_nc = 256

struct MatrixAccess {
	ptr        &f64 = unsafe { nil }
	row_stride int
	col_stride int
	direct     bool
}

fn resolve_matrix_access(v tensor.TensorView[f64], rows i64, cols i64) !MatrixAccess {
	if rows <= 0 || cols <= 0 {
		return MatrixAccess{}
	}
	if v.is_c_contiguous() {
		mv := v.as_memory_view() or { return translate_tensor_error(err) }
		return MatrixAccess{
			ptr:        unsafe { &f64(mv.raw_ptr()) }
			row_stride: int(cols)
			col_stride: 1
			direct:     true
		}
	}
	if v.is_f_contiguous() {
		vt := v.transpose_2d() or { return translate_tensor_error(err) }
		mv := vt.as_memory_view() or { return translate_tensor_error(err) }
		return MatrixAccess{
			ptr:        unsafe { &f64(mv.raw_ptr()) }
			row_stride: 1
			col_stride: int(rows)
			direct:     true
		}
	}
	return MatrixAccess{}
}

fn check_view_2d_finite(v tensor.TensorView[f64], rows i64, cols i64, acc MatrixAccess, msg string) ! {
	if acc.direct {
		total := int(rows) * int(cols)
		unsafe {
			for idx := 0; idx < total; idx++ {
				if !math.is_finite(acc.ptr[idx]) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, msg)
				}
			}
		}
		return
	}
	for i := i64(0); i < rows; i++ {
		for j := i64(0); j < cols; j++ {
			val := v.at_2d(i, j) or { return translate_tensor_error(err) }
			if !math.is_finite(val) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, msg)
			}
		}
	}
}

fn pack_a_panel(a tensor.TensorView[f64], acc MatrixAccess, trans TransposeOp, ic int, pc int, mc int, kc int, pack_ptr voidptr) ! {
	if acc.direct {
		rs := if trans == .no_trans { acc.row_stride } else { acc.col_stride }
		cs := if trans == .no_trans { acc.col_stride } else { acc.row_stride }
		unsafe {
			base := acc.ptr + ic * rs + pc * cs
			mut pack := &f64(pack_ptr)
			mut p_off := 0
			mut i := 0
			if cs == 1 {
				for mc - i >= 4 {
					r0 := base + i * rs
					r1 := base + (i + 1) * rs
					r2 := base + (i + 2) * rs
					r3 := base + (i + 3) * rs
					for p := 0; p < kc; p++ {
						pack[p_off] = r0[p]
						pack[p_off + 1] = r1[p]
						pack[p_off + 2] = r2[p]
						pack[p_off + 3] = r3[p]
						p_off += 4
					}
					i += 4
				}
				if i < mc {
					rem := mc - i
					for p := 0; p < kc; p++ {
						for r := 0; r < rem; r++ {
							pack[p_off + r] = base[(i + r) * rs + p]
						}
						for r := rem; r < 4; r++ {
							pack[p_off + r] = 0.0
						}
						p_off += 4
					}
				}
			} else if rs == 1 {
				for mc - i >= 4 {
					for p := 0; p < kc; p++ {
						col := base + p * cs + i
						pack[p_off] = col[0]
						pack[p_off + 1] = col[1]
						pack[p_off + 2] = col[2]
						pack[p_off + 3] = col[3]
						p_off += 4
					}
					i += 4
				}
				if i < mc {
					rem := mc - i
					for p := 0; p < kc; p++ {
						col := base + p * cs + i
						for r := 0; r < rem; r++ {
							pack[p_off + r] = col[r]
						}
						for r := rem; r < 4; r++ {
							pack[p_off + r] = 0.0
						}
						p_off += 4
					}
				}
			} else {
				for i < mc {
					rem := if mc - i >= 4 { 4 } else { mc - i }
					for p := 0; p < kc; p++ {
						for r := 0; r < rem; r++ {
							pack[p_off + r] = base[(i + r) * rs + p * cs]
						}
						for r := rem; r < 4; r++ {
							pack[p_off + r] = 0.0
						}
						p_off += 4
					}
					i += rem
				}
			}
		}
		return
	}
	unsafe {
		mut pack := &f64(pack_ptr)
		mut p_off := 0
		mut i := 0
		for i < mc {
			rem := if mc - i >= 4 { 4 } else { mc - i }
			for p := 0; p < kc; p++ {
				for r := 0; r < rem; r++ {
					val := if trans == .no_trans {
						a.at_2d(i64(ic + i + r), i64(pc + p)) or { return translate_tensor_error(err) }
					} else {
						a.at_2d(i64(pc + p), i64(ic + i + r)) or { return translate_tensor_error(err) }
					}
					pack[p_off + r] = val
				}
				for r := rem; r < 4; r++ {
					pack[p_off + r] = 0.0
				}
				p_off += 4
			}
			i += rem
		}
	}
}

fn pack_b_panel(b tensor.TensorView[f64], acc MatrixAccess, trans TransposeOp, pc int, jc int, kc int, nc int, pack_ptr voidptr) ! {
	if acc.direct {
		rs := if trans == .no_trans { acc.row_stride } else { acc.col_stride }
		cs := if trans == .no_trans { acc.col_stride } else { acc.row_stride }
		unsafe {
			base := acc.ptr + pc * rs + jc * cs
			mut pack := &f64(pack_ptr)
			mut p_off := 0
			mut j := 0
			if cs == 1 {
				for nc - j >= 4 {
					for p := 0; p < kc; p++ {
						row := base + p * rs + j
						pack[p_off] = row[0]
						pack[p_off + 1] = row[1]
						pack[p_off + 2] = row[2]
						pack[p_off + 3] = row[3]
						p_off += 4
					}
					j += 4
				}
				if j < nc {
					rem := nc - j
					for p := 0; p < kc; p++ {
						row := base + p * rs + j
						for c := 0; c < rem; c++ {
							pack[p_off + c] = row[c]
						}
						for c := rem; c < 4; c++ {
							pack[p_off + c] = 0.0
						}
						p_off += 4
					}
				}
			} else if rs == 1 {
				for nc - j >= 4 {
					c0 := base + j * cs
					c1 := base + (j + 1) * cs
					c2 := base + (j + 2) * cs
					c3 := base + (j + 3) * cs
					for p := 0; p < kc; p++ {
						pack[p_off] = c0[p]
						pack[p_off + 1] = c1[p]
						pack[p_off + 2] = c2[p]
						pack[p_off + 3] = c3[p]
						p_off += 4
					}
					j += 4
				}
				if j < nc {
					rem := nc - j
					for p := 0; p < kc; p++ {
						for c := 0; c < rem; c++ {
							pack[p_off + c] = base[(j + c) * cs + p]
						}
						for c := rem; c < 4; c++ {
							pack[p_off + c] = 0.0
						}
						p_off += 4
					}
				}
			} else {
				for j < nc {
					rem := if nc - j >= 4 { 4 } else { nc - j }
					for p := 0; p < kc; p++ {
						for c := 0; c < rem; c++ {
							pack[p_off + c] = base[p * rs + (j + c) * cs]
						}
						for c := rem; c < 4; c++ {
							pack[p_off + c] = 0.0
						}
						p_off += 4
					}
					j += rem
				}
			}
		}
		return
	}
	unsafe {
		mut pack := &f64(pack_ptr)
		mut p_off := 0
		mut j := 0
		for j < nc {
			rem := if nc - j >= 4 { 4 } else { nc - j }
			for p := 0; p < kc; p++ {
				for c := 0; c < rem; c++ {
					val := if trans == .no_trans {
						b.at_2d(i64(pc + p), i64(jc + j + c)) or { return translate_tensor_error(err) }
					} else {
						b.at_2d(i64(jc + j + c), i64(pc + p)) or { return translate_tensor_error(err) }
					}
					pack[p_off + c] = val
				}
				for c := rem; c < 4; c++ {
					pack[p_off + c] = 0.0
				}
				p_off += 4
			}
			j += rem
		}
	}
}

fn gemm_ukernel_4x4_strict(kc int, pa &f64, pb &f64, c_ptr voidptr, ldc int, mr int, nr int) {
	unsafe {
		mut c := &f64(c_ptr)
		if mr == 4 && nr == 4 {
			mut c0 := c
			mut c1 := c + ldc
			mut c2 := c + 2 * ldc
			mut c3 := c + 3 * ldc
			mut c00 := c0[0]
			mut c01 := c0[1]
			mut c02 := c0[2]
			mut c03 := c0[3]
			mut c10 := c1[0]
			mut c11 := c1[1]
			mut c12 := c1[2]
			mut c13 := c1[3]
			mut c20 := c2[0]
			mut c21 := c2[1]
			mut c22 := c2[2]
			mut c23 := c2[3]
			mut c30 := c3[0]
			mut c31 := c3[1]
			mut c32 := c3[2]
			mut c33 := c3[3]
			for p := 0; p < kc; p++ {
				po := p * 4
				a0 := pa[po]
				a1 := pa[po + 1]
				a2 := pa[po + 2]
				a3 := pa[po + 3]
				b0 := pb[po]
				b1 := pb[po + 1]
				b2 := pb[po + 2]
				b3 := pb[po + 3]
				c00 = math.fma(a0, b0, c00)
				c01 = math.fma(a0, b1, c01)
				c02 = math.fma(a0, b2, c02)
				c03 = math.fma(a0, b3, c03)
				c10 = math.fma(a1, b0, c10)
				c11 = math.fma(a1, b1, c11)
				c12 = math.fma(a1, b2, c12)
				c13 = math.fma(a1, b3, c13)
				c20 = math.fma(a2, b0, c20)
				c21 = math.fma(a2, b1, c21)
				c22 = math.fma(a2, b2, c22)
				c23 = math.fma(a2, b3, c23)
				c30 = math.fma(a3, b0, c30)
				c31 = math.fma(a3, b1, c31)
				c32 = math.fma(a3, b2, c32)
				c33 = math.fma(a3, b3, c33)
			}
			c0[0] = c00
			c0[1] = c01
			c0[2] = c02
			c0[3] = c03
			c1[0] = c10
			c1[1] = c11
			c1[2] = c12
			c1[3] = c13
			c2[0] = c20
			c2[1] = c21
			c2[2] = c22
			c2[3] = c23
			c3[0] = c30
			c3[1] = c31
			c3[2] = c32
			c3[3] = c33
			return
		}
		for r := 0; r < mr; r++ {
			for col := 0; col < nr; col++ {
				mut acc := c[r * ldc + col]
				for p := 0; p < kc; p++ {
					acc = math.fma(pa[p * 4 + r], pb[p * 4 + col], acc)
				}
				c[r * ldc + col] = acc
			}
		}
	}
}

fn gemm_ukernel_4x4_approx(kc int, pa &f64, pb &f64, c_ptr voidptr, ldc int, mr int, nr int) {
	unsafe {
		mut c := &f64(c_ptr)
		if mr == 4 && nr == 4 {
			mut c0 := c
			mut c1 := c + ldc
			mut c2 := c + 2 * ldc
			mut c3 := c + 3 * ldc
			mut c00 := c0[0]
			mut c01 := c0[1]
			mut c02 := c0[2]
			mut c03 := c0[3]
			mut c10 := c1[0]
			mut c11 := c1[1]
			mut c12 := c1[2]
			mut c13 := c1[3]
			mut c20 := c2[0]
			mut c21 := c2[1]
			mut c22 := c2[2]
			mut c23 := c2[3]
			mut c30 := c3[0]
			mut c31 := c3[1]
			mut c32 := c3[2]
			mut c33 := c3[3]
			for p := 0; p < kc; p++ {
				po := p * 4
				a0 := pa[po]
				a1 := pa[po + 1]
				a2 := pa[po + 2]
				a3 := pa[po + 3]
				b0 := pb[po]
				b1 := pb[po + 1]
				b2 := pb[po + 2]
				b3 := pb[po + 3]
				c00 += a0 * b0
				c01 += a0 * b1
				c02 += a0 * b2
				c03 += a0 * b3
				c10 += a1 * b0
				c11 += a1 * b1
				c12 += a1 * b2
				c13 += a1 * b3
				c20 += a2 * b0
				c21 += a2 * b1
				c22 += a2 * b2
				c23 += a2 * b3
				c30 += a3 * b0
				c31 += a3 * b1
				c32 += a3 * b2
				c33 += a3 * b3
			}
			c0[0] = c00
			c0[1] = c01
			c0[2] = c02
			c0[3] = c03
			c1[0] = c10
			c1[1] = c11
			c1[2] = c12
			c1[3] = c13
			c2[0] = c20
			c2[1] = c21
			c2[2] = c22
			c2[3] = c23
			c3[0] = c30
			c3[1] = c31
			c3[2] = c32
			c3[3] = c33
			return
		}
		for r := 0; r < mr; r++ {
			for col := 0; col < nr; col++ {
				mut acc := c[r * ldc + col]
				for p := 0; p < kc; p++ {
					acc += pa[p * 4 + r] * pb[p * 4 + col]
				}
				c[r * ldc + col] = acc
			}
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
	acc := resolve_matrix_access(a, m, n)!
	match kind {
		.l1 {
			mut max_col := 0.0
			if acc.direct {
				mi := int(m)
				ni := int(n)
				rs := acc.row_stride
				cs := acc.col_stride
				unsafe {
					for j := 0; j < ni; j++ {
						mut col_sum := 0.0
						for i := 0; i < mi; i++ {
							val := acc.ptr[i * rs + j * cs]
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
				}
				return max_col
			}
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
			if acc.direct {
				mi := int(m)
				ni := int(n)
				rs := acc.row_stride
				cs := acc.col_stride
				unsafe {
					for i := 0; i < mi; i++ {
						mut row_sum := 0.0
						for j := 0; j < ni; j++ {
							val := acc.ptr[i * rs + j * cs]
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
				}
				return max_row
			}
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
			if acc.direct {
				mi := int(m)
				ni := int(n)
				rs := acc.row_stride
				cs := acc.col_stride
				unsafe {
					for i := 0; i < mi; i++ {
						for j := 0; j < ni; j++ {
							val := acc.ptr[i * rs + j * cs]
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
					// Traverse in logical row-major order so Frobenius rounding is independent of C/F storage order.
					mut sum_sq := 0.0
					for i := 0; i < mi; i++ {
						for j := 0; j < ni; j++ {
							r := acc.ptr[i * rs + j * cs] / scale
							sum_sq += r * r
						}
					}
					res := scale * math.sqrt(sum_sq)
					if nan_policy == .reject && !math.is_finite(res) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite matrix_norm result')
					}
					return res
				}
			}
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

// gemm_into computes cache-blocked dst = alpha * op(a) * op(b) + beta * dst over 2D CPU views
// using packed L1/L2 panels and a register-blocked 4x4 microkernel.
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
		if cfg.nan_policy == .reject {
			if am > 0 && an > 0 {
				a_acc := resolve_matrix_access(a, am, an)!
				check_view_2d_finite(a, am, an, a_acc, 'non-finite entry in A')!
			}
			if bm > 0 && bn > 0 {
				b_acc := resolve_matrix_access(b, bm, bn)!
				check_view_2d_finite(b, bm, bn, b_acc, 'non-finite entry in B')!
			}
		}
		return
	}
	mi := checked_dim_int(m)!
	ni := checked_dim_int(n)!
	ki := checked_dim_int(k)!
	total := checked_mul_dim(mi, ni)!
	dst_acc := if cfg.beta != 0.0 {
		resolve_matrix_access(dst_v, m, n)!
	} else {
		MatrixAccess{}
	}
	if cfg.beta != 0.0 && cfg.nan_policy == .reject {
		check_view_2d_finite(dst_v, m, n, dst_acc, 'non-finite dst entry in gemm_into')!
	}
	mut a_acc := MatrixAccess{}
	mut b_acc := MatrixAccess{}
	if ki > 0 {
		a_acc = resolve_matrix_access(a, am, an)!
		b_acc = resolve_matrix_access(b, bm, bn)!
		if cfg.nan_policy == .reject {
			check_view_2d_finite(a, am, an, a_acc, 'non-finite entry in A')!
			check_view_2d_finite(b, bm, bn, b_acc, 'non-finite entry in B')!
		}
	}
	mut stage := memory.buffer[f64](total) or { return translate_memory_error(err) }
	defer {
		stage.destroy()
	}
	stage.fill(0.0) or { return translate_memory_error(err) }
	mut stage_mv := stage.as_mut_view() or { return translate_memory_error(err) }
	stage_ptr := unsafe { stage_mv.raw_mut_ptr() }
	if ki > 0 && cfg.alpha != 0.0 {
		mc_cap := if mi < gemm_mc { mi } else { gemm_mc }
		kc_cap := if ki < gemm_kc { ki } else { gemm_kc }
		nc_cap := if ni < gemm_nc { ni } else { gemm_nc }
		pa_rows := ((mc_cap + gemm_mr - 1) / gemm_mr) * gemm_mr
		pb_cols := ((nc_cap + gemm_nr - 1) / gemm_nr) * gemm_nr
		pa_len := checked_mul_dim(pa_rows, kc_cap)!
		pb_len := checked_mul_dim(pb_cols, kc_cap)!
		mut pa_buf := memory.buffer[f64](pa_len) or { return translate_memory_error(err) }
		defer {
			pa_buf.destroy()
		}
		mut pb_buf := memory.buffer[f64](pb_len) or { return translate_memory_error(err) }
		defer {
			pb_buf.destroy()
		}
		mut pa_mv := pa_buf.as_mut_view() or { return translate_memory_error(err) }
		mut pb_mv := pb_buf.as_mut_view() or { return translate_memory_error(err) }
		pa_raw := unsafe { pa_mv.raw_mut_ptr() }
		pb_raw := unsafe { pb_mv.raw_mut_ptr() }
		is_strict := cfg.fp_mode == .strict
		for jc := 0; jc < ni; {
			nc := if ni - jc < nc_cap { ni - jc } else { nc_cap }
			for pc := 0; pc < ki; {
				kc := if ki - pc < kc_cap { ki - pc } else { kc_cap }
				pack_b_panel(b, b_acc, cfg.trans_b, pc, jc, kc, nc, pb_raw)!
				for ic := 0; ic < mi; {
					mc := if mi - ic < mc_cap { mi - ic } else { mc_cap }
					pack_a_panel(a, a_acc, cfg.trans_a, ic, pc, mc, kc, pa_raw)!
					unsafe {
						pa := &f64(pa_raw)
						pb := &f64(pb_raw)
						st := &f64(stage_ptr)
						for jr := 0; jr < nc; {
							nr := if nc - jr < gemm_nr { nc - jr } else { gemm_nr }
							pb_panel := pb + (jr / gemm_nr) * gemm_nr * kc
							for ir := 0; ir < mc; {
								mr := if mc - ir < gemm_mr { mc - ir } else { gemm_mr }
								pa_panel := pa + (ir / gemm_mr) * gemm_mr * kc
								c_tile := voidptr(st + (ic + ir) * ni + (jc + jr))
								if is_strict {
									gemm_ukernel_4x4_strict(kc, pa_panel, pb_panel, c_tile, ni, mr, nr)
								} else {
									gemm_ukernel_4x4_approx(kc, pa_panel, pb_panel, c_tile, ni, mr, nr)
								}
								ir += mr
							}
							jr += nr
						}
					}
					ic += mc
				}
				pc += kc
			}
			jc += nc
		}
	}
	unsafe {
		mut st := &f64(stage_ptr)
		for i := 0; i < mi; i++ {
			row_off := i * ni
			for j := 0; j < ni; j++ {
				idx := row_off + j
				prod := st[idx]
				mut val := if cfg.alpha == 0.0 { 0.0 } else { mul_f64_unfused(cfg.alpha, prod) }
				if cfg.beta != 0.0 {
					dv := if dst_acc.direct {
						dst_acc.ptr[i * dst_acc.row_stride + j * dst_acc.col_stride]
					} else {
						dst_v.at_2d(i64(i), i64(j)) or { return translate_tensor_error(err) }
					}
					val = mul_add_f64(cfg.beta, dv, val, cfg.fp_mode)
				}
				if cfg.nan_policy == .reject && !math.is_finite(val) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite output in gemm_into')
				}
				st[idx] = val
			}
		}
	}
	if dst.is_c_contiguous() {
		mut dmv := dst.as_memory_mut_view() or { return translate_tensor_error(err) }
		unsafe {
			st := &f64(stage_ptr)
			mut dptr := &f64(dmv.raw_mut_ptr())
			for idx := 0; idx < total; idx++ {
				dptr[idx] = st[idx]
			}
		}
		return
	}
	unsafe {
		st := &f64(stage_ptr)
		for i := 0; i < mi; i++ {
			row_off := i * ni
			for j := 0; j < ni; j++ {
				dst.set_2d(i64(i), i64(j), st[row_off + j]) or { return translate_tensor_error(err) }
			}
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
		thresh := if cfg.pivot_tol == 0.0 { 0.0 } else { cfg.pivot_tol * s }
		for i := i64(0); i < n; i++ {
			d := a.at_2d(i, i) or { return translate_tensor_error(err) }
			if !math.is_finite(d) || d == 0.0 || math.abs(d) <= thresh {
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
