module linalg

import base.errors
import math
import memory
import tensor

// LuFactor stores a partial-pivoting LU factorization P * A = L * U for a square n x n matrix.
// Single owner backed by memory.Buffer; call destroy() idempotently under -gc none.
// Zero value LuFactor{} is invalid (is_valid() == false) and fails closed.
pub struct LuFactor {
mut:
	n       int
	lu_data memory.Buffer[f64]
	pivots  memory.Buffer[int]
	sign    int
	norm_l1 f64
	cfg     FactorConfig
	valid   bool
}

// lu computes the partial-pivoting PA = LU factorization of a non-empty square 2D CPU view a.
// Fails closed with err_singular_matrix if ||A||_inf == 0 or any pivot satisfies |p| <= cfg.pivot_tol * ||A||_inf.
pub fn lu(a tensor.TensorView[f64], cfg FactorConfig) !LuFactor {
	cfg.validate()!
	m, n64 := validate_view_2d(a)!
	if m != n64 || n64 <= 0 {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'lu requires non-empty square 2D matrix')
	}
	n := checked_dim_int(n64)!
	nn := checked_mul_dim(n, n)!
	norm_inf := matrix_norm(a, .linf, cfg.nan_policy)!
	norm_l1 := matrix_norm(a, .l1, cfg.nan_policy)!
	if norm_inf == 0.0 {
		return errors.new_literal(err_singular_matrix, .invalid_input, 'zero matrix is singular in lu')
	}
	mut res := LuFactor{
		n:       n
		sign:    1
		norm_l1: norm_l1
		cfg:     cfg
		valid:   false
	}
	mut ok := false
	defer {
		if !ok {
			res.destroy()
		}
	}
	res.lu_data = memory.buffer[f64](nn) or { return translate_memory_error(err) }
	res.pivots = memory.buffer[int](n) or { return translate_memory_error(err) }
	for i in 0 .. n {
		res.pivots.set(i, i) or { return translate_memory_error(err) }
		row_off := i * n
		for j in 0 .. n {
			val := a.at_2d(i64(i), i64(j)) or { return translate_tensor_error(err) }
			res.lu_data.set(row_off + j, val) or { return translate_memory_error(err) }
		}
	}
	thresh := cfg.pivot_tol * norm_inf
	for k in 0 .. n {
		mut piv := k
		mut max_val := math.abs(res.lu_data.at(k * n + k) or { return translate_memory_error(err) })
		for i in (k + 1) .. n {
			v := math.abs(res.lu_data.at(i * n + k) or { return translate_memory_error(err) })
			if v > max_val || math.is_nan(v) {
				max_val = v
				piv = i
			}
		}
		if !math.is_finite(max_val) {
			if cfg.nan_policy == .reject {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite pivot in lu')
			}
			return errors.new_literal(err_singular_matrix, .invalid_input, 'non-finite pivot in lu')
		}
		if max_val <= thresh {
			return errors.new_literal(err_singular_matrix, .invalid_input, 'singular matrix in lu')
		}
		if piv != k {
			rk := k * n
			rp := piv * n
			for j in 0 .. n {
				vk := res.lu_data.at(rk + j) or { return translate_memory_error(err) }
				vp := res.lu_data.at(rp + j) or { return translate_memory_error(err) }
				res.lu_data.set(rk + j, vp) or { return translate_memory_error(err) }
				res.lu_data.set(rp + j, vk) or { return translate_memory_error(err) }
			}
			pk := res.pivots.at(k) or { return translate_memory_error(err) }
			pp := res.pivots.at(piv) or { return translate_memory_error(err) }
			res.pivots.set(k, pp) or { return translate_memory_error(err) }
			res.pivots.set(piv, pk) or { return translate_memory_error(err) }
			res.sign = -res.sign
		}
		diag := res.lu_data.at(k * n + k) or { return translate_memory_error(err) }
		for i in (k + 1) .. n {
			lik := (res.lu_data.at(i * n + k) or { return translate_memory_error(err) }) / diag
			if cfg.nan_policy == .reject && !math.is_finite(lik) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite multiplier in lu')
			}
			res.lu_data.set(i * n + k, lik) or { return translate_memory_error(err) }
			for j in (k + 1) .. n {
				uij := mul_add_f64(-lik, res.lu_data.at(k * n + j) or {
					return translate_memory_error(err)
				}, res.lu_data.at(i * n + j) or { return translate_memory_error(err) }, cfg.fp_mode)
				if cfg.nan_policy == .reject && !math.is_finite(uij) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite Schur complement in lu')
				}
				res.lu_data.set(i * n + j, uij) or { return translate_memory_error(err) }
			}
		}
	}
	res.valid = true
	ok = true
	return res
}

// is_valid reports whether f holds a live validated LU factorization.
pub fn (f &LuFactor) is_valid() bool {
	return f.valid
}

// dim returns the matrix order n (0 if uninitialized).
pub fn (f &LuFactor) dim() int {
	return if f.valid { f.n } else { 0 }
}

// pivot_sign returns +1 for an even row permutation, -1 for odd, or 0 if uninitialized.
pub fn (f &LuFactor) pivot_sign() int {
	return if f.valid { f.sign } else { 0 }
}

// Free helpers avoid V 0.5.3 interprocedural escape promotion (`memdup` leak under -gc none)
// when a `&Factor` method invokes `&Buffer[T]` methods and returns a non-void Result.
fn lu_det_from_buf(lu_data memory.Buffer[f64], n int, sign int, cfg FactorConfig) !f64 {
	mut det := f64(sign)
	for i in 0 .. n {
		u := lu_data.at(i * n + i) or { return translate_memory_error(err) }
		det = mul_f64_unfused(det, u)
		if cfg.nan_policy == .reject && !math.is_finite(det) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite determinant under reject policy')
		}
	}
	return det
}

fn lu_rcond_l1_from_bufs(lu_data memory.Buffer[f64], pivots memory.Buffer[int], n int, norm_l1 f64, cfg FactorConfig) !f64 {
	if norm_l1 == 0.0 || !math.is_finite(norm_l1) {
		return 0.0
	}
	mut z := memory.buffer[f64](n) or { return translate_memory_error(err) }
	defer {
		z.destroy()
	}
	// Solve A * z = norm_l1 * e_j directly so ||z||_1 = ||A||_1 * ||A^-1 * e_j||_1 without
	// underflow/overflow on uniformly tiny or huge well-conditioned matrices (e.g. [[1e-310]]).
	mut max_scaled_inv_l1 := 0.0
	for j in 0 .. n {
		for i in 0 .. n {
			p := pivots.at(i) or { return translate_memory_error(err) }
			z.set(i, if p == j { norm_l1 } else { 0.0 }) or { return translate_memory_error(err) }
		}
		for i in 0 .. n {
			mut sum := z.at(i) or { return translate_memory_error(err) }
			for k in 0 .. i {
				lik := lu_data.at(i * n + k) or { return translate_memory_error(err) }
				zk := z.at(k) or { return translate_memory_error(err) }
				sum = mul_add_f64(-lik, zk, sum, cfg.fp_mode)
			}
			z.set(i, sum) or { return translate_memory_error(err) }
		}
		for i := n - 1; i >= 0; i-- {
			mut sum := z.at(i) or { return translate_memory_error(err) }
			for k in (i + 1) .. n {
				uik := lu_data.at(i * n + k) or { return translate_memory_error(err) }
				zk := z.at(k) or { return translate_memory_error(err) }
				sum = mul_add_f64(-uik, zk, sum, cfg.fp_mode)
			}
			uii := lu_data.at(i * n + i) or { return translate_memory_error(err) }
			z.set(i, sum / uii) or { return translate_memory_error(err) }
		}
		mut col_l1 := 0.0
		for i in 0 .. n {
			col_l1 += math.abs(z.at(i) or { return translate_memory_error(err) })
		}
		if !math.is_finite(col_l1) {
			return 0.0
		}
		if col_l1 > max_scaled_inv_l1 {
			max_scaled_inv_l1 = col_l1
		}
	}
	if max_scaled_inv_l1 == 0.0 || !math.is_finite(max_scaled_inv_l1) {
		return 0.0
	}
	return 1.0 / max_scaled_inv_l1
}

// determinant returns det(A) = pivot_sign * prod_i U[i, i].
pub fn (f &LuFactor) determinant() !f64 {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized LuFactor')
	}
	return lu_det_from_buf(f.lu_data, f.n, f.sign, f.cfg)
}

// rcond_l1 returns the 1-norm reciprocal condition number 1 / (||A||_1 * ||A^-1||_1)
// computed via triangular solves without storing A^-1.
pub fn (f &LuFactor) rcond_l1() !f64 {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized LuFactor')
	}
	return lu_rcond_l1_from_bufs(f.lu_data, f.pivots, f.n, f.norm_l1, f.cfg)
}

// copy_l_into writes the unit lower-triangular factor L into n x n dst (error-atomic).
pub fn (f &LuFactor) copy_l_into(mut dst tensor.TensorMutView[f64]) ! {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized LuFactor')
	}
	dm, dn := validate_mut_view_2d(dst)!
	if dm != i64(f.n) || dn != i64(f.n) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'dst shape mismatch in copy_l_into')
	}
	for i in 0 .. f.n {
		for j in 0 .. f.n {
			val := if i == j {
				1.0
			} else if i > j {
				f.lu_data.at(i * f.n + j) or { return translate_memory_error(err) }
			} else {
				0.0
			}
			dst.set_2d(i64(i), i64(j), val) or { return translate_tensor_error(err) }
		}
	}
}

// copy_u_into writes the upper-triangular factor U into n x n dst (error-atomic).
pub fn (f &LuFactor) copy_u_into(mut dst tensor.TensorMutView[f64]) ! {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized LuFactor')
	}
	dm, dn := validate_mut_view_2d(dst)!
	if dm != i64(f.n) || dn != i64(f.n) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'dst shape mismatch in copy_u_into')
	}
	for i in 0 .. f.n {
		for j in 0 .. f.n {
			val := if i <= j {
				f.lu_data.at(i * f.n + j) or { return translate_memory_error(err) }
			} else {
				0.0
			}
			dst.set_2d(i64(i), i64(j), val) or { return translate_tensor_error(err) }
		}
	}
}

// copy_pivots_into copies the length-n row permutation indices into dst, returning n.
pub fn (f &LuFactor) copy_pivots_into(mut dst []int) !int {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized LuFactor')
	}
	if dst.len != f.n {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'dst length mismatch in copy_pivots_into')
	}
	for i in 0 .. f.n {
		dst[i] = f.pivots.at(i) or { return translate_memory_error(err) }
	}
	return f.n
}

// solve_into solves A * dst = b for 1D [n] or 2D [n, k] right-hand side b (error-atomic).
pub fn (f &LuFactor) solve_into(b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64]) ! {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized LuFactor')
	}
	br, bm, bn := validate_view_1d_or_2d(b)!
	dr, dm, dn := validate_mut_view_1d_or_2d(dst)!
	if br != dr || bm != i64(f.n) || dm != i64(f.n) || bn != dn {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'incompatible shapes in LuFactor.solve_into')
	}
	dst_v := dst.as_view() or { return translate_tensor_error(err) }
	if tensor.views_overlap(dst_v, b) {
		return errors.new_literal(err_overlap_denied, .conflict, 'dst overlaps b in LuFactor.solve_into')
	}
	k := checked_dim_int(bn)!
	if k == 0 {
		return
	}
	total := checked_mul_dim(f.n, k)!
	mut work := memory.buffer[f64](total) or { return translate_memory_error(err) }
	defer {
		work.destroy()
	}
	for i in 0 .. f.n {
		p := f.pivots.at(i) or { return translate_memory_error(err) }
		for col in 0 .. k {
			bv := if br == 1 {
				b.at_1d(i64(p)) or { return translate_tensor_error(err) }
			} else {
				b.at_2d(i64(p), i64(col)) or { return translate_tensor_error(err) }
			}
			if f.cfg.nan_policy == .reject && !math.is_finite(bv) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite b entry in LuFactor.solve_into')
			}
			work.set(i * k + col, bv) or { return translate_memory_error(err) }
		}
	}
	for col in 0 .. k {
		for i in 0 .. f.n {
			mut sum := work.at(i * k + col) or { return translate_memory_error(err) }
			for j in 0 .. i {
				lij := f.lu_data.at(i * f.n + j) or { return translate_memory_error(err) }
				yj := work.at(j * k + col) or { return translate_memory_error(err) }
				sum = mul_add_f64(-lij, yj, sum, f.cfg.fp_mode)
			}
			work.set(i * k + col, sum) or { return translate_memory_error(err) }
		}
		for i := f.n - 1; i >= 0; i-- {
			mut sum := work.at(i * k + col) or { return translate_memory_error(err) }
			for j in (i + 1) .. f.n {
				uij := f.lu_data.at(i * f.n + j) or { return translate_memory_error(err) }
				xj := work.at(j * k + col) or { return translate_memory_error(err) }
				sum = mul_add_f64(-uij, xj, sum, f.cfg.fp_mode)
			}
			uii := f.lu_data.at(i * f.n + i) or { return translate_memory_error(err) }
			xi := sum / uii
			if f.cfg.nan_policy == .reject && !math.is_finite(xi) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite solution in LuFactor.solve_into')
			}
			work.set(i * k + col, xi) or { return translate_memory_error(err) }
		}
	}
	for i in 0 .. f.n {
		for col in 0 .. k {
			val := work.at(i * k + col) or { return translate_memory_error(err) }
			if dr == 1 {
				dst.set_1d(i64(i), val) or { return translate_tensor_error(err) }
			} else {
				dst.set_2d(i64(i), i64(col), val) or { return translate_tensor_error(err) }
			}
		}
	}
}

// solve allocates and returns a tensor.Tensor[f64] solving A * x = b.
pub fn (f &LuFactor) solve(b tensor.TensorView[f64]) !tensor.Tensor[f64] {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized LuFactor')
	}
	br, bm, bn := validate_view_1d_or_2d(b)!
	if bm != i64(f.n) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'incompatible b shape in LuFactor.solve')
	}
	mut out := if br == 1 {
		new_vector_zeros(bm)!
	} else {
		new_matrix_zeros(bm, bn, .row_major)!
	}
	mut ok := false
	defer {
		if !ok {
			out.destroy()
		}
	}
	mut mv := out.as_mut_view() or { return translate_tensor_error(err) }
	f.solve_into(b, mut mv)!
	ok = true
	return out
}

// destroy releases owned LU storage idempotently (safe on zero or partially initialized values).
pub fn (mut f LuFactor) destroy() {
	f.lu_data.destroy()
	f.pivots.destroy()
	f = LuFactor{}
}

// QrFactor stores a column-pivoted Householder QR factorization A * P = Q * R
// for an m x n matrix (m >= n >= 1), providing sound numerical rank detection.
// Single owner backed by memory.Buffer; call destroy() idempotently under -gc none.
// Zero value QrFactor{} is invalid (is_valid() == false) and fails closed.
pub struct QrFactor {
mut:
	m        int
	n        int
	qr_data  memory.Buffer[f64]
	taus     memory.Buffer[f64]
	col_perm memory.Buffer[int]
	num_rank int
	diag_min f64
	diag_max f64
	cfg      FactorConfig
	valid    bool
}

fn col_l2_norm_range(buf &memory.Buffer[f64], m int, n int, start_row int, col int) !f64 {
	mut scale := 0.0
	for i in start_row .. m {
		v := math.abs(buf.at(i * n + col) or { return translate_memory_error(err) })
		if v > scale || math.is_nan(v) {
			scale = v
		}
	}
	if scale == 0.0 || !math.is_finite(scale) {
		return scale
	}
	mut sum_sq := 0.0
	for i in start_row .. m {
		r := (buf.at(i * n + col) or { return translate_memory_error(err) }) / scale
		sum_sq += r * r
	}
	return scale * math.sqrt(sum_sq)
}

// qr computes the column-pivoted Householder QR factorization A * P = Q * R
// of an m x n CPU view (m >= n >= 1). Numerical rank counts diagonals satisfying
// |R[i, i]| > cfg.pivot_tol * ||A||_inf (0 for the zero matrix).
pub fn qr(a tensor.TensorView[f64], cfg FactorConfig) !QrFactor {
	cfg.validate()!
	m64, n64 := validate_view_2d(a)!
	if n64 <= 0 || m64 < n64 {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'qr requires 2D matrix with m >= n >= 1')
	}
	m := checked_dim_int(m64)!
	n := checked_dim_int(n64)!
	mn := checked_mul_dim(m, n)!
	norm_inf := matrix_norm(a, .linf, cfg.nan_policy)!
	mut res := QrFactor{
		m:     m
		n:     n
		cfg:   cfg
		valid: false
	}
	mut ok := false
	defer {
		if !ok {
			res.destroy()
		}
	}
	res.qr_data = memory.buffer[f64](mn) or { return translate_memory_error(err) }
	res.taus = memory.buffer[f64](n) or { return translate_memory_error(err) }
	res.col_perm = memory.buffer[int](n) or { return translate_memory_error(err) }
	for j in 0 .. n {
		res.col_perm.set(j, j) or { return translate_memory_error(err) }
	}
	for i in 0 .. m {
		row_off := i * n
		for j in 0 .. n {
			val := a.at_2d(i64(i), i64(j)) or { return translate_tensor_error(err) }
			res.qr_data.set(row_off + j, val) or { return translate_memory_error(err) }
		}
	}
	for k in 0 .. n {
		mut piv := k
		mut best_norm := col_l2_norm_range(&res.qr_data, m, n, k, k)!
		for j in (k + 1) .. n {
			cn := col_l2_norm_range(&res.qr_data, m, n, k, j)!
			if cn > best_norm {
				best_norm = cn
				piv = j
			}
		}
		if piv != k {
			for i in 0 .. m {
				rk := i * n + k
				rp := i * n + piv
				vk := res.qr_data.at(rk) or { return translate_memory_error(err) }
				vp := res.qr_data.at(rp) or { return translate_memory_error(err) }
				res.qr_data.set(rk, vp) or { return translate_memory_error(err) }
				res.qr_data.set(rp, vk) or { return translate_memory_error(err) }
			}
			pk := res.col_perm.at(k) or { return translate_memory_error(err) }
			pp := res.col_perm.at(piv) or { return translate_memory_error(err) }
			res.col_perm.set(k, pp) or { return translate_memory_error(err) }
			res.col_perm.set(piv, pk) or { return translate_memory_error(err) }
		}
		// Scale active column segment by col_max before forming the Householder reflector
		// so extreme values (e.g. [[1e308]]) never overflow x0 - beta or corrupt tau / Q.
		mut col_max := 0.0
		for i in k .. m {
			ai := math.abs(res.qr_data.at(i * n + k) or { return translate_memory_error(err) })
			if ai > col_max || math.is_nan(ai) {
				col_max = ai
			}
		}
		if cfg.nan_policy == .reject && !math.is_finite(col_max) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite column entry in qr')
		}
		if col_max == 0.0 {
			res.taus.set(k, 0.0) or { return translate_memory_error(err) }
			continue
		}
		mut sum_sq_scaled := 0.0
		for i in k .. m {
			r := (res.qr_data.at(i * n + k) or { return translate_memory_error(err) }) / col_max
			sum_sq_scaled += r * r
		}
		norm_scaled := math.sqrt(sum_sq_scaled)
		x0_scaled := (res.qr_data.at(k * n + k) or { return translate_memory_error(err) }) / col_max
		beta_scaled := if x0_scaled >= 0.0 { -norm_scaled } else { norm_scaled }
		v0_scaled := x0_scaled - beta_scaled
		tau := -v0_scaled / beta_scaled
		beta := beta_scaled * col_max
		if cfg.nan_policy == .reject && (!math.is_finite(beta) || !math.is_finite(tau)) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite Householder reflector in qr')
		}
		res.qr_data.set(k * n + k, beta) or { return translate_memory_error(err) }
		res.taus.set(k, tau) or { return translate_memory_error(err) }
		for i in (k + 1) .. m {
			vi := ((res.qr_data.at(i * n + k) or { return translate_memory_error(err) }) / col_max) / v0_scaled
			if cfg.nan_policy == .reject && !math.is_finite(vi) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite Householder vector in qr')
			}
			res.qr_data.set(i * n + k, vi) or { return translate_memory_error(err) }
		}
		for j in (k + 1) .. n {
			mut dot_vj := res.qr_data.at(k * n + j) or { return translate_memory_error(err) }
			for i in (k + 1) .. m {
				vi := res.qr_data.at(i * n + k) or { return translate_memory_error(err) }
				aij := res.qr_data.at(i * n + j) or { return translate_memory_error(err) }
				dot_vj = mul_add_f64(vi, aij, dot_vj, cfg.fp_mode)
			}
			t := tau * dot_vj
			akj := (res.qr_data.at(k * n + j) or { return translate_memory_error(err) }) - t
			res.qr_data.set(k * n + j, akj) or { return translate_memory_error(err) }
			for i in (k + 1) .. m {
				vi := res.qr_data.at(i * n + k) or { return translate_memory_error(err) }
				aij := mul_add_f64(-t, vi, res.qr_data.at(i * n + j) or {
					return translate_memory_error(err)
				}, cfg.fp_mode)
				if cfg.nan_policy == .reject && !math.is_finite(aij) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite QR update')
				}
				res.qr_data.set(i * n + j, aij) or { return translate_memory_error(err) }
			}
		}
	}
	mut dmin := math.abs(res.qr_data.at(0) or { return translate_memory_error(err) })
	mut dmax := dmin
	mut rank := 0
	thresh := cfg.pivot_tol * norm_inf
	for i in 0 .. n {
		d := math.abs(res.qr_data.at(i * n + i) or { return translate_memory_error(err) })
		if cfg.nan_policy == .reject && !math.is_finite(d) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite R diagonal in qr')
		}
		if d < dmin {
			dmin = d
		}
		if d > dmax {
			dmax = d
		}
		if norm_inf > 0.0 && d > thresh {
			rank++
		}
	}
	res.diag_min = dmin
	res.diag_max = dmax
	res.num_rank = rank
	res.valid = true
	ok = true
	return res
}

// is_valid reports whether f holds a live validated QR factorization.
pub fn (f &QrFactor) is_valid() bool {
	return f.valid
}

// rows returns the row count m (0 if uninitialized).
pub fn (f &QrFactor) rows() int {
	return if f.valid { f.m } else { 0 }
}

// cols returns the column count n (0 if uninitialized).
pub fn (f &QrFactor) cols() int {
	return if f.valid { f.n } else { 0 }
}

// rank returns the column-pivoted numerical rank (0 if uninitialized or zero matrix).
pub fn (f &QrFactor) rank() int {
	return if f.valid { f.num_rank } else { 0 }
}

// is_full_rank reports whether f is valid and rank() == cols().
pub fn (f &QrFactor) is_full_rank() bool {
	return f.valid && f.num_rank == f.n
}

// r_diag_min returns min_i |R[i, i]|.
pub fn (f &QrFactor) r_diag_min() !f64 {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized QrFactor')
	}
	return f.diag_min
}

// r_diag_max returns max_i |R[i, i]|.
pub fn (f &QrFactor) r_diag_max() !f64 {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized QrFactor')
	}
	return f.diag_max
}

// copy_q_into writes the thin m x n orthonormal factor Q into dst (error-atomic).
pub fn (f &QrFactor) copy_q_into(mut dst tensor.TensorMutView[f64]) ! {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized QrFactor')
	}
	dm, dn := validate_mut_view_2d(dst)!
	if dm != i64(f.m) || dn != i64(f.n) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'dst shape mismatch in copy_q_into')
	}
	mn := checked_mul_dim(f.m, f.n)!
	mut q := memory.buffer[f64](mn) or { return translate_memory_error(err) }
	defer {
		q.destroy()
	}
	q.fill(0.0) or { return translate_memory_error(err) }
	for i in 0 .. f.n {
		q.set(i * f.n + i, 1.0) or { return translate_memory_error(err) }
	}
	for k := f.n - 1; k >= 0; k-- {
		tau := f.taus.at(k) or { return translate_memory_error(err) }
		if tau == 0.0 {
			continue
		}
		for j in k .. f.n {
			mut dot_vj := q.at(k * f.n + j) or { return translate_memory_error(err) }
			for i in (k + 1) .. f.m {
				vi := f.qr_data.at(i * f.n + k) or { return translate_memory_error(err) }
				qij := q.at(i * f.n + j) or { return translate_memory_error(err) }
				dot_vj = mul_add_f64(vi, qij, dot_vj, f.cfg.fp_mode)
			}
			t := tau * dot_vj
			qkj := (q.at(k * f.n + j) or { return translate_memory_error(err) }) - t
			q.set(k * f.n + j, qkj) or { return translate_memory_error(err) }
			for i in (k + 1) .. f.m {
				vi := f.qr_data.at(i * f.n + k) or { return translate_memory_error(err) }
				qij := mul_add_f64(-t, vi, q.at(i * f.n + j) or {
					return translate_memory_error(err)
				}, f.cfg.fp_mode)
				q.set(i * f.n + j, qij) or { return translate_memory_error(err) }
			}
		}
	}
	for i in 0 .. f.m {
		for j in 0 .. f.n {
			val := q.at(i * f.n + j) or { return translate_memory_error(err) }
			dst.set_2d(i64(i), i64(j), val) or { return translate_tensor_error(err) }
		}
	}
}

// copy_r_into writes the thin n x n upper-triangular factor R into dst (error-atomic).
pub fn (f &QrFactor) copy_r_into(mut dst tensor.TensorMutView[f64]) ! {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized QrFactor')
	}
	dm, dn := validate_mut_view_2d(dst)!
	if dm != i64(f.n) || dn != i64(f.n) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'dst shape mismatch in copy_r_into')
	}
	for i in 0 .. f.n {
		for j in 0 .. f.n {
			val := if i <= j {
				f.qr_data.at(i * f.n + j) or { return translate_memory_error(err) }
			} else {
				0.0
			}
			dst.set_2d(i64(i), i64(j), val) or { return translate_tensor_error(err) }
		}
	}
}

// copy_col_perm_into copies the length-n column permutation indices P (where column j
// of A*P is column perm[j] of A) into dst, returning n.
pub fn (f &QrFactor) copy_col_perm_into(mut dst []int) !int {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized QrFactor')
	}
	if dst.len != f.n {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'dst length mismatch in copy_col_perm_into')
	}
	for i in 0 .. f.n {
		dst[i] = f.col_perm.at(i) or { return translate_memory_error(err) }
	}
	return f.n
}

fn (f &QrFactor) apply_qt_to_work(b tensor.TensorView[f64], br int, k int, mut work memory.Buffer[f64]) ! {
	for i in 0 .. f.m {
		for col in 0 .. k {
			bv := if br == 1 {
				b.at_1d(i64(i)) or { return translate_tensor_error(err) }
			} else {
				b.at_2d(i64(i), i64(col)) or { return translate_tensor_error(err) }
			}
			if f.cfg.nan_policy == .reject && !math.is_finite(bv) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite b entry in QrFactor')
			}
			work.set(i * k + col, bv) or { return translate_memory_error(err) }
		}
	}
	for k_step in 0 .. f.n {
		tau := f.taus.at(k_step) or { return translate_memory_error(err) }
		if tau == 0.0 {
			continue
		}
		for col in 0 .. k {
			mut dot_vj := work.at(k_step * k + col) or { return translate_memory_error(err) }
			for i in (k_step + 1) .. f.m {
				vi := f.qr_data.at(i * f.n + k_step) or { return translate_memory_error(err) }
				wic := work.at(i * k + col) or { return translate_memory_error(err) }
				dot_vj = mul_add_f64(vi, wic, dot_vj, f.cfg.fp_mode)
			}
			t := tau * dot_vj
			wkc := (work.at(k_step * k + col) or { return translate_memory_error(err) }) - t
			work.set(k_step * k + col, wkc) or { return translate_memory_error(err) }
			for i in (k_step + 1) .. f.m {
				vi := f.qr_data.at(i * f.n + k_step) or { return translate_memory_error(err) }
				wic := mul_add_f64(-t, vi, work.at(i * k + col) or {
					return translate_memory_error(err)
				}, f.cfg.fp_mode)
				work.set(i * k + col, wic) or { return translate_memory_error(err) }
			}
		}
	}
}

// apply_qt_into applies the thin Q^T (n x m) to 1D [m] or 2D [m, k] b into [n] / [n, k] dst.
pub fn (f &QrFactor) apply_qt_into(b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64]) ! {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized QrFactor')
	}
	br, bm, bn := validate_view_1d_or_2d(b)!
	dr, dm, dn := validate_mut_view_1d_or_2d(dst)!
	if br != dr || bm != i64(f.m) || dm != i64(f.n) || bn != dn {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'incompatible shapes in apply_qt_into')
	}
	dst_v := dst.as_view() or { return translate_tensor_error(err) }
	if tensor.views_overlap(dst_v, b) {
		return errors.new_literal(err_overlap_denied, .conflict, 'dst overlaps b in apply_qt_into')
	}
	k := checked_dim_int(bn)!
	if k == 0 {
		return
	}
	total := checked_mul_dim(f.m, k)!
	mut work := memory.buffer[f64](total) or { return translate_memory_error(err) }
	defer {
		work.destroy()
	}
	f.apply_qt_to_work(b, br, k, mut work)!
	if f.cfg.nan_policy == .reject {
		for i in 0 .. f.n {
			for col in 0 .. k {
				val := work.at(i * k + col) or { return translate_memory_error(err) }
				if !math.is_finite(val) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite output in apply_qt_into')
				}
			}
		}
	}
	for i in 0 .. f.n {
		for col in 0 .. k {
			val := work.at(i * k + col) or { return translate_memory_error(err) }
			if dr == 1 {
				dst.set_1d(i64(i), val) or { return translate_tensor_error(err) }
			} else {
				dst.set_2d(i64(i), i64(col), val) or { return translate_tensor_error(err) }
			}
		}
	}
}

// solve_least_squares_into solves min ||A * x - b||_2 into 1D [n] or 2D [n, k] dst
// (unpermuting by P back to original column coordinates).
// Fails closed with err_rank_deficient if !is_full_rank() without mutating dst.
pub fn (f &QrFactor) solve_least_squares_into(b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64]) ! {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized QrFactor')
	}
	br, bm, bn := validate_view_1d_or_2d(b)!
	dr, dm, dn := validate_mut_view_1d_or_2d(dst)!
	if br != dr || bm != i64(f.m) || dm != i64(f.n) || bn != dn {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'incompatible shapes in solve_least_squares_into')
	}
	dst_v := dst.as_view() or { return translate_tensor_error(err) }
	if tensor.views_overlap(dst_v, b) {
		return errors.new_literal(err_overlap_denied, .conflict, 'dst overlaps b in solve_least_squares_into')
	}
	if !f.is_full_rank() {
		return errors.new_literal(err_rank_deficient, .invalid_input, 'rank-deficient matrix in solve_least_squares_into')
	}
	k := checked_dim_int(bn)!
	if k == 0 {
		return
	}
	work_len := checked_mul_dim(f.m, k)!
	stage_len := checked_mul_dim(f.n, k)!
	mut work := memory.buffer[f64](work_len) or { return translate_memory_error(err) }
	defer {
		work.destroy()
	}
	mut stage_x := memory.buffer[f64](stage_len) or { return translate_memory_error(err) }
	defer {
		stage_x.destroy()
	}
	f.apply_qt_to_work(b, br, k, mut work)!
	for col in 0 .. k {
		for i := f.n - 1; i >= 0; i-- {
			mut sum := work.at(i * k + col) or { return translate_memory_error(err) }
			for j in (i + 1) .. f.n {
				rij := f.qr_data.at(i * f.n + j) or { return translate_memory_error(err) }
				yj := work.at(j * k + col) or { return translate_memory_error(err) }
				sum = mul_add_f64(-rij, yj, sum, f.cfg.fp_mode)
			}
			rii := f.qr_data.at(i * f.n + i) or { return translate_memory_error(err) }
			yi := sum / rii
			if f.cfg.nan_policy == .reject && !math.is_finite(yi) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite solution in solve_least_squares_into')
			}
			work.set(i * k + col, yi) or { return translate_memory_error(err) }
		}
		for i in 0 .. f.n {
			orig_col := f.col_perm.at(i) or { return translate_memory_error(err) }
			yi := work.at(i * k + col) or { return translate_memory_error(err) }
			stage_x.set(orig_col * k + col, yi) or { return translate_memory_error(err) }
		}
	}
	for i in 0 .. f.n {
		for col in 0 .. k {
			val := stage_x.at(i * k + col) or { return translate_memory_error(err) }
			if dr == 1 {
				dst.set_1d(i64(i), val) or { return translate_tensor_error(err) }
			} else {
				dst.set_2d(i64(i), i64(col), val) or { return translate_tensor_error(err) }
			}
		}
	}
}

// solve_least_squares allocates and returns the full-rank least-squares solution tensor.
pub fn (f &QrFactor) solve_least_squares(b tensor.TensorView[f64]) !tensor.Tensor[f64] {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized QrFactor')
	}
	br, bm, bn := validate_view_1d_or_2d(b)!
	if bm != i64(f.m) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'incompatible b shape in QrFactor.solve_least_squares')
	}
	mut out := if br == 1 {
		new_vector_zeros(i64(f.n))!
	} else {
		new_matrix_zeros(i64(f.n), bn, .row_major)!
	}
	mut ok := false
	defer {
		if !ok {
			out.destroy()
		}
	}
	mut mv := out.as_mut_view() or { return translate_tensor_error(err) }
	f.solve_least_squares_into(b, mut mv)!
	ok = true
	return out
}

// destroy releases owned QR storage idempotently (safe on zero or partially initialized values).
pub fn (mut f QrFactor) destroy() {
	f.qr_data.destroy()
	f.taus.destroy()
	f.col_perm.destroy()
	f = QrFactor{}
}

// CholeskyFactor stores the lower-triangular Cholesky factorization A = L * L^T
// of a symmetric positive-definite n x n matrix.
// Single owner backed by memory.Buffer; call destroy() idempotently under -gc none.
pub struct CholeskyFactor {
mut:
	n       int
	l_data  memory.Buffer[f64]
	norm_l1 f64
	cfg     FactorConfig
	valid   bool
}

// cholesky computes the lower-triangular L * L^T factorization of a symmetric
// positive-definite square 2D CPU view a. Fails closed with err_not_positive_definite
// when ||A||_inf == 0, |A_ij - A_ji| > cfg.symmetry_tol * ||A||_inf, or any pivot
// satisfies d <= cfg.pivot_tol * ||A||_inf.
pub fn cholesky(a tensor.TensorView[f64], cfg FactorConfig) !CholeskyFactor {
	cfg.validate()!
	m, n64 := validate_view_2d(a)!
	if m != n64 || n64 <= 0 {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'cholesky requires non-empty square 2D matrix')
	}
	n := checked_dim_int(n64)!
	nn := checked_mul_dim(n, n)!
	norm_inf := matrix_norm(a, .linf, cfg.nan_policy)!
	norm_l1 := matrix_norm(a, .l1, cfg.nan_policy)!
	if norm_inf == 0.0 {
		return errors.new_literal(err_not_positive_definite, .invalid_input, 'zero matrix is not positive definite')
	}
	sym_thresh := cfg.symmetry_tol * norm_inf
	for i in 0 .. n {
		for j in (i + 1) .. n {
			aij := a.at_2d(i64(i), i64(j)) or { return translate_tensor_error(err) }
			aji := a.at_2d(i64(j), i64(i)) or { return translate_tensor_error(err) }
			if math.abs(aij - aji) > sym_thresh {
				return errors.new_literal(err_not_positive_definite, .invalid_input, 'asymmetric matrix in cholesky')
			}
		}
	}
	mut res := CholeskyFactor{
		n:       n
		l_data:  memory.buffer[f64](nn) or { return translate_memory_error(err) }
		norm_l1: norm_l1
		cfg:     cfg
		valid:   false
	}
	mut ok := false
	defer {
		if !ok {
			res.destroy()
		}
	}
	res.l_data.fill(0.0) or { return translate_memory_error(err) }
	piv_thresh := cfg.pivot_tol * norm_inf
	for i in 0 .. n {
		for j in 0 .. i {
			mut sum := 0.0
			for k in 0 .. j {
				lik := res.l_data.at(i * n + k) or { return translate_memory_error(err) }
				ljk := res.l_data.at(j * n + k) or { return translate_memory_error(err) }
				sum = mul_add_f64(lik, ljk, sum, cfg.fp_mode)
			}
			aij := 0.5 * ((a.at_2d(i64(i), i64(j)) or { return translate_tensor_error(err) }) +
				(a.at_2d(i64(j), i64(i)) or { return translate_tensor_error(err) }))
			ljj := res.l_data.at(j * n + j) or { return translate_memory_error(err) }
			lij := (aij - sum) / ljj
			if cfg.nan_policy == .reject && !math.is_finite(lij) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite entry in cholesky')
			}
			res.l_data.set(i * n + j, lij) or { return translate_memory_error(err) }
		}
		mut diag_sum := 0.0
		for k in 0 .. i {
			lik := res.l_data.at(i * n + k) or { return translate_memory_error(err) }
			diag_sum = mul_add_f64(lik, lik, diag_sum, cfg.fp_mode)
		}
		aii := a.at_2d(i64(i), i64(i)) or { return translate_tensor_error(err) }
		d := aii - diag_sum
		if !math.is_finite(d) {
			if cfg.nan_policy == .reject {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite diagonal in cholesky')
			}
			return errors.new_literal(err_not_positive_definite, .invalid_input, 'non-finite diagonal in cholesky')
		}
		if d <= piv_thresh {
			return errors.new_literal(err_not_positive_definite, .invalid_input, 'matrix is not positive definite')
		}
		res.l_data.set(i * n + i, math.sqrt(d)) or { return translate_memory_error(err) }
	}
	res.valid = true
	ok = true
	return res
}

// is_valid reports whether f holds a live validated Cholesky factorization.
pub fn (f &CholeskyFactor) is_valid() bool {
	return f.valid
}

// dim returns the matrix order n (0 if uninitialized).
pub fn (f &CholeskyFactor) dim() int {
	return if f.valid { f.n } else { 0 }
}

fn chol_logdet_from_buf(l_data memory.Buffer[f64], n int) !f64 {
	mut sum := 0.0
	for i in 0 .. n {
		lii := l_data.at(i * n + i) or { return translate_memory_error(err) }
		sum += math.log(lii)
	}
	return 2.0 * sum
}

fn chol_rcond_l1_from_buf(l_data memory.Buffer[f64], n int, norm_l1 f64, cfg FactorConfig) !f64 {
	if norm_l1 == 0.0 || !math.is_finite(norm_l1) {
		return 0.0
	}
	mut z := memory.buffer[f64](n) or { return translate_memory_error(err) }
	defer {
		z.destroy()
	}
	// Solve A * z = norm_l1 * e_j directly so ||z||_1 = ||A||_1 * ||A^-1 * e_j||_1 without
	// scale overflow on tiny well-conditioned SPD matrices (e.g. [[1e-310]]).
	mut max_scaled_inv_l1 := 0.0
	for j in 0 .. n {
		for i in 0 .. n {
			z.set(i, if i == j { norm_l1 } else { 0.0 }) or { return translate_memory_error(err) }
		}
		for i in 0 .. n {
			mut sum := z.at(i) or { return translate_memory_error(err) }
			for k in 0 .. i {
				lik := l_data.at(i * n + k) or { return translate_memory_error(err) }
				yk := z.at(k) or { return translate_memory_error(err) }
				sum = mul_add_f64(-lik, yk, sum, cfg.fp_mode)
			}
			lii := l_data.at(i * n + i) or { return translate_memory_error(err) }
			z.set(i, sum / lii) or { return translate_memory_error(err) }
		}
		for i := n - 1; i >= 0; i-- {
			mut sum := z.at(i) or { return translate_memory_error(err) }
			for k in (i + 1) .. n {
				lki := l_data.at(k * n + i) or { return translate_memory_error(err) }
				zk := z.at(k) or { return translate_memory_error(err) }
				sum = mul_add_f64(-lki, zk, sum, cfg.fp_mode)
			}
			lii := l_data.at(i * n + i) or { return translate_memory_error(err) }
			z.set(i, sum / lii) or { return translate_memory_error(err) }
		}
		mut col_l1 := 0.0
		for i in 0 .. n {
			col_l1 += math.abs(z.at(i) or { return translate_memory_error(err) })
		}
		if !math.is_finite(col_l1) {
			return 0.0
		}
		if col_l1 > max_scaled_inv_l1 {
			max_scaled_inv_l1 = col_l1
		}
	}
	if max_scaled_inv_l1 == 0.0 || !math.is_finite(max_scaled_inv_l1) {
		return 0.0
	}
	return 1.0 / max_scaled_inv_l1
}

// log_determinant returns ln(det(A)) = 2 * sum_i ln(L[i, i]).
pub fn (f &CholeskyFactor) log_determinant() !f64 {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized CholeskyFactor')
	}
	return chol_logdet_from_buf(f.l_data, f.n)
}

// rcond_l1 returns the 1-norm reciprocal condition number 1 / (||A||_1 * ||A^-1||_1)
// computed via triangular solves of L and L^T without storing A^-1.
pub fn (f &CholeskyFactor) rcond_l1() !f64 {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized CholeskyFactor')
	}
	return chol_rcond_l1_from_buf(f.l_data, f.n, f.norm_l1, f.cfg)
}

// copy_l_into writes the lower-triangular factor L into n x n dst (error-atomic).
pub fn (f &CholeskyFactor) copy_l_into(mut dst tensor.TensorMutView[f64]) ! {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized CholeskyFactor')
	}
	dm, dn := validate_mut_view_2d(dst)!
	if dm != i64(f.n) || dn != i64(f.n) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'dst shape mismatch in copy_l_into')
	}
	for i in 0 .. f.n {
		for j in 0 .. f.n {
			val := if i >= j {
				f.l_data.at(i * f.n + j) or { return translate_memory_error(err) }
			} else {
				0.0
			}
			dst.set_2d(i64(i), i64(j), val) or { return translate_tensor_error(err) }
		}
	}
}

// solve_into solves A * dst = b via L * y = b and L^T * dst = y (error-atomic).
pub fn (f &CholeskyFactor) solve_into(b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64]) ! {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized CholeskyFactor')
	}
	br, bm, bn := validate_view_1d_or_2d(b)!
	dr, dm, dn := validate_mut_view_1d_or_2d(dst)!
	if br != dr || bm != i64(f.n) || dm != i64(f.n) || bn != dn {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'incompatible shapes in CholeskyFactor.solve_into')
	}
	dst_v := dst.as_view() or { return translate_tensor_error(err) }
	if tensor.views_overlap(dst_v, b) {
		return errors.new_literal(err_overlap_denied, .conflict, 'dst overlaps b in CholeskyFactor.solve_into')
	}
	k := checked_dim_int(bn)!
	if k == 0 {
		return
	}
	total := checked_mul_dim(f.n, k)!
	mut work := memory.buffer[f64](total) or { return translate_memory_error(err) }
	defer {
		work.destroy()
	}
	for i in 0 .. f.n {
		for col in 0 .. k {
			bv := if br == 1 {
				b.at_1d(i64(i)) or { return translate_tensor_error(err) }
			} else {
				b.at_2d(i64(i), i64(col)) or { return translate_tensor_error(err) }
			}
			if f.cfg.nan_policy == .reject && !math.is_finite(bv) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite b entry in CholeskyFactor.solve_into')
			}
			work.set(i * k + col, bv) or { return translate_memory_error(err) }
		}
	}
	for col in 0 .. k {
		for i in 0 .. f.n {
			mut sum := work.at(i * k + col) or { return translate_memory_error(err) }
			for j in 0 .. i {
				lij := f.l_data.at(i * f.n + j) or { return translate_memory_error(err) }
				yj := work.at(j * k + col) or { return translate_memory_error(err) }
				sum = mul_add_f64(-lij, yj, sum, f.cfg.fp_mode)
			}
			lii := f.l_data.at(i * f.n + i) or { return translate_memory_error(err) }
			work.set(i * k + col, sum / lii) or { return translate_memory_error(err) }
		}
		for i := f.n - 1; i >= 0; i-- {
			mut sum := work.at(i * k + col) or { return translate_memory_error(err) }
			for j in (i + 1) .. f.n {
				lji := f.l_data.at(j * f.n + i) or { return translate_memory_error(err) }
				xj := work.at(j * k + col) or { return translate_memory_error(err) }
				sum = mul_add_f64(-lji, xj, sum, f.cfg.fp_mode)
			}
			lii := f.l_data.at(i * f.n + i) or { return translate_memory_error(err) }
			xi := sum / lii
			if f.cfg.nan_policy == .reject && !math.is_finite(xi) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite solution in CholeskyFactor.solve_into')
			}
			work.set(i * k + col, xi) or { return translate_memory_error(err) }
		}
	}
	for i in 0 .. f.n {
		for col in 0 .. k {
			val := work.at(i * k + col) or { return translate_memory_error(err) }
			if dr == 1 {
				dst.set_1d(i64(i), val) or { return translate_tensor_error(err) }
			} else {
				dst.set_2d(i64(i), i64(col), val) or { return translate_tensor_error(err) }
			}
		}
	}
}

// solve allocates and returns a tensor.Tensor[f64] solving A * x = b.
pub fn (f &CholeskyFactor) solve(b tensor.TensorView[f64]) !tensor.Tensor[f64] {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized CholeskyFactor')
	}
	br, bm, bn := validate_view_1d_or_2d(b)!
	if bm != i64(f.n) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'incompatible b shape in CholeskyFactor.solve')
	}
	mut out := if br == 1 {
		new_vector_zeros(bm)!
	} else {
		new_matrix_zeros(bm, bn, .row_major)!
	}
	mut ok := false
	defer {
		if !ok {
			out.destroy()
		}
	}
	mut mv := out.as_mut_view() or { return translate_tensor_error(err) }
	f.solve_into(b, mut mv)!
	ok = true
	return out
}

// destroy releases owned Cholesky storage idempotently (safe on zero or partially initialized values).
pub fn (mut f CholeskyFactor) destroy() {
	f.l_data.destroy()
	f = CholeskyFactor{}
}
