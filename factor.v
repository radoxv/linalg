module linalg

import base.errors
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
	_ = a
	cfg.validate()!
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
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

// determinant returns det(A) = pivot_sign * prod_i U[i, i].
pub fn (f &LuFactor) determinant() !f64 {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized LuFactor')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// rcond_l1 returns the 1-norm reciprocal condition number 1 / (||A||_1 * ||A^-1||_1)
// computed via triangular solves without storing A^-1.
pub fn (f &LuFactor) rcond_l1() !f64 {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized LuFactor')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// copy_l_into writes the unit lower-triangular factor L into n x n dst (error-atomic).
pub fn (f &LuFactor) copy_l_into(mut dst tensor.TensorMutView[f64]) ! {
	_ = dst
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized LuFactor')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// copy_u_into writes the upper-triangular factor U into n x n dst (error-atomic).
pub fn (f &LuFactor) copy_u_into(mut dst tensor.TensorMutView[f64]) ! {
	_ = dst
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized LuFactor')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// copy_pivots_into copies the length-n row permutation indices into dst, returning n.
pub fn (f &LuFactor) copy_pivots_into(mut dst []int) !int {
	_ = dst
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized LuFactor')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// solve_into solves A * dst = b for 1D [n] or 2D [n, k] right-hand side b (error-atomic).
pub fn (f &LuFactor) solve_into(b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64]) ! {
	_ = b
	_ = dst
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized LuFactor')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// solve allocates and returns a tensor.Tensor[f64] solving A * x = b.
pub fn (f &LuFactor) solve(b tensor.TensorView[f64]) !tensor.Tensor[f64] {
	_ = b
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized LuFactor')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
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

// qr computes the column-pivoted Householder QR factorization A * P = Q * R
// of an m x n CPU view (m >= n >= 1). Numerical rank counts diagonals satisfying
// |R[i, i]| > cfg.pivot_tol * ||A||_inf (0 for the zero matrix).
pub fn qr(a tensor.TensorView[f64], cfg FactorConfig) !QrFactor {
	_ = a
	cfg.validate()!
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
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
	_ = dst
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized QrFactor')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// copy_r_into writes the thin n x n upper-triangular factor R into dst (error-atomic).
pub fn (f &QrFactor) copy_r_into(mut dst tensor.TensorMutView[f64]) ! {
	_ = dst
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized QrFactor')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// copy_col_perm_into copies the length-n column permutation indices P (where column j
// of A*P is column perm[j] of A) into dst, returning n.
pub fn (f &QrFactor) copy_col_perm_into(mut dst []int) !int {
	_ = dst
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized QrFactor')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// apply_qt_into applies the thin Q^T (n x m) to 1D [m] or 2D [m, k] b into [n] / [n, k] dst.
pub fn (f &QrFactor) apply_qt_into(b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64]) ! {
	_ = b
	_ = dst
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized QrFactor')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// solve_least_squares_into solves min ||A * x - b||_2 into 1D [n] or 2D [n, k] dst
// (unpermuting by P back to original column coordinates).
// Fails closed with err_rank_deficient if !is_full_rank() without mutating dst.
pub fn (f &QrFactor) solve_least_squares_into(b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64]) ! {
	_ = b
	_ = dst
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized QrFactor')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// solve_least_squares allocates and returns the full-rank least-squares solution tensor.
pub fn (f &QrFactor) solve_least_squares(b tensor.TensorView[f64]) !tensor.Tensor[f64] {
	_ = b
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized QrFactor')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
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
	_ = a
	cfg.validate()!
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// is_valid reports whether f holds a live validated Cholesky factorization.
pub fn (f &CholeskyFactor) is_valid() bool {
	return f.valid
}

// dim returns the matrix order n (0 if uninitialized).
pub fn (f &CholeskyFactor) dim() int {
	return if f.valid { f.n } else { 0 }
}

// log_determinant returns ln(det(A)) = 2 * sum_i ln(L[i, i]).
pub fn (f &CholeskyFactor) log_determinant() !f64 {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized CholeskyFactor')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// rcond_l1 returns the 1-norm reciprocal condition number 1 / (||A||_1 * ||A^-1||_1)
// computed via triangular solves of L and L^T without storing A^-1.
pub fn (f &CholeskyFactor) rcond_l1() !f64 {
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized CholeskyFactor')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// copy_l_into writes the lower-triangular factor L into n x n dst (error-atomic).
pub fn (f &CholeskyFactor) copy_l_into(mut dst tensor.TensorMutView[f64]) ! {
	_ = dst
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized CholeskyFactor')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// solve_into solves A * dst = b via L * y = b and L^T * dst = y (error-atomic).
pub fn (f &CholeskyFactor) solve_into(b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64]) ! {
	_ = b
	_ = dst
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized CholeskyFactor')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// solve allocates and returns a tensor.Tensor[f64] solving A * x = b.
pub fn (f &CholeskyFactor) solve(b tensor.TensorView[f64]) !tensor.Tensor[f64] {
	_ = b
	if !f.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized CholeskyFactor')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// destroy releases owned Cholesky storage idempotently (safe on zero or partially initialized values).
pub fn (mut f CholeskyFactor) destroy() {
	f.l_data.destroy()
	f = CholeskyFactor{}
}
