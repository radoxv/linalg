module linalg

import base.errors
import kernels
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

// solve_into solves A * dst = b using the requested direct factorization method
// without forming A^-1, returning diagnostic SolveReport (error-atomic).
// For .qr, supports both square and overdetermined m >= n full-rank systems.
pub fn solve_into(a tensor.TensorView[f64], b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64], method SolveMethod, cfg FactorConfig) !SolveReport {
	_ = a
	_ = b
	_ = dst
	if method == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset solve method')
	}
	cfg.validate()!
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// solve allocates and returns a tensor.Tensor[f64] solving A * x = b via method.
pub fn solve(a tensor.TensorView[f64], b tensor.TensorView[f64], method SolveMethod, cfg FactorConfig) !tensor.Tensor[f64] {
	_ = a
	_ = b
	if method == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset solve method')
	}
	cfg.validate()!
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// solve_least_squares allocates and returns the Householder QR least-squares solution
// minimizing ||A * x - b||_2 for full-rank m x n A (m >= n >= 1).
pub fn solve_least_squares(a tensor.TensorView[f64], b tensor.TensorView[f64], cfg FactorConfig) !tensor.Tensor[f64] {
	_ = a
	_ = b
	cfg.validate()!
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// residual_l2 computes ||A * x - b||_2 (Frobenius norm for 2D multi-RHS) directly.
pub fn residual_l2(a tensor.TensorView[f64], x tensor.TensorView[f64], b tensor.TensorView[f64], nan_policy kernels.NanPolicy) !f64 {
	_ = a
	_ = x
	_ = b
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}
