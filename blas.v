module linalg

import base.errors
import kernels
import tensor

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
	_ = v
	_ = kind
	_ = nan_policy
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// matrix_norm computes the l1 (max column sum), linf (max row sum), or
// overflow-safe Frobenius norm of a 2D CPU view. Rejects .unset and .l2.
pub fn matrix_norm(a tensor.TensorView[f64], kind NormKind, nan_policy kernels.NanPolicy) !f64 {
	_ = a
	_ = kind
	_ = nan_policy
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// gemv_into computes dst = alpha * op(a) * x + beta * dst for 2D view a and 1D views x and dst.
// When beta == 0.0, existing dst entries are not read. Requires dst strictly disjoint from a and x.
// Error-atomic on any rejection.
pub fn gemv_into(a tensor.TensorView[f64], x tensor.TensorView[f64], mut dst tensor.TensorMutView[f64], trans TransposeOp, alpha f64, beta f64, mode kernels.FpMode, nan_policy kernels.NanPolicy) ! {
	_ = a
	_ = x
	_ = dst
	_ = trans
	_ = alpha
	_ = beta
	_ = mode
	_ = nan_policy
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// gemm_into computes cache-blocked dst = alpha * op(a) * op(b) + beta * dst over 2D CPU views.
// When beta == 0.0, existing dst entries are not read. Requires dst strictly disjoint from a and b.
// Error-atomic on any rejection.
pub fn gemm_into(a tensor.TensorView[f64], b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64], cfg GemmConfig) ! {
	_ = a
	_ = b
	_ = dst
	cfg.validate()!
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// gemm allocates and returns a new 2D tensor.Tensor[f64] containing alpha * op(a) * op(b).
// Fails closed with err_invalid_policy if cfg.beta != 0.0 (no initial destination C exists).
pub fn gemm(a tensor.TensorView[f64], b tensor.TensorView[f64], cfg GemmConfig, order tensor.MemoryOrder) !tensor.Tensor[f64] {
	_ = a
	_ = b
	_ = order
	cfg.validate()!
	if cfg.beta != 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'allocating gemm requires cfg.beta == 0.0')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// trsv_into solves op(T) * dst = b for a square 2D triangular view a and 1D views b and dst.
// When diag == .unit, stored diagonal entries of a are ignored (treated as 1.0).
// Requires dst strictly disjoint from a and b. Fails closed on singular diagonal entries
// without mutating dst.
pub fn trsv_into(a tensor.TensorView[f64], b tensor.TensorView[f64], mut dst tensor.TensorMutView[f64], tri TriangularKind, diag DiagonalKind, trans TransposeOp, cfg FactorConfig) ! {
	_ = a
	_ = b
	_ = dst
	_ = tri
	_ = diag
	_ = trans
	cfg.validate()!
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}
