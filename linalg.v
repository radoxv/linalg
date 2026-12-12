// Module linalg is the root Phase-07 dense linear algebra module of the radoxv
// V6 ecosystem. Operates directly on tensor.Tensor[f64] / TensorView[f64] /
// TensorMutView[f64] backed by memory.Buffer[f64] and delegates inner products
// and compensated reductions to tensor and kernels.
module linalg

import base.errors
import base.resources
import kernels
import math
import memory
import tensor

// version is the current library release version matching v.mod.
pub const version = '0.1.0'

// Local stable error codes for root module linalg (190000..190999).
pub const err_invalid_policy = 190001
pub const err_uninitialized = 190002
pub const err_shape_mismatch = 190003
pub const err_nan_or_inf = 190004
pub const err_overlap_denied = 190005
pub const err_singular_matrix = 190006
pub const err_not_positive_definite = 190007
pub const err_rank_deficient = 190008
pub const err_overflow = 190009
pub const err_out_of_bounds = 190010
pub const err_allocation_failed = 190011
pub const err_limit_exceeded = 190012
pub const err_unsupported_device = 190013
pub const err_internal = 190014

const err_phase3_unimplemented = 194999

// NormKind selects the vector or matrix norm. Zero value .unset fails closed.
pub enum NormKind {
	unset
	l1
	l2
	linf
	frobenius
}

// TriangularKind selects the lower or upper triangular part of a square matrix.
// Zero value .unset fails closed.
pub enum TriangularKind {
	unset
	lower
	upper
}

// DiagonalKind declares whether a triangular matrix has an implicit unit diagonal.
// Zero value .unset fails closed.
pub enum DiagonalKind {
	unset
	non_unit
	unit
}

// TransposeOp controls whether an input matrix operand is transposed logically.
// Zero value .unset fails closed.
pub enum TransposeOp {
	unset
	no_trans
	trans
}

// SolveMethod selects the direct factorization used to solve A * x = b.
// Zero value .unset fails closed.
pub enum SolveMethod {
	unset
	lu
	cholesky
	qr
}

// FactorConfig holds explicit numerical policies and tolerances for LU, QR,
// Cholesky, and triangular solves. Zero value FactorConfig{} fails closed.
pub struct FactorConfig {
pub:
	fp_mode      kernels.FpMode
	nan_policy   kernels.NanPolicy
	pivot_tol    f64
	symmetry_tol f64
}

// validate verifies that c sets explicit policies and non-negative finite tolerances.
pub fn (c FactorConfig) validate() ! {
	if c.fp_mode == .unset || c.nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset fp_mode or nan_policy in FactorConfig')
	}
	if !math.is_finite(c.pivot_tol) || c.pivot_tol < 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'pivot_tol must be finite and non-negative')
	}
	if !math.is_finite(c.symmetry_tol) || c.symmetry_tol < 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'symmetry_tol must be finite and non-negative')
	}
}

// new_factor_config constructs a validated FactorConfig with explicit policies and tolerances.
pub fn new_factor_config(fp_mode kernels.FpMode, nan_policy kernels.NanPolicy, pivot_tol f64, symmetry_tol f64) !FactorConfig {
	cfg := FactorConfig{
		fp_mode:      fp_mode
		nan_policy:   nan_policy
		pivot_tol:    pivot_tol
		symmetry_tol: symmetry_tol
	}
	cfg.validate()!
	return cfg
}

// strict_factor_config returns an explicit named preset using strict FMA mode,
// NaN rejection, and 1e-12 pivot and symmetry tolerances.
pub fn strict_factor_config() FactorConfig {
	return FactorConfig{
		fp_mode:      .strict
		nan_policy:   .reject
		pivot_tol:    1e-12
		symmetry_tol: 1e-12
	}
}

// GemmConfig holds explicit transpose, scaling, tiling, and numeric policies for
// cache-blocked GEMM. Zero value GemmConfig{} fails closed.
pub struct GemmConfig {
pub:
	trans_a    TransposeOp
	trans_b    TransposeOp
	alpha      f64
	beta       f64
	fp_mode    kernels.FpMode
	nan_policy kernels.NanPolicy
	block_size int
}

// validate verifies that c has explicit policies, positive block_size, and finite scalars under .reject.
pub fn (c GemmConfig) validate() ! {
	if c.trans_a == .unset || c.trans_b == .unset || c.fp_mode == .unset || c.nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset policy in GemmConfig')
	}
	if c.block_size <= 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'block_size must be positive')
	}
	if c.nan_policy == .reject && (!math.is_finite(c.alpha) || !math.is_finite(c.beta)) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite alpha or beta under reject policy')
	}
}

// strict_gemm_config returns a validated preset for dst = A * B with explicit block_size.
pub fn strict_gemm_config(block_size int) !GemmConfig {
	cfg := GemmConfig{
		trans_a:    .no_trans
		trans_b:    .no_trans
		alpha:      1.0
		beta:       0.0
		fp_mode:    .strict
		nan_policy: .reject
		block_size: block_size
	}
	cfg.validate()!
	return cfg
}

fn translate_tensor_error(err IError) IError {
	code := errors.code_of(err)
	errors.destroy_error(err)
	return match code {
		tensor.err_invalid_policy {
			errors.new_literal(err_invalid_policy, .invalid_input, 'invalid policy')
		}
		tensor.err_uninitialized {
			errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized tensor or view')
		}
		tensor.err_shape_mismatch, tensor.err_invalid_shape, tensor.err_incompatible_broadcast,
		tensor.err_invalid_axis, tensor.err_non_contiguous, tensor.err_dtype_mismatch,
		tensor.err_invalid_alignment {
			errors.new_literal(err_shape_mismatch, .invalid_input, 'shape or layout mismatch')
		}
		tensor.err_nan_or_inf {
			errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
		}
		tensor.err_overlap_denied {
			errors.new_literal(err_overlap_denied, .conflict, 'overlap denied')
		}
		tensor.err_overflow {
			errors.new_literal(err_overflow, .invalid_input, 'integer overflow')
		}
		tensor.err_out_of_bounds {
			errors.new_literal(err_out_of_bounds, .invalid_input, 'index out of bounds')
		}
		tensor.err_allocation_failed {
			errors.new_literal(err_allocation_failed, .unavailable, 'allocation failed')
		}
		tensor.err_limit_exceeded {
			errors.new_literal(err_limit_exceeded, .limit_exceeded, 'resource limit exceeded')
		}
		tensor.err_unsupported_device {
			errors.new_literal(err_unsupported_device, .unsupported, 'unsupported non-CPU device')
		}
		else {
			errors.new_literal(err_internal, .internal, 'unexpected tensor dependency error')
		}
	}
}

fn translate_memory_error(err IError) IError {
	code := errors.code_of(err)
	errors.destroy_error(err)
	return match code {
		memory.err_invalid_policy {
			errors.new_literal(err_invalid_policy, .invalid_input, 'invalid policy')
		}
		memory.err_uninitialized {
			errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized buffer')
		}
		memory.err_overflow {
			errors.new_literal(err_overflow, .invalid_input, 'integer overflow')
		}
		memory.err_out_of_bounds {
			errors.new_literal(err_out_of_bounds, .invalid_input, 'index out of bounds')
		}
		memory.err_overlap_denied {
			errors.new_literal(err_overlap_denied, .conflict, 'overlap denied')
		}
		memory.err_allocation_failed {
			errors.new_literal(err_allocation_failed, .unavailable, 'allocation failed')
		}
		memory.err_limit_exceeded, memory.err_closed {
			errors.new_literal(err_limit_exceeded, .limit_exceeded, 'resource limit exceeded or closed')
		}
		memory.err_invalid_size, memory.err_length_mismatch, memory.err_invalid_alignment {
			errors.new_literal(err_shape_mismatch, .invalid_input, 'invalid buffer size or alignment')
		}
		else {
			errors.new_literal(err_internal, .internal, 'unexpected memory dependency error')
		}
	}
}

// new_vector allocates an owned 1D row-major tensor.Tensor[f64] copied from data.
pub fn new_vector(data []f64) !tensor.Tensor[f64] {
	shape := tensor.shape_1d(i64(data.len)) or { return translate_tensor_error(err) }
	return tensor.from_slice[f64](data, shape, .row_major) or { return translate_tensor_error(err) }
}

// new_vector_zeros allocates a zero-initialized 1D tensor.Tensor[f64] of length n >= 0.
pub fn new_vector_zeros(n i64) !tensor.Tensor[f64] {
	shape := tensor.shape_1d(n) or { return translate_tensor_error(err) }
	return tensor.zeros[f64](shape, .row_major) or { return translate_tensor_error(err) }
}

// new_matrix allocates an owned 2D tensor.Tensor[f64] of shape [rows, cols] in order,
// copying data supplied in logical row-major C order.
pub fn new_matrix(rows i64, cols i64, data []f64, order tensor.MemoryOrder) !tensor.Tensor[f64] {
	shape := tensor.shape_2d(rows, cols) or { return translate_tensor_error(err) }
	return tensor.from_slice[f64](data, shape, order) or { return translate_tensor_error(err) }
}

// new_matrix_zeros allocates a zero-initialized 2D tensor.Tensor[f64] of shape [rows, cols].
pub fn new_matrix_zeros(rows i64, cols i64, order tensor.MemoryOrder) !tensor.Tensor[f64] {
	shape := tensor.shape_2d(rows, cols) or { return translate_tensor_error(err) }
	return tensor.zeros[f64](shape, order) or { return translate_tensor_error(err) }
}

// new_matrix_zeros_with_budget allocates a zero-initialized 2D tensor.Tensor[f64] charged to budget.
// Fails closed on a closed budget even for zero-sized shapes.
pub fn new_matrix_zeros_with_budget(rows i64, cols i64, order tensor.MemoryOrder, mut budget resources.Budget) !tensor.Tensor[f64] {
	if budget.is_closed() {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'budget is closed')
	}
	shape := tensor.shape_2d(rows, cols) or { return translate_tensor_error(err) }
	return tensor.zeros_with_budget[f64](shape, order, mut budget) or {
		return translate_tensor_error(err)
	}
}

// new_matrix_identity allocates an n x n identity tensor.Tensor[f64] in the requested MemoryOrder.
pub fn new_matrix_identity(n i64, order tensor.MemoryOrder) !tensor.Tensor[f64] {
	if n < 0 {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'identity matrix dimension must be non-negative')
	}
	mut mat := new_matrix_zeros(n, n, order)!
	mut ok := false
	defer {
		if !ok {
			mat.destroy()
		}
	}
	for i := i64(0); i < n; i++ {
		mat.set_2d(i, i, 1.0) or { return translate_tensor_error(err) }
	}
	ok = true
	return mat
}
