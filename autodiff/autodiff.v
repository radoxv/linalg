// Module autodiff provides forward-mode Dual differentiation, bounded reverse-mode
// Tape with generation/tape-ID-checked Var handles and differentiable tensor matvec,
// and finite-difference GradientCheck independently of ML inference runtimes.
module autodiff

import base.errors
import base.resources
import memory
import tensor

// Local stable error codes for module linalg.autodiff (193000..193999).
pub const err_invalid_policy = 193001
pub const err_uninitialized = 193002
pub const err_domain_error = 193003
pub const err_nan_or_inf = 193004
pub const err_invalid_handle = 193005
pub const err_limit_exceeded = 193006
pub const err_length_mismatch = 193007
pub const err_nil_callback = 193008
pub const err_overflow = 193009
pub const err_allocation_failed = 193010
pub const err_shape_mismatch = 193011
pub const err_unsupported_device = 193012
pub const err_no_gradients = 193013
pub const err_callback_failed = 193014
pub const err_internal = 193015

fn translate_callback_error(err IError) IError {
	code := errors.code_of(err)
	errors.destroy_error(err)
	return match code {
		err_domain_error {
			errors.new_literal(err_domain_error, .invalid_input, 'domain error in callback')
		}
		err_nan_or_inf {
			errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value in callback')
		}
		else {
			errors.new_literal(err_callback_failed, .unavailable, 'user callback failed')
		}
	}
}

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
		tensor.err_shape_mismatch, tensor.err_invalid_shape, tensor.err_incompatible_broadcast,
		tensor.err_invalid_axis, tensor.err_non_contiguous, tensor.err_dtype_mismatch,
		tensor.err_invalid_alignment {
			errors.new_literal(err_shape_mismatch, .invalid_input, 'tensor shape or layout mismatch')
		}
		tensor.err_nan_or_inf {
			errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite tensor value')
		}
		tensor.err_overflow {
			errors.new_literal(err_overflow, .invalid_input, 'tensor integer overflow')
		}
		tensor.err_out_of_bounds {
			errors.new_literal(err_length_mismatch, .invalid_input, 'tensor index out of bounds')
		}
		tensor.err_allocation_failed {
			errors.new_literal(err_allocation_failed, .unavailable, 'tensor allocation failed')
		}
		tensor.err_limit_exceeded {
			errors.new_literal(err_limit_exceeded, .limit_exceeded, 'tensor resource limit exceeded')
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
		memory.err_overflow, resources.err_overflow {
			errors.new_literal(err_overflow, .invalid_input, 'integer overflow')
		}
		memory.err_allocation_failed {
			errors.new_literal(err_allocation_failed, .unavailable, 'allocation failed')
		}
		memory.err_limit_exceeded, memory.err_closed, resources.err_limit_exceeded,
		resources.err_closed {
			errors.new_literal(err_limit_exceeded, .limit_exceeded, 'resource limit exceeded')
		}
		memory.err_invalid_size, memory.err_length_mismatch, memory.err_out_of_bounds {
			errors.new_literal(err_length_mismatch, .invalid_input, 'invalid buffer length')
		}
		memory.err_uninitialized, resources.err_uninitialized {
			errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized buffer or budget')
		}
		else {
			errors.new_literal(err_internal, .internal, 'unexpected memory dependency error')
		}
	}
}
