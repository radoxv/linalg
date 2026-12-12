// Module autodiff provides forward-mode Dual differentiation, bounded reverse-mode
// Tape with generation/tape-ID-checked Var handles and differentiable tensor matvec,
// and finite-difference GradientCheck independently of ML inference runtimes.
module autodiff

import base.errors
import memory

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

const err_phase3_unimplemented = 194999

fn translate_memory_error(err IError) IError {
	code := errors.code_of(err)
	errors.destroy_error(err)
	return match code {
		memory.err_overflow {
			errors.new_literal(err_overflow, .invalid_input, 'integer overflow')
		}
		memory.err_allocation_failed {
			errors.new_literal(err_allocation_failed, .unavailable, 'allocation failed')
		}
		memory.err_limit_exceeded, memory.err_closed {
			errors.new_literal(err_limit_exceeded, .limit_exceeded, 'resource limit exceeded')
		}
		memory.err_invalid_size, memory.err_length_mismatch, memory.err_out_of_bounds {
			errors.new_literal(err_length_mismatch, .invalid_input, 'invalid buffer length')
		}
		memory.err_uninitialized {
			errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized buffer')
		}
		else {
			errors.new_literal(err_internal, .internal, 'unexpected memory dependency error')
		}
	}
}
