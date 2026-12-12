// Module optimize provides explicit-policy linear programming (two-phase Simplex)
// and continuous smooth optimization (Barzilai-Borwein projected gradient and L-BFGS)
// with strict SolveStatus / primal separation and base.context cooperative cancellation.
module optimize

import base.errors
import memory

// Local stable error codes for module linalg.optimize (192000..192999).
pub const err_invalid_policy = 192001
pub const err_uninitialized = 192002
pub const err_invalid_problem = 192003
pub const err_invalid_variable = 192004
pub const err_nan_or_inf = 192005
pub const err_no_primal_solution = 192006
pub const err_invalid_limit = 192007
pub const err_limit_exceeded = 192008
pub const err_overflow = 192009
pub const err_allocation_failed = 192010
pub const err_length_mismatch = 192011
pub const err_nil_callback = 192012
pub const err_callback_failed = 192013
pub const err_internal = 192014

const err_phase3_unimplemented = 194999

// Sense selects optimization direction. Zero value .unset fails closed.
pub enum Sense {
	unset
	minimize
	maximize
}

// ConstraintKind selects the linear inequality or equality relation.
// Zero value .unset fails closed.
pub enum ConstraintKind {
	unset
	le
	ge
	eq
}

// ContinuousMethod selects the iterative continuous optimization algorithm.
// Zero value .unset fails closed.
pub enum ContinuousMethod {
	unset
	gradient_descent
	lbfgs
}

// SolveStatus classifies solver termination explicitly so callers never confuse
// infeasible, unbounded, canceled, timed-out, or budget-limited runs with optimality.
// Zero value .unset is invalid.
pub enum SolveStatus {
	unset
	optimal
	approximate
	infeasible
	unbounded
	iteration_limit
	time_limit
	canceled
	numerical_failure
}

// VarId is an opaque stack handle identifying a variable within a specific Problem.
// Zero value VarId{} is invalid (is_valid() == false).
pub struct VarId {
	problem_id u64
	idx        int
	valid      bool
}

// is_valid reports whether id refers to a validly created variable handle.
pub fn (id VarId) is_valid() bool {
	return id.valid
}

// index returns the 0-based variable index (-1 if invalid).
pub fn (id VarId) index() int {
	return if id.valid { id.idx } else { -1 }
}

// Solution owns the outcome of an LP or continuous optimization run.
// Primal extraction (value / value_at / copy_values_into / objective) succeeds
// ONLY when status() is .optimal or .approximate.
// Single owner; call destroy() idempotently under -gc none.
pub struct Solution {
mut:
	problem_id u64
	stat       SolveStatus
	n_vars     int
	primal_buf memory.Buffer[f64]
	has_buf    bool
	obj_val    f64
	iters      int
	evals      int
	primal_res f64
	dual_res   f64
	valid      bool
}

// is_valid reports whether s holds a live solver outcome.
pub fn (s &Solution) is_valid() bool {
	return s.valid && s.stat != .unset
}

// status returns the explicit SolveStatus (.unset if uninitialized).
pub fn (s &Solution) status() SolveStatus {
	return if s.valid { s.stat } else { .unset }
}

// has_primal reports whether s.status() permits primal value extraction (.optimal or .approximate).
pub fn (s &Solution) has_primal() bool {
	return s.valid && (s.stat == .optimal || s.stat == .approximate) && s.has_buf
}

// var_count returns the number of decision variables in the solved problem (0 if uninitialized).
pub fn (s &Solution) var_count() int {
	return if s.valid { s.n_vars } else { 0 }
}

// value returns the primal value for variable id, or none when status disallows primal
// extraction, id is invalid, or id belongs to a different Problem.
pub fn (s &Solution) value(id VarId) ?f64 {
	if !s.has_primal() || !id.valid || id.problem_id != s.problem_id {
		return none
	}
	if id.idx < 0 || id.idx >= s.n_vars {
		return none
	}
	v := s.primal_buf.at(id.idx) or {
		errors.destroy_error(err)
		return none
	}
	return v
}

// value_at returns the primal value at 0-based index, or none when unavailable or out of bounds.
pub fn (s &Solution) value_at(index int) ?f64 {
	if !s.has_primal() || index < 0 || index >= s.n_vars {
		return none
	}
	v := s.primal_buf.at(index) or {
		errors.destroy_error(err)
		return none
	}
	return v
}

// copy_values_into copies all n_vars primal values into dst (error-atomic).
// Fails closed with err_no_primal_solution when !has_primal().
pub fn (s &Solution) copy_values_into(mut dst []f64) !int {
	if !s.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Solution')
	}
	if !s.has_primal() {
		return errors.new_literal(err_no_primal_solution, .invalid_input, 'solution status does not permit primal extraction')
	}
	if dst.len < s.n_vars {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'destination slice shorter than var_count')
	}
	for i := 0; i < s.n_vars; i++ {
		dst[i] = s.primal_buf.at(i) or { return translate_memory_error(err) }
	}
	return s.n_vars
}

// objective returns the objective value at the primal solution, or none when !has_primal().
pub fn (s &Solution) objective() ?f64 {
	if !s.has_primal() {
		return none
	}
	return s.obj_val
}

// iterations returns the number of solver iterations executed (0 if uninitialized).
pub fn (s &Solution) iterations() int {
	return if s.valid { s.iters } else { 0 }
}

// evaluations returns the number of objective evaluations performed (0 if uninitialized).
pub fn (s &Solution) evaluations() int {
	return if s.valid { s.evals } else { 0 }
}

// primal_residual returns the maximum constraint/bound violation at termination.
pub fn (s &Solution) primal_residual() f64 {
	return if s.valid { s.primal_res } else { 0.0 }
}

// dual_residual returns the optimality/projected-gradient residual at termination.
pub fn (s &Solution) dual_residual() f64 {
	return if s.valid { s.dual_res } else { 0.0 }
}

// destroy releases owned primal storage idempotently (safe on zero or partially initialized values).
pub fn (mut s Solution) destroy() {
	s.primal_buf.destroy()
	s = Solution{}
}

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
