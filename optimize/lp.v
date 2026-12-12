module optimize

import base.context as bctx
import base.errors
import math
import memory

// ProblemLimits configures explicit upper bounds on variables and constraints in an LP Problem.
// Zero value ProblemLimits{} fails closed.
pub struct ProblemLimits {
pub:
	max_vars        int
	max_constraints int
}

// validate verifies both max_vars and max_constraints are strictly positive
// and their dense coefficient storage max_vars * max_constraints fits in memory.Buffer[f64].
pub fn (l ProblemLimits) validate() ! {
	if l.max_vars <= 0 || l.max_constraints <= 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'ProblemLimits must be strictly positive')
	}
	cells := memory.checked_mul_u64(u64(l.max_vars), u64(l.max_constraints)) or {
		return translate_memory_error(err)
	}
	if cells > u64(max_int) || !memory.check_array_metadata_cap(int(cells), u64(sizeof(f64))) {
		return errors.new_literal(err_overflow, .invalid_input, 'ProblemLimits dense constraint matrix overflows representable buffer')
	}
}

// Problem owns a bounded linear programming model (variables, bounds, linear constraints).
// Single owner backed by memory.Buffer; call destroy() idempotently under -gc none.
pub struct Problem {
mut:
	id            u64
	sense_val     Sense
	limits        ProblemLimits
	n_vars        int
	n_constraints int
	costs         memory.Buffer[f64]
	lowers        memory.Buffer[f64]
	uppers        memory.Buffer[f64]
	a_coeffs      memory.Buffer[f64]
	c_kinds       memory.Buffer[int]
	c_rhs         memory.Buffer[f64]
	valid         bool
}

// new_problem allocates a bounded empty LP Problem for sense and limits.
pub fn new_problem(sense Sense, limits ProblemLimits) !Problem {
	if sense == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset LP sense')
	}
	limits.validate()!
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// is_valid reports whether p holds a live LP Problem.
pub fn (p &Problem) is_valid() bool {
	return p.valid
}

// sense returns the optimization Sense (.unset if uninitialized).
pub fn (p &Problem) sense() Sense {
	return if p.valid { p.sense_val } else { .unset }
}

// var_count returns the number of registered decision variables (0 if uninitialized).
pub fn (p &Problem) var_count() int {
	return if p.valid { p.n_vars } else { 0 }
}

// constraint_count returns the number of registered linear constraints (0 if uninitialized).
pub fn (p &Problem) constraint_count() int {
	return if p.valid { p.n_constraints } else { 0 }
}

// add_variable appends a decision variable with finite objective cost and bounds [lower, upper].
// Must be called before add_constraint (fails closed with err_invalid_problem once any constraint
// exists). Rejects NaN, lower == +inf, upper == -inf, lower > upper, or exceeding max_vars.
// Error-atomic.
pub fn (mut p Problem) add_variable(cost f64, lower f64, upper f64) !VarId {
	_ = cost
	_ = lower
	_ = upper
	if !p.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Problem')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// add_constraint appends a linear constraint sum(coeffs[j] * x[j]) <kind> rhs.
// Requires var_count() > 0, coeffs.len == var_count(), and all finite values. Error-atomic.
pub fn (mut p Problem) add_constraint(coeffs []f64, kind ConstraintKind, rhs f64) !int {
	_ = coeffs
	_ = kind
	_ = rhs
	if !p.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Problem')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// evaluate_objective computes c^T * x for x of length var_count().
pub fn (p &Problem) evaluate_objective(x []f64) !f64 {
	_ = x
	if !p.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Problem')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// max_constraint_violation computes the maximum bound or linear constraint violation at x.
pub fn (p &Problem) max_constraint_violation(x []f64) !f64 {
	_ = x
	if !p.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Problem')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// destroy releases owned LP problem buffers idempotently (safe on zero or partially initialized values).
pub fn (mut p Problem) destroy() {
	p.costs.destroy()
	p.lowers.destroy()
	p.uppers.destroy()
	p.a_coeffs.destroy()
	p.c_kinds.destroy()
	p.c_rhs.destroy()
	p = Problem{}
}

// LpSolverConfig configures iteration budget and numerical tolerances for the Simplex Solver.
// Zero value LpSolverConfig{} fails closed.
pub struct LpSolverConfig {
pub:
	max_iterations  int
	feasibility_tol f64
	optimality_tol  f64
	pivot_tol       f64
}

// validate verifies positive max_iterations and strictly positive finite tolerances.
pub fn (c LpSolverConfig) validate() ! {
	if c.max_iterations <= 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'max_iterations must be positive')
	}
	if !math.is_finite(c.feasibility_tol) || c.feasibility_tol <= 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'feasibility_tol must be finite and positive')
	}
	if !math.is_finite(c.optimality_tol) || c.optimality_tol <= 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'optimality_tol must be finite and positive')
	}
	if !math.is_finite(c.pivot_tol) || c.pivot_tol <= 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'pivot_tol must be finite and positive')
	}
}

// strict_lp_config returns a validated LpSolverConfig preset with 1e-9 feasibility/optimality
// tolerances and 1e-12 pivot tolerance.
pub fn strict_lp_config(max_iterations int) !LpSolverConfig {
	cfg := LpSolverConfig{
		max_iterations:  max_iterations
		feasibility_tol: 1e-9
		optimality_tol:  1e-9
		pivot_tol:       1e-12
	}
	cfg.validate()!
	return cfg
}

// Solver solves bounded linear programs using two-phase Simplex with Bland's anti-cycling rule.
// Zero value Solver{} is invalid (is_valid() == false) and fails closed.
pub struct Solver {
	cfg   LpSolverConfig
	valid bool
}

// new_solver constructs a validated LP Solver from cfg.
pub fn new_solver(cfg LpSolverConfig) !Solver {
	cfg.validate()!
	return Solver{
		cfg:   cfg
		valid: true
	}
}

// is_valid reports whether s holds a validated Solver.
pub fn (s Solver) is_valid() bool {
	return s.valid
}

// solve executes two-phase Simplex on p under cooperative cancellation/deadline ctx.
// Value receiver avoids pointer-bearing Result escape promotion under V 0.5.3 -gc none.
// Fails closed on uninitialized s, ctx, or p; returns Solution with explicit SolveStatus.
pub fn (s Solver) solve(ctx &bctx.Context, p &Problem) !Solution {
	if !s.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Solver')
	}
	if !p.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Problem')
	}
	ctx.check() or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == bctx.err_uninitialized {
			return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized context')
		}
		if code == bctx.err_canceled {
			return Solution{
				problem_id: p.id
				stat:       .canceled
				n_vars:     p.n_vars
				valid:      true
			}
		}
		if code == bctx.err_deadline_exceeded {
			return Solution{
				problem_id: p.id
				stat:       .time_limit
				n_vars:     p.n_vars
				valid:      true
			}
		}
		return errors.new_literal(err_internal, .internal, 'unexpected context error')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}
