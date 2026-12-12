module optimize

import base.context as bctx
import base.errors
import math
import memory

// ObjectiveEvalFn evaluates f(x) and writes its gradient into grad (length == x.len).
// user_data is caller-owned borrowed context passed last (0 closure allocations under -gc none).
pub type ObjectiveEvalFn = fn (x []f64, mut grad []f64, user_data voidptr) !f64

// Objective owns a validated smooth objective descriptor with optional box bounds [lower, upper].
// Single owner backed by memory.Buffer[f64]; call destroy() idempotently under -gc none.
pub struct Objective {
mut:
	n         int
	eval_fn   ObjectiveEvalFn = unsafe { nil }
	user_data voidptr
	bounded   bool
	lowers    memory.Buffer[f64]
	uppers    memory.Buffer[f64]
	valid     bool
}

// new_objective creates an unconstrained smooth Objective of dimension dim >= 1.
pub fn new_objective(dim int, eval_fn ObjectiveEvalFn, user_data voidptr) !Objective {
	if dim <= 0 {
		return errors.new_literal(err_invalid_problem, .invalid_input, 'objective dimension must be positive')
	}
	if eval_fn == unsafe { nil } {
		return errors.new_literal(err_nil_callback, .invalid_input, 'objective eval_fn cannot be nil')
	}
	return Objective{
		n:         dim
		eval_fn:   eval_fn
		user_data: user_data
		bounded:   false
		valid:     true
	}
}

// new_box_objective creates a box-constrained smooth Objective with bounds [lower[i], upper[i]].
// Rejects empty bounds, length mismatch, NaN, lower == +inf, upper == -inf, or lower > upper.
pub fn new_box_objective(lower []f64, upper []f64, eval_fn ObjectiveEvalFn, user_data voidptr) !Objective {
	_ = lower
	_ = upper
	_ = user_data
	if eval_fn == unsafe { nil } {
		return errors.new_literal(err_nil_callback, .invalid_input, 'objective eval_fn cannot be nil')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// is_valid reports whether o holds an initialized Objective.
pub fn (o &Objective) is_valid() bool {
	return o.valid
}

// dim returns the input dimension n (0 if uninitialized).
pub fn (o &Objective) dim() int {
	return if o.valid { o.n } else { 0 }
}

// has_bounds reports whether o enforces explicit box bounds.
pub fn (o &Objective) has_bounds() bool {
	return o.valid && o.bounded
}

// evaluate_into invokes the objective at x and writes its gradient into dst via private
// staged storage (error-atomic on invalid input, non-finite gradient, or callback error;
// caller-owned callback side effects are outside rollback scope).
pub fn (o &Objective) evaluate_into(x []f64, mut dst []f64) !f64 {
	_ = x
	_ = dst
	if !o.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Objective')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// destroy releases owned bound storage idempotently (safe on zero or partially initialized values).
pub fn (mut o Objective) destroy() {
	o.lowers.destroy()
	o.uppers.destroy()
	o = Objective{}
}

// ContinuousConfig configures algorithm, budgets, tolerances, and Armijo line search
// for smooth minimization. Zero value ContinuousConfig{} fails closed.
// - .optimal requires projected-gradient inf-norm <= grad_tol.
// - .approximate requires stopping on budget or step_tol with a feasible point satisfying
//   projected-gradient inf-norm <= approx_grad_tol (exposes primal).
// - .iteration_limit indicates budget exhaustion with projected-gradient inf-norm > approx_grad_tol
//   (exposes NO primal).
pub struct ContinuousConfig {
pub:
	method          ContinuousMethod
	max_iterations  int
	max_evals       int
	grad_tol        f64
	approx_grad_tol f64
	step_tol        f64
	armijo_c1       f64
	backtrack_ratio f64
	initial_step    f64
	history_size    int
}

// validate verifies explicit method, positive limits and tolerances (approx_grad_tol >= grad_tol),
// Armijo parameters in (0, 1), and history_size >= 1 when method == .lbfgs.
pub fn (c ContinuousConfig) validate() ! {
	if c.method == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset ContinuousMethod')
	}
	if c.max_iterations <= 0 || c.max_evals <= 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'max_iterations and max_evals must be positive')
	}
	if !math.is_finite(c.grad_tol) || c.grad_tol <= 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'grad_tol must be finite and positive')
	}
	if !math.is_finite(c.approx_grad_tol) || c.approx_grad_tol < c.grad_tol {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'approx_grad_tol must be finite and >= grad_tol')
	}
	if !math.is_finite(c.step_tol) || c.step_tol <= 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'step_tol must be finite and positive')
	}
	if !math.is_finite(c.armijo_c1) || c.armijo_c1 <= 0.0 || c.armijo_c1 >= 1.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'armijo_c1 must be finite in (0, 1)')
	}
	if !math.is_finite(c.backtrack_ratio) || c.backtrack_ratio <= 0.0 || c.backtrack_ratio >= 1.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'backtrack_ratio must be finite in (0, 1)')
	}
	if !math.is_finite(c.initial_step) || c.initial_step <= 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'initial_step must be finite and positive')
	}
	if c.method == .lbfgs && c.history_size <= 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'L-BFGS requires positive history_size')
	}
	if c.history_size < 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'history_size cannot be negative')
	}
}

// strict_lbfgs_config returns a validated unconstrained L-BFGS ContinuousConfig preset
// with grad_tol = 1e-8 and approx_grad_tol = 1e-4.
pub fn strict_lbfgs_config(max_iterations int, max_evals int, history_size int) !ContinuousConfig {
	cfg := ContinuousConfig{
		method:          .lbfgs
		max_iterations:  max_iterations
		max_evals:       max_evals
		grad_tol:        1e-8
		approx_grad_tol: 1e-4
		step_tol:        1e-12
		armijo_c1:       1e-4
		backtrack_ratio: 0.5
		initial_step:    1.0
		history_size:    history_size
	}
	cfg.validate()!
	return cfg
}

// strict_projected_gd_config returns a validated Barzilai-Borwein projected gradient preset
// with grad_tol = 1e-8 and approx_grad_tol = 1e-4.
pub fn strict_projected_gd_config(max_iterations int, max_evals int) !ContinuousConfig {
	cfg := ContinuousConfig{
		method:          .gradient_descent
		max_iterations:  max_iterations
		max_evals:       max_evals
		grad_tol:        1e-8
		approx_grad_tol: 1e-4
		step_tol:        1e-12
		armijo_c1:       1e-4
		backtrack_ratio: 0.5
		initial_step:    1.0
		history_size:    0
	}
	cfg.validate()!
	return cfg
}

// minimize minimizes obj starting from feasible x0 under ctx and explicit cfg.
// Rejects uninitialized ctx or obj (err_uninitialized), infeasible x0 outside box bounds
// without silent projection (err_invalid_problem), or bounded obj with .lbfgs (err_invalid_problem).
// Returns Solution with explicit SolveStatus (.optimal, .approximate, .iteration_limit,
// .time_limit, .canceled, or .numerical_failure).
pub fn minimize(ctx &bctx.Context, obj &Objective, x0 []f64, cfg ContinuousConfig) !Solution {
	_ = x0
	cfg.validate()!
	if !obj.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Objective')
	}
	ctx.check() or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == bctx.err_uninitialized {
			return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized context')
		}
		if code == bctx.err_canceled {
			return Solution{
				stat:   .canceled
				n_vars: obj.n
				valid:  true
			}
		}
		if code == bctx.err_deadline_exceeded {
			return Solution{
				stat:   .time_limit
				n_vars: obj.n
				valid:  true
			}
		}
		return errors.new_literal(err_internal, .internal, 'unexpected context error')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}
