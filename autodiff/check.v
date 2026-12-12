module autodiff

import base.errors
import kernels
import math

// FiniteDiffMethod selects forward or central finite-difference gradient estimation.
// Zero value .unset fails closed.
pub enum FiniteDiffMethod {
	unset
	forward
	central
}

// GradientCheckConfig configures finite-difference step size, absolute/relative
// tolerances, and NaN policy for GradientCheck. Zero value fails closed.
pub struct GradientCheckConfig {
pub:
	method     FiniteDiffMethod
	step       f64
	abs_tol    f64
	rel_tol    f64
	nan_policy kernels.NanPolicy
}

// validate verifies explicit method and nan_policy, positive finite step,
// non-negative finite tolerances, and at least one positive tolerance.
pub fn (c GradientCheckConfig) validate() ! {
	if c.method == .unset || c.nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset method or nan_policy in GradientCheckConfig')
	}
	if !math.is_finite(c.step) || c.step <= 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'step must be finite and positive')
	}
	if !math.is_finite(c.abs_tol) || c.abs_tol < 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'abs_tol must be finite and non-negative')
	}
	if !math.is_finite(c.rel_tol) || c.rel_tol < 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'rel_tol must be finite and non-negative')
	}
	if c.abs_tol == 0.0 && c.rel_tol == 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'at least one of abs_tol or rel_tol must be positive')
	}
}

// strict_gradient_check_config returns a central-difference GradientCheckConfig with NanPolicy.reject.
pub fn strict_gradient_check_config(step f64, abs_tol f64, rel_tol f64) !GradientCheckConfig {
	cfg := GradientCheckConfig{
		method:     .central
		step:       step
		abs_tol:    abs_tol
		rel_tol:    rel_tol
		nan_policy: .reject
	}
	cfg.validate()!
	return cfg
}

// ScalarFn evaluates a scalar primal function f(x).
pub type ScalarFn = fn (f64, voidptr) !f64

// VectorFn evaluates a scalar primal function f(x) over a vector x.
pub type VectorFn = fn ([]f64, voidptr) !f64

// GradientCheckReport summarizes finite-difference comparison diagnostics.
pub struct GradientCheckReport {
pub:
	passed        bool
	max_abs_error f64
	max_rel_error f64
	worst_index   int
	checked_count int
}

// check_derivative compares analytic_deriv against finite differences of f at x.
// Fails closed with err_invalid_policy if x + cfg.step == x (or x - cfg.step == x for central).
pub fn check_derivative(f ScalarFn, x f64, analytic_deriv f64, user_data voidptr, cfg GradientCheckConfig) !GradientCheckReport {
	_ = f
	_ = x
	_ = analytic_deriv
	_ = user_data
	cfg.validate()!
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// check_gradient compares analytic_grad against finite differences of f at x.
// Fails closed with err_invalid_policy if step underflows at any coordinate x[i].
pub fn check_gradient(f VectorFn, x []f64, analytic_grad []f64, user_data voidptr, cfg GradientCheckConfig) !GradientCheckReport {
	_ = f
	_ = x
	_ = analytic_grad
	_ = user_data
	cfg.validate()!
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}
