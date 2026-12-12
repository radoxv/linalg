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

// eval_grad_error evaluates overflow-safe absolute error, relative error, pass/fail
// decision, and log-violation score for a single coordinate. Never passes on non-finite
// values (Inf <= Inf) and avoids overflow when |analytic - numeric| > max_f64.
fn eval_grad_error(analytic f64, numeric f64, cfg GradientCheckConfig) (f64, f64, bool, f64) {
	if !math.is_finite(analytic) || !math.is_finite(numeric) {
		abs_err := math.abs(analytic - numeric)
		rel_err := if math.is_nan(abs_err) { math.nan() } else { math.inf(1) }
		return abs_err, rel_err, false, math.inf(1)
	}
	scale := math.max(math.abs(analytic), math.abs(numeric))
	if scale == 0.0 {
		return 0.0, 0.0, true, math.inf(-1)
	}
	diff_scaled := math.abs((analytic / scale) - (numeric / scale))
	rel_err := diff_scaled
	abs_err := math.abs(analytic - numeric)
	tol_scaled := (cfg.abs_tol / scale) + cfg.rel_tol
	passed := diff_scaled <= tol_scaled
	if passed {
		return abs_err, rel_err, true, math.inf(-1)
	}
	// Overflow-free log-violation score ln(|g - g_hat|) - ln(abs_tol + rel_tol * scale)
	// so worst_index accurately ranks extreme failures like [1e305, 1e308].
	log_err := math.log(diff_scaled) + math.log(scale)
	log_tol := if cfg.abs_tol == 0.0 {
		math.log(cfg.rel_tol) + math.log(scale)
	} else if cfg.rel_tol == 0.0 {
		math.log(cfg.abs_tol)
	} else {
		la := math.log(cfg.abs_tol)
		lb := math.log(cfg.rel_tol) + math.log(scale)
		lm := math.max(la, lb)
		lm + math.log(math.exp(la - lm) + math.exp(lb - lm))
	}
	return abs_err, rel_err, false, log_err - log_tol
}

// check_derivative compares analytic_deriv against finite differences of f at x.
// Fails closed with err_invalid_policy if x + cfg.step == x (or x - cfg.step == x for central),
// or if the finite-difference span overflows.
pub fn check_derivative(f ScalarFn, x f64, analytic_deriv f64, user_data voidptr, cfg GradientCheckConfig) !GradientCheckReport {
	cfg.validate()!
	if f == unsafe { nil } {
		return errors.new_literal(err_nil_callback, .invalid_input, 'nil callback in check_derivative')
	}
	if cfg.nan_policy == .reject && (!math.is_finite(x) || !math.is_finite(analytic_deriv)) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite x or analytic_deriv under reject policy')
	}
	xp := x + cfg.step
	if cfg.nan_policy == .reject && !math.is_finite(xp) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite stepped x under reject policy')
	}
	if xp == x {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'finite-difference step underflows at x')
	}
	mut num_deriv := 0.0
	if cfg.method == .forward {
		span := xp - x
		if !math.is_finite(span) || span == 0.0 {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'finite-difference span overflows or underflows at x')
		}
		fx := f(x, user_data) or { return translate_callback_error(err) }
		fxp := f(xp, user_data) or { return translate_callback_error(err) }
		if cfg.nan_policy == .reject && (!math.is_finite(fx) || !math.is_finite(fxp)) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite function value under reject policy')
		}
		num_deriv = (fxp - fx) / span
	} else {
		xm := x - cfg.step
		if cfg.nan_policy == .reject && !math.is_finite(xm) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite stepped x under reject policy')
		}
		if xm == x {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'finite-difference step underflows at x')
		}
		span := xp - xm
		if !math.is_finite(span) || span == 0.0 {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'finite-difference span overflows or underflows at x')
		}
		fxp := f(xp, user_data) or { return translate_callback_error(err) }
		fxm := f(xm, user_data) or { return translate_callback_error(err) }
		if cfg.nan_policy == .reject && (!math.is_finite(fxp) || !math.is_finite(fxm)) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite function value under reject policy')
		}
		num_deriv = (fxp - fxm) / span
	}
	if cfg.nan_policy == .reject && !math.is_finite(num_deriv) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite finite-difference derivative under reject policy')
	}
	abs_err, rel_err, passed, _ := eval_grad_error(analytic_deriv, num_deriv, cfg)
	return GradientCheckReport{
		passed:        passed
		max_abs_error: abs_err
		max_rel_error: rel_err
		worst_index:   0
		checked_count: 1
	}
}

// check_gradient compares analytic_grad against finite differences of f at x.
// Fails closed with err_invalid_policy if step underflows or span overflows at any coordinate x[i].
pub fn check_gradient(f VectorFn, x []f64, analytic_grad []f64, user_data voidptr, cfg GradientCheckConfig) !GradientCheckReport {
	cfg.validate()!
	if f == unsafe { nil } {
		return errors.new_literal(err_nil_callback, .invalid_input, 'nil callback in check_gradient')
	}
	if x.len == 0 || x.len != analytic_grad.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'empty or mismatched x and analytic_grad lengths')
	}
	for i := 0; i < x.len; i++ {
		if cfg.nan_policy == .reject && (!math.is_finite(x[i]) || !math.is_finite(analytic_grad[i])) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite x or analytic_grad under reject policy')
		}
		xp := x[i] + cfg.step
		if cfg.nan_policy == .reject && !math.is_finite(xp) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite stepped x under reject policy')
		}
		if xp == x[i] {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'finite-difference step underflows at coordinate')
		}
		if cfg.method == .forward {
			if !math.is_finite(xp - x[i]) {
				return errors.new_literal(err_invalid_policy, .invalid_input, 'finite-difference span overflows at coordinate')
			}
		} else {
			xm := x[i] - cfg.step
			if cfg.nan_policy == .reject && !math.is_finite(xm) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite stepped x under reject policy')
			}
			if xm == x[i] {
				return errors.new_literal(err_invalid_policy, .invalid_input, 'finite-difference step underflows at coordinate')
			}
			if !math.is_finite(xp - xm) {
				return errors.new_literal(err_invalid_policy, .invalid_input, 'finite-difference span overflows at coordinate')
			}
		}
	}
	mut work := []f64{len: x.len}
	defer {
		unsafe { work.free() }
	}
	for i := 0; i < x.len; i++ {
		work[i] = x[i]
	}
	mut fx := 0.0
	if cfg.method == .forward {
		fx = f(work, user_data) or { return translate_callback_error(err) }
		if cfg.nan_policy == .reject && !math.is_finite(fx) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite function value under reject policy')
		}
	}
	mut all_passed := true
	mut max_abs_err := 0.0
	mut max_rel_err := 0.0
	mut worst_pass_idx := 0
	mut worst_fail_idx := -1
	mut worst_fail_score := math.inf(-1)
	mut has_nan_err := false
	for i := 0; i < x.len; i++ {
		xi := x[i]
		xp := xi + cfg.step
		mut num_g := 0.0
		if cfg.method == .forward {
			work[i] = xp
			fxp := f(work, user_data) or { return translate_callback_error(err) }
			work[i] = xi
			if cfg.nan_policy == .reject && !math.is_finite(fxp) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite function value under reject policy')
			}
			num_g = (fxp - fx) / (xp - xi)
		} else {
			xm := xi - cfg.step
			work[i] = xp
			fxp := f(work, user_data) or { return translate_callback_error(err) }
			work[i] = xm
			fxm := f(work, user_data) or { return translate_callback_error(err) }
			work[i] = xi
			if cfg.nan_policy == .reject && (!math.is_finite(fxp) || !math.is_finite(fxm)) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite function value under reject policy')
			}
			num_g = (fxp - fxm) / (xp - xm)
		}
		if cfg.nan_policy == .reject && !math.is_finite(num_g) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite finite-difference gradient under reject policy')
		}
		abs_err, rel_err, coord_pass, fail_score := eval_grad_error(analytic_grad[i], num_g,
			cfg)
		if math.is_nan(abs_err) {
			has_nan_err = true
			max_abs_err = math.nan()
			max_rel_err = math.nan()
		} else if !has_nan_err {
			if i == 0 || abs_err > max_abs_err {
				max_abs_err = abs_err
				worst_pass_idx = i
			}
			if rel_err > max_rel_err {
				max_rel_err = rel_err
			}
		}
		if !coord_pass {
			all_passed = false
			if worst_fail_idx < 0 || math.is_nan(fail_score) || fail_score > worst_fail_score {
				worst_fail_idx = i
				worst_fail_score = fail_score
			}
		}
	}
	return GradientCheckReport{
		passed:        all_passed
		max_abs_error: max_abs_err
		max_rel_error: max_rel_err
		worst_index:   if all_passed { worst_pass_idx } else { worst_fail_idx }
		checked_count: x.len
	}
}
