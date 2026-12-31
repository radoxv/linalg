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
	if eval_fn == unsafe { nil } {
		return errors.new_literal(err_nil_callback, .invalid_input, 'objective eval_fn cannot be nil')
	}
	if lower.len == 0 {
		return errors.new_literal(err_invalid_problem, .invalid_input, 'box objective dimension must be positive')
	}
	if lower.len != upper.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'lower and upper bounds length mismatch')
	}
	for i := 0; i < lower.len; i++ {
		li := lower[i]
		ui := upper[i]
		if math.is_nan(li) || math.is_nan(ui) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'box bounds cannot be NaN')
		}
		if li == math.inf(1) || ui == math.inf(-1) || li > ui {
			return errors.new_literal(err_invalid_problem, .invalid_input, 'invalid box bounds')
		}
	}
	mut obj := Objective{
		n:         lower.len
		eval_fn:   eval_fn
		user_data: user_data
		bounded:   true
	}
	mut ok := false
	defer {
		if !ok {
			obj.destroy()
		}
	}
	obj.lowers = memory.buffer[f64](lower.len) or { return translate_memory_error(err) }
	obj.uppers = memory.buffer[f64](upper.len) or { return translate_memory_error(err) }
	for i := 0; i < lower.len; i++ {
		obj.lowers.set(i, lower[i]) or { return translate_memory_error(err) }
		obj.uppers.set(i, upper[i]) or { return translate_memory_error(err) }
	}
	obj.valid = true
	ok = true
	return obj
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
	if !o.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Objective')
	}
	if x.len != o.n || dst.len != o.n {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'input or gradient length mismatch')
	}
	for v in x {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'x contains non-finite value')
		}
	}
	if o.n <= 32 {
		mut grad_storage := [32]f64{}
		// Cast the fixed array directly; V can heap-promote addresses of its elements.
		mut grad_tmp := unsafe {
			[]f64(array{
				data:         voidptr(grad_storage)
				len:          o.n
				cap:          o.n
				element_size: int(sizeof(f64))
				flags:        .nofree | .nogrow
			})
		}
		return o.evaluate_staged(x, mut dst, mut grad_tmp)
	}
	mut grad_tmp := []f64{len: o.n} // vlint:allow(mem-into-direct-alloc): unbounded callback gradient must remain private until validation succeeds
	defer {
		unsafe { grad_tmp.free() }
	}
	return o.evaluate_staged(x, mut dst, mut grad_tmp)
}

fn (o &Objective) evaluate_staged(x []f64, mut dst []f64, mut grad_tmp []f64) !f64 {
	f := o.eval_fn(x, mut grad_tmp, o.user_data) or {
		errors.destroy_error(err)
		return errors.new_literal(err_callback_failed, .unavailable, 'objective callback failed')
	}
	if !math.is_finite(f) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'objective returned non-finite value')
	}
	for g in grad_tmp {
		if !math.is_finite(g) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'objective returned non-finite gradient')
		}
	}
	for i := 0; i < o.n; i++ {
		dst[i] = grad_tmp[i]
	}
	return f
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

fn check_cont_ctx(ctx &bctx.Context, n int, iters int, evals int, dual_res f64) !(bool, Solution) {
	ctx.check() or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == bctx.err_uninitialized {
			return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized context')
		}
		if code == bctx.err_canceled {
			return true, Solution{
				stat:     .canceled
				n_vars:   n
				iters:    iters
				evals:    evals
				dual_res: dual_res
				valid:    true
			}
		}
		if code == bctx.err_deadline_exceeded {
			return true, Solution{
				stat:     .time_limit
				n_vars:   n
				iters:    iters
				evals:    evals
				dual_res: dual_res
				valid:    true
			}
		}
		return errors.new_literal(err_internal, .internal, 'unexpected context error')
	}
	return false, Solution{}
}

fn lbfgs_admit_curvature(ss f64, yy f64, sy f64) (bool, f64, f64) {
	if !math.is_finite(ss) || !math.is_finite(yy) || !math.is_finite(sy) || ss <= 0.0 || yy <= 0.0
		|| sy <= 0.0 {
		return false, 0.0, 0.0
	}
	s_norm := math.sqrt(ss)
	y_norm := math.sqrt(yy)
	rho := 1.0 / sy
	gamma := sy / yy
	if sy > 1e-14 * s_norm * y_norm && math.is_finite(rho) && math.is_finite(gamma) && gamma > 0.0 {
		return true, rho, gamma
	}
	return false, 0.0, 0.0
}

fn clamp_box_val(v f64, l f64, u f64) f64 {
	mut res := v
	if !math.is_inf(l, -1) && res < l {
		res = l
	}
	if !math.is_inf(u, 1) && res > u {
		res = u
	}
	return res
}

fn proj_grad_inf_norm(obj &Objective, x []f64, g []f64) !f64 {
	mut max_v := 0.0
	if !obj.bounded {
		for gi in g {
			ag := math.abs(gi)
			if ag > max_v || math.is_nan(ag) {
				max_v = ag
			}
		}
		return max_v
	}
	// Exact active-set KKT box stationarity residual (avoids x - g cancellation at large |x|).
	for i := 0; i < obj.n; i++ {
		li := obj.lowers.at(i) or { return translate_memory_error(err) }
		ui := obj.uppers.at(i) or { return translate_memory_error(err) }
		gi := g[i]
		mut viol := 0.0
		if math.is_nan(gi) {
			viol = math.nan()
		} else if li == ui {
			viol = 0.0
		} else if x[i] <= li {
			viol = if gi < 0.0 { -gi } else { 0.0 }
		} else if x[i] >= ui {
			viol = if gi > 0.0 { gi } else { 0.0 }
		} else {
			viol = math.abs(gi)
		}
		if viol > max_v || math.is_nan(viol) {
			max_v = viol
		}
	}
	return max_v
}

fn box_violation(obj &Objective, x []f64) !f64 {
	if !obj.bounded {
		return 0.0
	}
	mut max_v := 0.0
	for i := 0; i < obj.n; i++ {
		li := obj.lowers.at(i) or { return translate_memory_error(err) }
		ui := obj.uppers.at(i) or { return translate_memory_error(err) }
		if !math.is_inf(li, -1) {
			v := li - x[i]
			if v > max_v {
				max_v = v
			}
		}
		if !math.is_inf(ui, 1) {
			v := x[i] - ui
			if v > max_v {
				max_v = v
			}
		}
	}
	return max_v
}

fn build_cont_primal_solution(stat SolveStatus, x []f64, obj_val f64, iters int, evals int, primal_res f64, dual_res f64) !Solution {
	n := x.len
	if !math.is_finite(obj_val) || !math.is_finite(primal_res) || !math.is_finite(dual_res) {
		return Solution{
			stat:     .numerical_failure
			n_vars:   n
			iters:    iters
			evals:    evals
			dual_res: dual_res
			valid:    true
		}
	}
	for xi in x {
		if !math.is_finite(xi) {
			return Solution{
				stat:     .numerical_failure
				n_vars:   n
				iters:    iters
				evals:    evals
				dual_res: dual_res
				valid:    true
			}
		}
	}
	mut primal_buf := memory.buffer[f64](n) or { return translate_memory_error(err) }
	mut ok := false
	defer {
		if !ok {
			primal_buf.destroy()
		}
	}
	for i := 0; i < n; i++ {
		primal_buf.set(i, x[i]) or { return translate_memory_error(err) }
	}
	ok = true
	return Solution{
		stat:       stat
		n_vars:     n
		primal_buf: primal_buf
		has_buf:    true
		obj_val:    obj_val
		iters:      iters
		evals:      evals
		primal_res: primal_res
		dual_res:   dual_res
		valid:      true
	}
}

// minimize minimizes obj starting from feasible x0 under ctx and explicit cfg.
// Rejects uninitialized ctx or obj (err_uninitialized), infeasible x0 outside box bounds
// without silent projection (err_invalid_problem), or bounded obj with .lbfgs (err_invalid_problem).
// Returns Solution with explicit SolveStatus (.optimal, .approximate, .iteration_limit,
// .time_limit, .canceled, or .numerical_failure).
pub fn minimize(ctx &bctx.Context, obj &Objective, x0 []f64, cfg ContinuousConfig) !Solution {
	cfg.validate()!
	if !obj.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Objective')
	}
	stopped0, sol0 := check_cont_ctx(ctx, obj.n, 0, 0, 0.0)!
	if stopped0 {
		return sol0
	}
	if x0.len != obj.n {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'x0 length mismatch')
	}
	for v in x0 {
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'x0 contains non-finite value')
		}
	}
	if obj.bounded {
		if cfg.method == .lbfgs {
			return errors.new_literal(err_invalid_problem, .invalid_input, 'L-BFGS does not support box-constrained objectives')
		}
		for i := 0; i < obj.n; i++ {
			li := obj.lowers.at(i) or { return translate_memory_error(err) }
			ui := obj.uppers.at(i) or { return translate_memory_error(err) }
			if (!math.is_inf(li, -1) && x0[i] < li) || (!math.is_inf(ui, 1) && x0[i] > ui) {
				return errors.new_literal(err_invalid_problem, .invalid_input, 'initial point x0 violates box bounds')
			}
		}
	}

	n := obj.n
	mut x := []f64{len: n}
	mut g := []f64{len: n}
	mut d := []f64{len: n}
	mut x_trial := []f64{len: n}
	mut g_trial := []f64{len: n}
	mut s_vec := []f64{len: n}
	mut y_vec := []f64{len: n}
	defer {
		unsafe {
			x.free()
			g.free()
			d.free()
			x_trial.free()
			g_trial.free()
			s_vec.free()
			y_vec.free()
		}
	}
	for i := 0; i < n; i++ {
		x[i] = x0[i]
	}

	hist_cap := if cfg.method == .lbfgs { cfg.history_size } else { 0 }
	hist_cells := if hist_cap > 0 {
		cells := memory.checked_mul_u64(u64(hist_cap), u64(n)) or {
			return translate_memory_error(err)
		}
		if cells > u64(max_int) || !memory.check_array_metadata_cap(int(cells), u64(sizeof(f64))) {
			return errors.new_literal(err_overflow, .invalid_input, 'L-BFGS history buffer overflows')
		}
		int(cells)
	} else {
		0
	}
	mut s_hist := []f64{len: hist_cells}
	mut y_hist := []f64{len: hist_cells}
	mut rho_hist := []f64{len: hist_cap}
	mut alpha_hist := []f64{len: hist_cap}
	defer {
		unsafe {
			s_hist.free()
			y_hist.free()
			rho_hist.free()
			alpha_hist.free()
		}
	}
	mut hist_head := 0
	mut hist_count := 0
	mut gamma_scale := 1.0

	mut evals := 1
	mut f := obj.eval_fn(x, mut g, obj.user_data) or {
		errors.destroy_error(err)
		return Solution{
			stat:   .numerical_failure
			n_vars: n
			evals:  evals
			valid:  true
		}
	}
	if !math.is_finite(f) {
		return Solution{
			stat:   .numerical_failure
			n_vars: n
			evals:  evals
			valid:  true
		}
	}
	for gi in g {
		if !math.is_finite(gi) {
			return Solution{
				stat:   .numerical_failure
				n_vars: n
				evals:  evals
				valid:  true
			}
		}
	}

	mut iters := 0
	mut has_prev_step := false
	mut dual_res := proj_grad_inf_norm(obj, x, g)!

	for {
		stopped, sol := check_cont_ctx(ctx, n, iters, evals, dual_res)!
		if stopped {
			return sol
		}
		dual_res = proj_grad_inf_norm(obj, x, g)!
		if dual_res <= cfg.grad_tol {
			primal_res := box_violation(obj, x)!
			return build_cont_primal_solution(.optimal, x, f, iters, evals, primal_res,
				dual_res)
		}
		if iters >= cfg.max_iterations || evals >= cfg.max_evals {
			break
		}

		mut alpha_init := cfg.initial_step
		if cfg.method == .gradient_descent {
			for i := 0; i < n; i++ {
				d[i] = -g[i]
			}
			if has_prev_step {
				mut ss := 0.0
				mut sy := 0.0
				for i := 0; i < n; i++ {
					ss += s_vec[i] * s_vec[i]
					sy += s_vec[i] * y_vec[i]
				}
				if math.is_finite(ss) && math.is_finite(sy) && sy > 1e-14 * ss && ss > 0.0 {
					mut bb := ss / sy
					if bb < 1e-12 {
						bb = 1e-12
					} else if bb > 1e12 {
						bb = 1e12
					}
					alpha_init = bb
				}
			}
		} else {
			// L-BFGS two-loop recursion.
			for i := 0; i < n; i++ {
				d[i] = g[i]
			}
			for k := 0; k < hist_count; k++ {
				slot := (hist_head - 1 - k + hist_cap) % hist_cap
				off := slot * n
				mut q_dot := 0.0
				for i := 0; i < n; i++ {
					q_dot += s_hist[off + i] * d[i]
				}
				a := rho_hist[slot] * q_dot
				alpha_hist[k] = a
				for i := 0; i < n; i++ {
					d[i] -= a * y_hist[off + i]
				}
			}
			for i := 0; i < n; i++ {
				d[i] *= gamma_scale
			}
			for k := hist_count - 1; k >= 0; k-- {
				slot := (hist_head - 1 - k + hist_cap) % hist_cap
				off := slot * n
				mut y_dot := 0.0
				for i := 0; i < n; i++ {
					y_dot += y_hist[off + i] * d[i]
				}
				beta := rho_hist[slot] * y_dot
				diff := alpha_hist[k] - beta
				for i := 0; i < n; i++ {
					d[i] += diff * s_hist[off + i]
				}
			}
			mut gd := 0.0
			for i := 0; i < n; i++ {
				d[i] = -d[i]
				gd += g[i] * d[i]
			}
			if !math.is_finite(gd) || gd >= 0.0 {
				for i := 0; i < n; i++ {
					d[i] = -g[i]
				}
			}
		}

		// Line search: Wolfe bracket-and-bisect for L-BFGS, Armijo backtracking for projected GD.
		mut alpha := alpha_init
		mut accepted := false
		mut f_trial := f
		mut step_inf := 0.0
		mut cb_failed := false
		if cfg.method == .lbfgs {
			mut alpha_lo := 0.0
			mut alpha_hi := math.inf(1)
			mut has_armijo := false
			mut f_best := f
			for bt := 0; bt < 32; bt++ {
				stopped_bt, sol_bt := check_cont_ctx(ctx, n, iters, evals, dual_res)!
				if stopped_bt {
					return sol_bt
				}
				if evals >= cfg.max_evals {
					break
				}
				step_inf = 0.0
				mut pred_dot := 0.0
				mut trial_coords_finite := true
				for i := 0; i < n; i++ {
					xi := x[i] + alpha * d[i]
					if !math.is_finite(xi) {
						trial_coords_finite = false
						break
					}
					x_trial[i] = xi
					diff := xi - x[i]
					pred_dot += g[i] * diff
					ad := math.abs(diff)
					if ad > step_inf {
						step_inf = ad
					}
				}
				if !trial_coords_finite || !math.is_finite(pred_dot) || pred_dot > 0.0 {
					alpha_hi = alpha
					alpha = if alpha_lo == 0.0 {
						alpha * cfg.backtrack_ratio
					} else {
						alpha_lo + 0.5 * (alpha_hi - alpha_lo)
					}
					if !math.is_finite(alpha) || alpha <= 0.0 {
						break
					}
					continue
				}
				if step_inf == 0.0 || (bt > 0 && step_inf <= cfg.step_tol) {
					break
				}
				evals++
				mut trial_ok := true
				f_trial = obj.eval_fn(x_trial, mut g_trial, obj.user_data) or {
					errors.destroy_error(err)
					cb_failed = true
					trial_ok = false
					0.0
				}
				if cb_failed {
					break
				}
				if !math.is_finite(f_trial) {
					trial_ok = false
				} else {
					for gi in g_trial {
						if !math.is_finite(gi) {
							trial_ok = false
							break
						}
					}
				}
				mut armijo_ok := trial_ok && f_trial <= f + cfg.armijo_c1 * pred_dot
				plateau_round := f_trial == f && f + cfg.armijo_c1 * pred_dot == f
				mut scaled_pred := 0.0
				mut scaled_trial := 0.0
				mut used_scaled := false
				if armijo_ok && (pred_dot == 0.0 || plateau_round) {
					used_scaled = true
					for i := 0; i < n; i++ {
						du := (x_trial[i] - x[i]) / step_inf
						scaled_pred += (g[i] / dual_res) * du
						scaled_trial += (g_trial[i] / dual_res) * du
					}
					// Reject non-descent or overshoot/oscillation (equal or larger opposite slope)
					// while allowing downhill plateau steps (scaled_trial < 0) to trigger Wolfe expansion.
					if !math.is_finite(scaled_pred) || !math.is_finite(scaled_trial)
						|| scaled_pred >= 0.0
						|| (plateau_round && scaled_trial >= math.abs(scaled_pred)) {
						armijo_ok = false
					}
				}
				if !armijo_ok {
					alpha_hi = alpha
					alpha = if alpha_lo == 0.0 {
						alpha * cfg.backtrack_ratio
					} else {
						alpha_lo + 0.5 * (alpha_hi - alpha_lo)
					}
					if !math.is_finite(alpha) || alpha <= 0.0 {
						break
					}
					continue
				}
				// Armijo satisfied; check weak Wolfe curvature condition scaled by step (x_trial - x).
				mut wolfe_ok := false
				if used_scaled {
					wolfe_ok = math.is_finite(scaled_trial) && math.is_finite(scaled_pred)
						&& scaled_trial >= 0.9 * scaled_pred
				} else {
					mut trial_dot := 0.0
					for i := 0; i < n; i++ {
						trial_dot += g_trial[i] * (x_trial[i] - x[i])
					}
					wolfe_ok = math.is_finite(trial_dot) && trial_dot >= 0.9 * pred_dot
				}
				if wolfe_ok {
					accepted = true
					break
				}
				alpha_lo = alpha
				if !plateau_round || math.abs(scaled_trial) < math.abs(scaled_pred) {
					has_armijo = true
					f_best = f_trial
					for i := 0; i < n; i++ {
						s_vec[i] = x_trial[i]
						y_vec[i] = g_trial[i]
					}
				}
				if math.is_inf(alpha_hi, 1) {
					alpha *= 2.0
				} else {
					alpha = alpha_lo + 0.5 * (alpha_hi - alpha_lo)
				}
				if !math.is_finite(alpha) {
					break
				}
				if !math.is_inf(alpha_hi, 1) && (alpha_hi - alpha_lo) <= 1e-15 * alpha_hi {
					break
				}
			}
			if !cb_failed && !accepted && has_armijo {
				accepted = true
				f_trial = f_best
				step_inf = 0.0
				for i := 0; i < n; i++ {
					x_trial[i] = s_vec[i]
					g_trial[i] = y_vec[i]
					ad := math.abs(x_trial[i] - x[i])
					if ad > step_inf {
						step_inf = ad
					}
				}
			}
		} else {
			for bt := 0; bt < 64; bt++ {
				stopped_bt, sol_bt := check_cont_ctx(ctx, n, iters, evals, dual_res)!
				if stopped_bt {
					return sol_bt
				}
				if evals >= cfg.max_evals {
					break
				}
				mut pred_dot := 0.0
				step_inf = 0.0
				mut trial_coords_finite := true
				for i := 0; i < n; i++ {
					mut xi := x[i] + alpha * d[i]
					if !math.is_finite(xi) {
						trial_coords_finite = false
						break
					}
					if obj.bounded {
						li := obj.lowers.at(i) or { return translate_memory_error(err) }
						ui := obj.uppers.at(i) or { return translate_memory_error(err) }
						xi = clamp_box_val(xi, li, ui)
					}
					if !math.is_finite(xi) {
						trial_coords_finite = false
						break
					}
					x_trial[i] = xi
					diff := xi - x[i]
					pred_dot += g[i] * diff
					ad := math.abs(diff)
					if ad > step_inf {
						step_inf = ad
					}
				}
				if !trial_coords_finite {
					alpha *= cfg.backtrack_ratio
					if !math.is_finite(alpha) || alpha <= 0.0 {
						break
					}
					continue
				}
				if bt > 0 && step_inf <= cfg.step_tol {
					break
				}
				evals++
				mut trial_ok := true
				f_trial = obj.eval_fn(x_trial, mut g_trial, obj.user_data) or {
					errors.destroy_error(err)
					cb_failed = true
					trial_ok = false
					0.0
				}
				if cb_failed {
					break
				}
				if !math.is_finite(f_trial) {
					trial_ok = false
				} else {
					for gi in g_trial {
						if !math.is_finite(gi) {
							trial_ok = false
							break
						}
					}
				}
				if trial_ok && f_trial <= f + cfg.armijo_c1 * pred_dot {
					accepted = true
					break
				}
				alpha *= cfg.backtrack_ratio
				if alpha <= 0.0 {
					break
				}
			}
		}

		if cb_failed {
			return Solution{
				stat:     .numerical_failure
				n_vars:   n
				iters:    iters
				evals:    evals
				dual_res: dual_res
				valid:    true
			}
		}
		if !accepted {
			if evals >= cfg.max_evals || dual_res <= cfg.approx_grad_tol {
				break
			}
			return Solution{
				stat:     .numerical_failure
				n_vars:   n
				iters:    iters
				evals:    evals
				dual_res: dual_res
				valid:    true
			}
		}

		mut sy := 0.0
		mut yy := 0.0
		mut ss := 0.0
		for i := 0; i < n; i++ {
			si := x_trial[i] - x[i]
			yi := g_trial[i] - g[i]
			s_vec[i] = si
			y_vec[i] = yi
			sy += si * yi
			yy += yi * yi
			ss += si * si
			x[i] = x_trial[i]
			g[i] = g_trial[i]
		}
		f = f_trial
		iters++
		has_prev_step = true

		if cfg.method == .lbfgs {
			admit, rho, gamma := lbfgs_admit_curvature(ss, yy, sy)
			if admit {
				off := hist_head * n
				for i := 0; i < n; i++ {
					s_hist[off + i] = s_vec[i]
					y_hist[off + i] = y_vec[i]
				}
				rho_hist[hist_head] = rho
				gamma_scale = gamma
				hist_head = (hist_head + 1) % hist_cap
				if hist_count < hist_cap {
					hist_count++
				}
			}
		}

		if step_inf <= cfg.step_tol {
			stopped_end, sol_end := check_cont_ctx(ctx, n, iters, evals, dual_res)!
			if stopped_end {
				return sol_end
			}
			dual_res = proj_grad_inf_norm(obj, x, g)!
			primal_res_st := box_violation(obj, x)!
			if dual_res <= cfg.grad_tol {
				return build_cont_primal_solution(.optimal, x, f, iters, evals, primal_res_st,
					dual_res)
			}
			if dual_res <= cfg.approx_grad_tol {
				return build_cont_primal_solution(.approximate, x, f, iters, evals, primal_res_st,
					dual_res)
			}
			if iters < cfg.max_iterations && evals < cfg.max_evals {
				return Solution{
					stat:       .numerical_failure
					n_vars:     n
					iters:      iters
					evals:      evals
					primal_res: primal_res_st
					dual_res:   dual_res
					valid:      true
				}
			}
			break
		}
	}

	stopped_final, sol_final := check_cont_ctx(ctx, n, iters, evals, dual_res)!
	if stopped_final {
		return sol_final
	}
	dual_res = proj_grad_inf_norm(obj, x, g)!
	primal_res := box_violation(obj, x)!
	if dual_res <= cfg.grad_tol {
		return build_cont_primal_solution(.optimal, x, f, iters, evals, primal_res,
			dual_res)
	}
	if dual_res <= cfg.approx_grad_tol {
		return build_cont_primal_solution(.approximate, x, f, iters, evals, primal_res,
			dual_res)
	}
	return Solution{
		stat:       .iteration_limit
		n_vars:     n
		iters:      iters
		evals:      evals
		primal_res: primal_res
		dual_res:   dual_res
		valid:      true
	}
}
