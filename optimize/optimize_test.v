module optimize

import base.clock
import base.context as bctx
import base.errors
import math

fn rosenbrock_eval(x []f64, mut grad []f64, _ voidptr) !f64 {
	x0 := x[0]
	x1 := x[1]
	t1 := 1.0 - x0
	t2 := x1 - x0 * x0
	grad[0] = -2.0 * t1 - 400.0 * x0 * t2
	grad[1] = 200.0 * t2
	return t1 * t1 + 100.0 * t2 * t2
}

fn quadratic_eval(x []f64, mut grad []f64, _ voidptr) !f64 {
	mut f := 0.0
	for i := 0; i < x.len; i++ {
		grad[i] = x[i]
		f += 0.5 * x[i] * x[i]
	}
	return f
}

fn failing_eval(_ []f64, mut _ []f64, _ voidptr) !f64 {
	return errors.new_literal(err_callback_failed, .unavailable, 'boom')
}

fn nan_eval(_ []f64, mut grad []f64, _ voidptr) !f64 {
	grad[0] = math.nan()
	return 1.0
}

fn test_optimize_interface_validation() {
	if _ := (ProblemLimits{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_limit
		errors.destroy_error(err)
	}
	if _ := (LpSolverConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_limit
		errors.destroy_error(err)
	}
	if _ := (ContinuousConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := new_problem(.unset, ProblemLimits{ max_vars: 2, max_constraints: 2 }) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
}

fn test_lp_maximize_and_primal_extraction() ! {
	mut p := new_problem(.maximize, ProblemLimits{
		max_vars:        2
		max_constraints: 3
	})!
	defer {
		p.destroy()
	}
	v0 := p.add_variable(3.0, 0.0, math.inf(1))!
	v1 := p.add_variable(5.0, 0.0, math.inf(1))!
	c0 := [1.0, 0.0]
	c1 := [0.0, 2.0]
	c2 := [3.0, 2.0]
	defer {
		unsafe {
			c0.free()
			c1.free()
			c2.free()
		}
	}
	_ = p.add_constraint(c0, .le, 4.0)!
	_ = p.add_constraint(c1, .le, 12.0)!
	_ = p.add_constraint(c2, .le, 18.0)!

	solver := new_solver(strict_lp_config(64)!)!
	ctx := bctx.background()
	mut sol := solver.solve(&ctx, &p)!
	defer {
		sol.destroy()
	}
	assert sol.is_valid()
	assert sol.status() == .optimal
	assert sol.has_primal()
	assert math.abs((sol.objective() or { return error('missing obj') }) - 36.0) < 1e-8
	x0 := sol.value(v0) or { return error('missing v0') }
	x1 := sol.value(v1) or { return error('missing v1') }
	assert math.abs(x0 - 2.0) < 1e-8
	assert math.abs(x1 - 6.0) < 1e-8
}

fn test_lp_general_bounds_eq_ge_fixed_free() ! {
	mut p := new_problem(.minimize, ProblemLimits{
		max_vars:        4
		max_constraints: 4
	})!
	defer {
		p.destroy()
	}
	v0 := p.add_variable(2.0, -2.0, 5.0)!
	v1 := p.add_variable(1.0, 0.0, 10.0)!
	v2 := p.add_variable(2.0, 3.0, 3.0)! // fixed x2 == 3
	v3 := p.add_variable(1.0, math.inf(-1), 4.0)! // upper-only x3 <= 4
	c0 := [1.0, 1.0, 0.0, 0.0]
	c1 := [0.0, 0.0, 1.0, 1.0]
	defer {
		unsafe {
			c0.free()
			c1.free()
		}
	}
	_ = p.add_constraint(c0, .ge, 2.0)!
	_ = p.add_constraint(c1, .eq, 5.0)! // forces x3 == 2

	solver := new_solver(strict_lp_config(64)!)!
	ctx := bctx.background()
	mut sol := solver.solve(&ctx, &p)!
	defer {
		sol.destroy()
	}
	assert sol.status() == .optimal
	assert math.abs((sol.value(v0) or { return error('v0') }) - (-2.0)) < 1e-8
	assert math.abs((sol.value(v1) or { return error('v1') }) - 4.0) < 1e-8
	assert math.abs((sol.value(v2) or { return error('v2') }) - 3.0) < 1e-8
	assert math.abs((sol.value(v3) or { return error('v3') }) - 2.0) < 1e-8
}

fn test_lp_redundant_eq_and_no_constraints() ! {
	mut p0 := new_problem(.minimize, ProblemLimits{
		max_vars:        2
		max_constraints: 1
	})!
	defer {
		p0.destroy()
	}
	v0 := p0.add_variable(2.0, 1.0, 5.0)!
	v1 := p0.add_variable(-3.0, math.inf(-1), 4.0)! // min -3*x1 s.t. x1 <= 4 -> x1 = 4
	solver := new_solver(strict_lp_config(64)!)!
	ctx := bctx.background()
	mut sol0 := solver.solve(&ctx, &p0)!
	defer {
		sol0.destroy()
	}
	assert sol0.status() == .optimal
	assert math.abs((sol0.value(v0) or { return error('v0') }) - 1.0) < 1e-8
	assert math.abs((sol0.value(v1) or { return error('v1') }) - 4.0) < 1e-8

	// Redundant equality constraint
	mut p1 := new_problem(.minimize, ProblemLimits{
		max_vars:        2
		max_constraints: 2
	})!
	defer {
		p1.destroy()
	}
	_ = p1.add_variable(1.0, 0.0, 10.0)!
	_ = p1.add_variable(2.0, 0.0, 10.0)!
	r0 := [1.0, 1.0]
	r1 := [2.0, 2.0]
	defer {
		unsafe {
			r0.free()
			r1.free()
		}
	}
	_ = p1.add_constraint(r0, .eq, 4.0)!
	_ = p1.add_constraint(r1, .eq, 8.0)!
	mut sol1 := solver.solve(&ctx, &p1)!
	defer {
		sol1.destroy()
	}
	assert sol1.status() == .optimal
	assert math.abs((sol1.objective() or { return error('obj') }) - 4.0) < 1e-8
}

fn test_lp_beale_anticycling_and_infeasible_unbounded() ! {
	// Beale's classic cycling LP (min -0.75 x0 + 20 x1 - 0.5 x2 + 6 x3)
	mut pb := new_problem(.minimize, ProblemLimits{
		max_vars:        4
		max_constraints: 3
	})!
	defer {
		pb.destroy()
	}
	_ = pb.add_variable(-0.75, 0.0, math.inf(1))!
	_ = pb.add_variable(20.0, 0.0, math.inf(1))!
	_ = pb.add_variable(-0.5, 0.0, math.inf(1))!
	_ = pb.add_variable(6.0, 0.0, math.inf(1))!
	b0 := [0.25, -8.0, -1.0, 9.0]
	b1 := [0.5, -12.0, -0.5, 3.0]
	b2 := [0.0, 0.0, 1.0, 0.0]
	defer {
		unsafe {
			b0.free()
			b1.free()
			b2.free()
		}
	}
	_ = pb.add_constraint(b0, .le, 0.0)!
	_ = pb.add_constraint(b1, .le, 0.0)!
	_ = pb.add_constraint(b2, .le, 1.0)!
	solver := new_solver(strict_lp_config(64)!)!
	ctx := bctx.background()
	mut sol_b := solver.solve(&ctx, &pb)!
	defer {
		sol_b.destroy()
	}
	assert sol_b.status() == .optimal
	assert math.abs((sol_b.objective() or { return error('beale') }) - (-1.25)) < 1e-8

	// Infeasible
	mut pi := new_problem(.minimize, ProblemLimits{
		max_vars:        2
		max_constraints: 2
	})!
	defer {
		pi.destroy()
	}
	vi := pi.add_variable(1.0, 0.0, math.inf(1))!
	_ = pi.add_variable(1.0, 0.0, math.inf(1))!
	ci := [1.0, 1.0]
	defer {
		unsafe { ci.free() }
	}
	_ = pi.add_constraint(ci, .le, 2.0)!
	_ = pi.add_constraint(ci, .ge, 5.0)!
	mut sol_i := solver.solve(&ctx, &pi)!
	defer {
		sol_i.destroy()
	}
	assert sol_i.status() == .infeasible
	assert !sol_i.has_primal()
	assert sol_i.value(vi) == none
	assert sol_i.objective() == none
	mut dst := []f64{len: 2}
	defer {
		unsafe { dst.free() }
	}
	if _ := sol_i.copy_values_into(mut dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_no_primal_solution
		errors.destroy_error(err)
	}

	// Unbounded
	mut pu := new_problem(.maximize, ProblemLimits{
		max_vars:        2
		max_constraints: 1
	})!
	defer {
		pu.destroy()
	}
	vu := pu.add_variable(1.0, 0.0, math.inf(1))!
	_ = pu.add_variable(1.0, 0.0, math.inf(1))!
	cu := [1.0, -1.0]
	defer {
		unsafe { cu.free() }
	}
	_ = pu.add_constraint(cu, .le, 1.0)!
	mut sol_u := solver.solve(&ctx, &pu)!
	defer {
		sol_u.destroy()
	}
	assert sol_u.status() == .unbounded
	assert !sol_u.has_primal()
	assert sol_u.value(vu) == none
}

fn test_lp_context_cancel_deadline_and_varid_isolation() ! {
	mut p1 := new_problem(.maximize, ProblemLimits{
		max_vars:        2
		max_constraints: 2
	})!
	defer {
		p1.destroy()
	}
	v1 := p1.add_variable(3.0, 0.0, 4.0)!
	_ = p1.add_variable(5.0, 0.0, 6.0)!
	c1 := [3.0, 2.0]
	defer {
		unsafe { c1.free() }
	}
	_ = p1.add_constraint(c1, .le, 18.0)!

	mut p2 := new_problem(.minimize, ProblemLimits{
		max_vars:        2
		max_constraints: 1
	})!
	defer {
		p2.destroy()
	}
	v2 := p2.add_variable(1.0, 0.0, 5.0)!
	_ = p2.add_variable(1.0, 0.0, 5.0)!
	assert v1.is_valid() && v2.is_valid()

	solver := new_solver(strict_lp_config(64)!)!
	bg := bctx.background()
	mut sol2 := solver.solve(&bg, &p2)!
	defer {
		sol2.destroy()
	}
	assert sol2.value(v2) != none
	assert sol2.value(v1) == none
	assert sol2.value(VarId{}) == none

	// Canceled context
	mut root := bctx.background()
	mut cctx, mut cancel := bctx.with_cancel(mut root, bctx.ContextOptions{
		max_callbacks: 2
		max_children:  2
	})!
	defer {
		cancel.close()
		cctx.destroy()
	}
	cancel.cancel()
	mut sol_c := solver.solve(&cctx, &p1)!
	defer {
		sol_c.destroy()
	}
	assert sol_c.status() == .canceled
	assert !sol_c.has_primal()

	// Deadline with ManualClock
	ts0 := clock.new_timestamp(0, 0, 0, .utc_z, 0, .manual)!
	mut mclk := clock.new_manual_clock(ts0, 1000)!
	defer {
		mclk.destroy()
	}
	mref := mclk.monotonic_source()!
	mut mroot := bctx.background_with_clock(mref)!
	mut dctx, mut dcancel := bctx.with_deadline(mut mroot, 2000, bctx.ContextOptions{
		max_callbacks: 2
		max_children:  2
	})!
	defer {
		dcancel.close()
		dctx.destroy()
	}
	mclk.advance(2000)!
	mut sol_d := solver.solve(&dctx, &p1)!
	defer {
		sol_d.destroy()
	}
	assert sol_d.status() == .time_limit
	assert !sol_d.has_primal()

	// Uninitialized context
	uninit := bctx.Context{}
	if _ := solver.solve(&uninit, &p1) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
}

fn test_problem_atomicity_and_rejections() ! {
	mut p := new_problem(.minimize, ProblemLimits{
		max_vars:        2
		max_constraints: 1
	})!
	defer {
		p.destroy()
	}
	_ = p.add_variable(1.0, 0.0, 5.0)!
	c := [1.0]
	defer {
		unsafe { c.free() }
	}
	_ = p.add_constraint(c, .le, 3.0)!

	// add_variable after add_constraint fails atomically
	if _ := p.add_variable(1.0, 0.0, 5.0) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_problem
		errors.destroy_error(err)
	}
	assert p.var_count() == 1
	assert p.constraint_count() == 1
}

fn test_continuous_lbfgs_and_box_pgd() ! {
	mut obj_r := new_objective(2, rosenbrock_eval, unsafe { nil })!
	defer {
		obj_r.destroy()
	}
	x0_r := [-1.2, 1.0]
	defer {
		unsafe { x0_r.free() }
	}
	ctx := bctx.background()
	mut sol_r := minimize(&ctx, &obj_r, x0_r, strict_lbfgs_config(200, 500, 10)!)!
	defer {
		sol_r.destroy()
	}
	assert sol_r.status() == .optimal
	assert math.abs((sol_r.value_at(0) or { return error('x0') }) - 1.0) < 1e-5
	assert math.abs((sol_r.value_at(1) or { return error('x1') }) - 1.0) < 1e-5

	// Box-constrained PGD hitting active lower bounds
	lo := [1.0, 2.0]
	hi := [4.0, 5.0]
	x0_b := [2.0, 3.0]
	defer {
		unsafe {
			lo.free()
			hi.free()
			x0_b.free()
		}
	}
	mut obj_b := new_box_objective(lo, hi, quadratic_eval, unsafe { nil })!
	defer {
		obj_b.destroy()
	}
	mut sol_b := minimize(&ctx, &obj_b, x0_b, strict_projected_gd_config(100, 300)!)!
	defer {
		sol_b.destroy()
	}
	assert sol_b.status() == .optimal
	assert math.abs((sol_b.value_at(0) or { return error('b0') }) - 1.0) < 1e-7
	assert math.abs((sol_b.value_at(1) or { return error('b1') }) - 2.0) < 1e-7

	// Infeasible x0 rejected without silent projection
	bad_x0 := [0.5, 3.0]
	defer {
		unsafe { bad_x0.free() }
	}
	if _ := minimize(&ctx, &obj_b, bad_x0, strict_projected_gd_config(10, 20)!) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_problem
		errors.destroy_error(err)
	}

	// Bounded objective rejects .lbfgs
	if _ := minimize(&ctx, &obj_b, x0_b, strict_lbfgs_config(10, 20, 5)!) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_problem
		errors.destroy_error(err)
	}
}

fn test_continuous_evaluate_into_atomicity_and_failures() ! {
	mut obj_fail := new_objective(2, failing_eval, unsafe { nil })!
	defer {
		obj_fail.destroy()
	}
	x := [1.0, 2.0]
	mut dst := [9.0, 8.0]
	defer {
		unsafe {
			x.free()
			dst.free()
		}
	}
	if _ := obj_fail.evaluate_into(x, mut dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_callback_failed
		errors.destroy_error(err)
	}
	assert dst[0] == 9.0 && dst[1] == 8.0

	ctx := bctx.background()
	mut sol_fail := minimize(&ctx, &obj_fail, x, strict_lbfgs_config(10, 20, 5)!)!
	defer {
		sol_fail.destroy()
	}
	assert sol_fail.status() == .numerical_failure
	assert !sol_fail.has_primal()

	mut obj_nan := new_objective(2, nan_eval, unsafe { nil })!
	defer {
		obj_nan.destroy()
	}
	if _ := obj_nan.evaluate_into(x, mut dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert dst[0] == 9.0 && dst[1] == 8.0

	mut sol_nan := minimize(&ctx, &obj_nan, x, strict_lbfgs_config(10, 20, 5)!)!
	defer {
		sol_nan.destroy()
	}
	assert sol_nan.status() == .numerical_failure
	assert !sol_nan.has_primal()
}

fn test_continuous_evaluate_into_aliased_dst_at_scratch_boundary() ! {
	for n in 32 .. 34 {
		mut x := []f64{len: n, init: 3.0}
		defer {
			unsafe { x.free() }
		}
		mut obj := new_objective(n, nan_eval, unsafe { nil })!
		defer {
			obj.destroy()
		}
		if _ := obj.evaluate_into(x, mut x) {
			assert false
		} else {
			assert errors.code_of(err) == err_nan_or_inf
			errors.destroy_error(err)
		}
		for v in x {
			assert v == 3.0
		}
	}
}

fn linear_x_eval(x []f64, mut grad []f64, _ voidptr) !f64 {
	grad[0] = 1.0
	return x[0]
}

fn atan_2x_eval(x []f64, mut grad []f64, _ voidptr) !f64 {
	grad[0] = 2.0 / (1.0 + x[0] * x[0])
	return 2.0 * math.atan(x[0])
}

fn cancel_at_zero_eval(x []f64, mut grad []f64, ud voidptr) !f64 {
	grad[0] = x[0]
	if math.abs(x[0]) < 1e-12 {
		mut c := unsafe { &bctx.Cancel(ud) }
		c.cancel()
	}
	return 0.5 * x[0] * x[0]
}

fn test_optimize_numerical_edge_regressions() ! {
	bg := bctx.background()
	solver := new_solver(strict_lp_config(64)!)!

	// 1. Simplex: tiny positive leaving entry (<= pivot_tol) yields .numerical_failure, NOT .unbounded.
	mut p_tiny := new_problem(.maximize, ProblemLimits{
		max_vars:        1
		max_constraints: 1
	})!
	defer {
		p_tiny.destroy()
	}
	_ = p_tiny.add_variable(1.0, 0.0, math.inf(1))!
	r_tiny := [1e-13]
	defer {
		unsafe { r_tiny.free() }
	}
	_ = p_tiny.add_constraint(r_tiny, .le, 1.0)!
	mut s_tiny := solver.solve(&bg, &p_tiny)!
	defer {
		s_tiny.destroy()
	}
	assert s_tiny.status() == .numerical_failure && !s_tiny.has_primal()

	// 2. Simplex: bound-shift overflow yields .numerical_failure, NOT .infeasible or .unbounded.
	mut p_ov1 := new_problem(.minimize, ProblemLimits{
		max_vars:        2
		max_constraints: 1
	})!
	defer {
		p_ov1.destroy()
	}
	_ = p_ov1.add_variable(0.0, 2.0, 2.0)!
	_ = p_ov1.add_variable(0.0, 2.0, 2.0)!
	r_ov := [1e308, -1e308]
	defer {
		unsafe { r_ov.free() }
	}
	_ = p_ov1.add_constraint(r_ov, .eq, 0.0)!
	mut s_ov1 := solver.solve(&bg, &p_ov1)!
	defer {
		s_ov1.destroy()
	}
	assert s_ov1.status() == .numerical_failure && !s_ov1.has_primal()

	mut p_ov2 := new_problem(.maximize, ProblemLimits{
		max_vars:        1
		max_constraints: 1
	})!
	defer {
		p_ov2.destroy()
	}
	_ = p_ov2.add_variable(1.0, -1e308, 1e308)!
	mut s_ov2 := solver.solve(&bg, &p_ov2)!
	defer {
		s_ov2.destroy()
	}
	assert s_ov2.status() == .numerical_failure && !s_ov2.has_primal()

	// 3. Simplex: tight ratio tie selects exact tighter row (1e8*x <= 1e8 over x <= 1+5e-13).
	mut p_tie := new_problem(.maximize, ProblemLimits{
		max_vars:        1
		max_constraints: 2
	})!
	defer {
		p_tie.destroy()
	}
	vt := p_tie.add_variable(1.0, 0.0, math.inf(1))!
	rt1 := [1.0]
	rt2 := [1e8]
	defer {
		unsafe {
			rt1.free()
			rt2.free()
		}
	}
	_ = p_tie.add_constraint(rt1, .le, 1.0 + 5e-13)!
	_ = p_tie.add_constraint(rt2, .le, 1e8)!
	mut s_tie := solver.solve(&bg, &p_tie)!
	defer {
		s_tie.destroy()
	}
	assert s_tie.status() == .optimal
	assert math.abs((s_tie.value(vt) or { 0.0 }) - 1.0) <= 1e-9

	// 4. Simplex: artificial cleanup charges shared max_iterations budget.
	mut p_art := new_problem(.minimize, ProblemLimits{
		max_vars:        2
		max_constraints: 2
	})!
	defer {
		p_art.destroy()
	}
	_ = p_art.add_variable(0.0, 0.0, math.inf(1))!
	_ = p_art.add_variable(0.0, 0.0, math.inf(1))!
	ra1 := [-1.0, 0.0]
	ra2 := [0.0, -1.0]
	defer {
		unsafe {
			ra1.free()
			ra2.free()
		}
	}
	_ = p_art.add_constraint(ra1, .eq, 0.0)!
	_ = p_art.add_constraint(ra2, .eq, 0.0)!
	solver_1 := new_solver(strict_lp_config(1)!)!
	mut s_art := solver_1.solve(&bg, &p_art)!
	defer {
		s_art.destroy()
	}
	assert s_art.status() == .iteration_limit

	// 5. Box PGD on f(x)=x, [0, 2e16], x0=1e16 must NOT claim false .optimal at x=1e16.
	lo_b := [0.0]
	hi_b := [2e16]
	x0_b := [1e16]
	defer {
		unsafe {
			lo_b.free()
			hi_b.free()
			x0_b.free()
		}
	}
	mut obj_box := new_box_objective(lo_b, hi_b, linear_x_eval, unsafe { nil })!
	defer {
		obj_box.destroy()
	}
	mut s_box := minimize(&bg, &obj_box, x0_b, strict_projected_gd_config(50, 200)!)!
	defer {
		s_box.destroy()
	}
	assert s_box.status() != .optimal || math.abs((s_box.value_at(0) or { 1e16 })) <= 1e-6

	// 6. L-BFGS with huge initial_step=1e308 must NOT publish non-finite primal x=-Inf.
	x0_at := [0.0]
	defer {
		unsafe { x0_at.free() }
	}
	mut obj_at := new_objective(1, atan_2x_eval, unsafe { nil })!
	defer {
		obj_at.destroy()
	}
	cfg_at := ContinuousConfig{
		method:          .lbfgs
		max_iterations:  20
		max_evals:       100
		grad_tol:        1e-8
		approx_grad_tol: 1e-4
		step_tol:        1e-12
		armijo_c1:       1e-310
		backtrack_ratio: 0.5
		initial_step:    1e308
		history_size:    5
	}
	mut s_at := minimize(&bg, &obj_at, x0_at, cfg_at)!
	defer {
		s_at.destroy()
	}
	if s_at.has_primal() {
		assert math.is_finite(s_at.value_at(0) or { math.nan() })
	}

	// 7. Continuous step_tol stagnation with budget remaining yields .numerical_failure (not .iteration_limit),
	// and callback-triggered cancellation yields .canceled (not .optimal).
	x0_lin := [0.0]
	defer {
		unsafe { x0_lin.free() }
	}
	mut obj_lin := new_objective(1, linear_x_eval, unsafe { nil })!
	defer {
		obj_lin.destroy()
	}
	cfg_stag := ContinuousConfig{
		method:          .gradient_descent
		max_iterations:  100
		max_evals:       300
		grad_tol:        1e-8
		approx_grad_tol: 1e-4
		step_tol:        1e-10
		armijo_c1:       1e-4
		backtrack_ratio: 0.5
		initial_step:    1e-14
		history_size:    0
	}
	mut s_stag := minimize(&bg, &obj_lin, x0_lin, cfg_stag)!
	defer {
		s_stag.destroy()
	}
	assert s_stag.status() == .numerical_failure

	mut root_can := bctx.background()
	mut cctx, mut cancel_fn := bctx.with_cancel(mut root_can, bctx.ContextOptions{
		max_callbacks: 2
		max_children:  2
	})!
	defer {
		cancel_fn.close()
		cctx.destroy()
	}
	mut obj_can := new_objective(1, cancel_at_zero_eval, voidptr(&cancel_fn))!
	defer {
		obj_can.destroy()
	}
	x0_can := [1.0]
	defer {
		unsafe { x0_can.free() }
	}
	cfg_can := ContinuousConfig{
		method:          .gradient_descent
		max_iterations:  10
		max_evals:       20
		grad_tol:        1e-8
		approx_grad_tol: 1e-4
		step_tol:        1.0
		armijo_c1:       1e-4
		backtrack_ratio: 0.5
		initial_step:    1.0
		history_size:    0
	}
	mut s_can := minimize(&cctx, &obj_can, x0_can, cfg_can)!
	defer {
		s_can.destroy()
	}
	assert s_can.status() == .canceled && !s_can.has_primal()
}

fn huge_quad_eval(x []f64, mut grad []f64, _ voidptr) !f64 {
	d := x[0] - 1.0
	grad[0] = 2e160 * d
	return 1e160 * d * d
}

fn steep_quad_eval(x []f64, mut grad []f64, _ voidptr) !f64 {
	d := x[0] - 1.0
	grad[0] = 1e20 * d
	return 0.5 * 1e20 * d * d
}

fn shifted_quad_eval(x []f64, mut grad []f64, _ voidptr) !f64 {
	grad[0] = x[0]
	return 1e20 + 0.5 * x[0] * x[0]
}

fn shifted_log_cosh_eval(x []f64, mut grad []f64, _ voidptr) !f64 {
	ax := math.abs(x[0])
	grad[0] = math.tanh(x[0])
	return 1e20 + ax + math.log(0.5 * (1.0 + math.exp(-2.0 * ax)))
}

fn tiny_step_curv_eval(x []f64, mut grad []f64, _ voidptr) !f64 {
	// Ill-conditioned 2D quadratic evaluated near 1e-156 where ss*yy underflows to 0.0
	// and 1/sy overflows to +Inf if not guarded before pushing into L-BFGS rho_hist.
	grad[0] = x[0]
	grad[1] = 2.0 * x[1]
	return 0.5 * x[0] * x[0] + x[1] * x[1]
}

fn test_hardening_lp_nan_constraint_violation_and_phase1_nonfinite() ! {
	bg := bctx.background()

	// 1. max_constraint_violation must propagate NaN when opposite-sign terms overflow (+Inf - Inf),
	//    and Solver.solve must report .numerical_failure rather than falsely claiming .optimal.
	mut p_nan := new_problem(.maximize, ProblemLimits{
		max_vars:        2
		max_constraints: 1
	})!
	defer {
		p_nan.destroy()
	}
	_ = p_nan.add_variable(1.0, 0.0, 1e200)!
	_ = p_nan.add_variable(1.0, 0.0, 1e200)!
	c_nan := [1e200, -1e200]
	defer {
		unsafe { c_nan.free() }
	}
	_ = p_nan.add_constraint(c_nan, .le, -1.0)!
	x_ovf := [1e200, 1e200]
	defer {
		unsafe { x_ovf.free() }
	}
	viol := p_nan.max_constraint_violation(x_ovf)!
	assert math.is_nan(viol)

	// Partial-sum overflow to +Inf (on .ge) or -Inf (on .le) must also return NaN, never 0.0.
	mut p_inf_ovf := new_problem(.minimize, ProblemLimits{
		max_vars:        3
		max_constraints: 2
	})!
	defer {
		p_inf_ovf.destroy()
	}
	_ = p_inf_ovf.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_inf_ovf.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_inf_ovf.add_variable(1.0, 0.0, math.inf(1))!
	c_ge_ovf := [1.0, 1.0, -1.5]
	c_le_ovf := [-1e308, 1.5e308, 1.5e308]
	x_ge_ovf := [1e308, 1e308, 1e308]
	x_le_ovf := [2.0, 1.0, 1.0]
	defer {
		unsafe {
			c_ge_ovf.free()
			c_le_ovf.free()
			x_ge_ovf.free()
			x_le_ovf.free()
		}
	}
	_ = p_inf_ovf.add_constraint(c_ge_ovf, .ge, 1e308)!
	assert math.is_nan(p_inf_ovf.max_constraint_violation(x_ge_ovf)!)
	mut p_le_ovf := new_problem(.minimize, ProblemLimits{
		max_vars:        3
		max_constraints: 1
	})!
	defer {
		p_le_ovf.destroy()
	}
	_ = p_le_ovf.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_le_ovf.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_le_ovf.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_le_ovf.add_constraint(c_le_ovf, .le, 0.0)!
	assert math.is_nan(p_le_ovf.max_constraint_violation(x_le_ovf)!)

	solver := new_solver(strict_lp_config(64)!)!
	mut sol_nan := solver.solve(&bg, &p_nan)!
	defer {
		sol_nan.destroy()
	}
	assert sol_nan.status() == .numerical_failure && !sol_nan.has_primal()

	// 2. Phase I non-finite reduced cost must return .numerical_failure immediately (0 pivots).
	//    r0 has 0 in x1 so the first pivot on x0 would otherwise succeed and increment iterations.
	mut p_p1 := new_problem(.minimize, ProblemLimits{
		max_vars:        2
		max_constraints: 3
	})!
	defer {
		p_p1.destroy()
	}
	_ = p_p1.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_p1.add_variable(1.0, 0.0, math.inf(1))!
	r0 := [1e-8, 0.0]
	r1 := [0.0, -1e308]
	r2 := [0.0, -1e308]
	defer {
		unsafe {
			r0.free()
			r1.free()
			r2.free()
		}
	}
	_ = p_p1.add_constraint(r0, .eq, 1e-8)!
	_ = p_p1.add_constraint(r1, .eq, 0.0)!
	_ = p_p1.add_constraint(r2, .eq, 0.0)!
	mut sol_p1 := solver.solve(&bg, &p_p1)!
	defer {
		sol_p1.destroy()
	}
	assert sol_p1.status() == .numerical_failure && !sol_p1.has_primal() && sol_p1.iterations() == 0

	// 3. Pivot normalization and elimination underflow must return .numerical_failure,
	//    never falsely certify .unbounded on a bounded LP.
	mut p_uf := new_problem(.maximize, ProblemLimits{
		max_vars:        2
		max_constraints: 1
	})!
	defer {
		p_uf.destroy()
	}
	_ = p_uf.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_uf.add_variable(1.0, 0.0, math.inf(1))!
	c_uf := [1e308, 1e-100]
	defer {
		unsafe { c_uf.free() }
	}
	_ = p_uf.add_constraint(c_uf, .le, 1.0)!
	mut sol_uf := solver.solve(&bg, &p_uf)!
	defer {
		sol_uf.destroy()
	}
	assert sol_uf.status() == .numerical_failure && !sol_uf.has_primal()

	mut p_euf := new_problem(.maximize, ProblemLimits{
		max_vars:        2
		max_constraints: 2
	})!
	defer {
		p_euf.destroy()
	}
	_ = p_euf.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_euf.add_variable(1.0, 0.0, math.inf(1))!
	ce0 := [1.0, -1e-315]
	ce1 := [1e-10, 0.0]
	defer {
		unsafe {
			ce0.free()
			ce1.free()
		}
	}
	_ = p_euf.add_constraint(ce0, .eq, 0.0)!
	_ = p_euf.add_constraint(ce1, .le, 1e-20)!
	mut sol_euf := solver.solve(&bg, &p_euf)!
	defer {
		sol_euf.destroy()
	}
	assert sol_euf.status() == .numerical_failure && !sol_euf.has_primal()

	// Dyadic nonzero subnormal elimination product where pivot normalization stays normal (-2^-1019)
	// while elimination produces -1.25*z rounding to -z must not erase a finite bound.
	z_sub := math.ldexp(1.0, -1074)
	mut p_dsub := new_problem(.maximize, ProblemLimits{
		max_vars:        2
		max_constraints: 2
	})!
	defer {
		p_dsub.destroy()
	}
	_ = p_dsub.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_dsub.add_variable(1.0, 0.0, math.inf(1))!
	cd0 := [1.0, -math.ldexp(1.0, -1019)]
	cd1 := [math.ldexp(5.0, -57), -z_sub]
	defer {
		unsafe {
			cd0.free()
			cd1.free()
		}
	}
	_ = p_dsub.add_constraint(cd0, .eq, 0.0)!
	_ = p_dsub.add_constraint(cd1, .le, math.ldexp(1.0, -53))!
	mut sol_dsub := solver.solve(&bg, &p_dsub)!
	defer {
		sol_dsub.destroy()
	}
	assert sol_dsub.status() == .numerical_failure && !sol_dsub.has_primal()

	// Independent fixture discriminating the subnormal elimination-product guard:
	// x == 2^-1019, 5*2^-57*x + y <= 1.0 (RHS elimination product is subnormal 1.25*z and does not cancel to 0).
	mut p_dsub_rhs := new_problem(.maximize, ProblemLimits{
		max_vars:        2
		max_constraints: 2
	})!
	defer {
		p_dsub_rhs.destroy()
	}
	_ = p_dsub_rhs.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_dsub_rhs.add_variable(1.0, 0.0, math.inf(1))!
	cr0 := [1.0, 0.0]
	cr1 := [math.ldexp(5.0, -57), 1.0]
	defer {
		unsafe {
			cr0.free()
			cr1.free()
		}
	}
	_ = p_dsub_rhs.add_constraint(cr0, .eq, math.ldexp(1.0, -1019))!
	_ = p_dsub_rhs.add_constraint(cr1, .le, 1.0)!
	mut sol_dsub_rhs := solver.solve(&bg, &p_dsub_rhs)!
	defer {
		sol_dsub_rhs.destroy()
	}
	assert sol_dsub_rhs.status() == .numerical_failure && !sol_dsub_rhs.has_primal()

	// Multi-band scaled dot product catches hidden lower-band inequality violation (x = z, y = z, x - y + 2^-1001*z <= 1).
	mut p_mband := new_problem(.maximize, ProblemLimits{
		max_vars:        3
		max_constraints: 3
	})!
	defer {
		p_mband.destroy()
	}
	_ = p_mband.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_mband.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_mband.add_variable(1.0, 0.0, math.inf(1))!
	cmb0 := [1.0, 0.0, -1.0]
	cmb1 := [0.0, 1.0, -1.0]
	cmb2 := [1.0, -1.0, math.ldexp(1.0, -1001)]
	defer {
		unsafe {
			cmb0.free()
			cmb1.free()
			cmb2.free()
		}
	}
	_ = p_mband.add_constraint(cmb0, .eq, 0.0)!
	_ = p_mband.add_constraint(cmb1, .eq, 0.0)!
	_ = p_mband.add_constraint(cmb2, .le, 1.0)!
	mut sol_mband := solver.solve(&bg, &p_mband)!
	defer {
		sol_mband.destroy()
	}
	assert sol_mband.status() == .numerical_failure && !sol_mband.has_primal()

	// Limiting positive coefficient below pivot_tol alongside order-1 cancelling terms (1e-13*z <= 1)
	// and finite-box variable leaking a tiny nonzero ray component (0 <= x <= 1, x = 2^-40*y)
	// must NOT certify .unbounded.
	mut p_tiny_c := new_problem(.maximize, ProblemLimits{
		max_vars:        3
		max_constraints: 3
	})!
	defer {
		p_tiny_c.destroy()
	}
	_ = p_tiny_c.add_variable(0.0, 0.0, math.inf(1))!
	_ = p_tiny_c.add_variable(0.0, 0.0, math.inf(1))!
	_ = p_tiny_c.add_variable(1.0, 0.0, math.inf(1))!
	ct_2 := [1.0, -1.0, 1e-13]
	defer {
		unsafe { ct_2.free() }
	}
	_ = p_tiny_c.add_constraint(cmb0, .eq, 0.0)!
	_ = p_tiny_c.add_constraint(cmb1, .eq, 0.0)!
	_ = p_tiny_c.add_constraint(ct_2, .le, 1.0)!
	mut sol_tiny_c := solver.solve(&bg, &p_tiny_c)!
	defer {
		sol_tiny_c.destroy()
	}
	assert sol_tiny_c.status() == .numerical_failure && !sol_tiny_c.has_primal()

	mut p_box_ray := new_problem(.maximize, ProblemLimits{
		max_vars:        2
		max_constraints: 1
	})!
	defer {
		p_box_ray.destroy()
	}
	_ = p_box_ray.add_variable(math.ldexp(1.0, 14), 0.0, 1.0)!
	_ = p_box_ray.add_variable(0.0, 0.0, math.inf(1))!
	cbr := [1.0, -math.ldexp(1.0, -40)]
	defer {
		unsafe { cbr.free() }
	}
	_ = p_box_ray.add_constraint(cbr, .eq, 0.0)!
	mut sol_box_ray := solver.solve(&bg, &p_box_ray)!
	defer {
		sol_box_ray.destroy()
	}
	assert sol_box_ray.status() == .numerical_failure && !sol_box_ray.has_primal()

	// Sub-1e-14 box-bound ray component (0 <= x <= 1, x = 2^-48*y, max 2^20*x) passes saw_pos_entry
	// and independently exercises the finite-box 0.0 clamp inside validate_lp_unbounded_ray.
	mut p_box_clamp := new_problem(.maximize, ProblemLimits{
		max_vars:        2
		max_constraints: 1
	})!
	defer {
		p_box_clamp.destroy()
	}
	_ = p_box_clamp.add_variable(math.ldexp(1.0, 20), 0.0, 1.0)!
	_ = p_box_clamp.add_variable(0.0, 0.0, math.inf(1))!
	cbc := [1.0, -math.ldexp(1.0, -48)]
	defer {
		unsafe { cbc.free() }
	}
	_ = p_box_clamp.add_constraint(cbc, .eq, 0.0)!
	mut sol_box_clamp := solver.solve(&bg, &p_box_clamp)!
	defer {
		sol_box_clamp.destroy()
	}
	assert sol_box_clamp.status() == .numerical_failure && !sol_box_clamp.has_primal()

	// Compensated LHS overflow (sum + comp overflows even when raw partial sums stay finite) returns NaN.
	mut p_comp_ovf := new_problem(.minimize, ProblemLimits{
		max_vars:        3
		max_constraints: 1
	})!
	defer {
		p_comp_ovf.destroy()
	}
	_ = p_comp_ovf.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_comp_ovf.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_comp_ovf.add_variable(1.0, 0.0, math.inf(1))!
	cco := [1.0, 1.0, 1.0]
	x_co := [math.max_f64, math.ldexp(1.0, 969), math.ldexp(1.0, 969)]
	defer {
		unsafe {
			cco.free()
			x_co.free()
		}
	}
	_ = p_comp_ovf.add_constraint(cco, .ge, 0.0)!
	assert math.is_nan(p_comp_ovf.max_constraint_violation(x_co)!)

	// Folding -rhs into TwoSum catches sub-ULP residual violation (x + 2^-24 <= 2^30 at x = 2^30).
	mut p_rhs_sub := new_problem(.maximize, ProblemLimits{
		max_vars:        2
		max_constraints: 1
	})!
	defer {
		p_rhs_sub.destroy()
	}
	_ = p_rhs_sub.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_rhs_sub.add_variable(0.0, math.ldexp(1.0, -24), math.ldexp(1.0, -24))!
	crs := [1.0, 1.0]
	x_rs := [math.ldexp(1.0, 30), math.ldexp(1.0, -24)]
	defer {
		unsafe {
			crs.free()
			x_rs.free()
		}
	}
	_ = p_rhs_sub.add_constraint(crs, .le, math.ldexp(1.0, 30))!
	assert math.abs(p_rhs_sub.max_constraint_violation(x_rs)! - math.ldexp(1.0, -24)) <= 1e-18
	mut sol_rhs_sub := solver.solve(&bg, &p_rhs_sub)!
	defer {
		sol_rhs_sub.destroy()
	}
	assert sol_rhs_sub.status() == .numerical_failure && !sol_rhs_sub.has_primal()

	// Cancellation-safe constraint violation & fixed-variable RHS adjustment: (2^54, 1, 2^54) with x + y - z <= 0.
	mut p_fix_infeas := new_problem(.maximize, ProblemLimits{
		max_vars:        4
		max_constraints: 2
	})!
	defer {
		p_fix_infeas.destroy()
	}
	two54 := math.ldexp(1.0, 54)
	_ = p_fix_infeas.add_variable(0.0, two54, two54)!
	_ = p_fix_infeas.add_variable(0.0, 1.0, 1.0)!
	_ = p_fix_infeas.add_variable(0.0, two54, two54)!
	_ = p_fix_infeas.add_variable(1.0, 0.0, math.inf(1))!
	cfi0 := [1.0, 1.0, -1.0, 0.0]
	cfi1 := [0.0, 0.0, 0.0, -1.0]
	x_fi := [two54, 1.0, two54, 0.0]
	defer {
		unsafe {
			cfi0.free()
			cfi1.free()
			x_fi.free()
		}
	}
	_ = p_fix_infeas.add_constraint(cfi0, .le, 0.0)!
	_ = p_fix_infeas.add_constraint(cfi1, .le, 1.0)!
	assert math.abs(p_fix_infeas.max_constraint_violation(x_fi)! - 1.0) <= 1e-12
	mut sol_fi := solver.solve(&bg, &p_fix_infeas)!
	defer {
		sol_fi.destroy()
	}
	assert sol_fi.status() == .infeasible && !sol_fi.has_primal()

	// Non-dyadic well-conditioned unbounded LPs and duplicate-equality feasible LPs must succeed cleanly.
	mut p_nd_ub1 := new_problem(.maximize, ProblemLimits{
		max_vars:        2
		max_constraints: 1
	})!
	defer {
		p_nd_ub1.destroy()
	}
	_ = p_nd_ub1.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_nd_ub1.add_variable(1.0, 0.0, math.inf(1))!
	cnu1 := [0.48749959667037046, -0.6530866103927836]
	defer {
		unsafe { cnu1.free() }
	}
	_ = p_nd_ub1.add_constraint(cnu1, .le, 0.0)!
	mut sol_nd_ub1 := solver.solve(&bg, &p_nd_ub1)!
	defer {
		sol_nd_ub1.destroy()
	}
	assert sol_nd_ub1.status() == .unbounded && !sol_nd_ub1.has_primal()

	mut p_nd_ub2 := new_problem(.maximize, ProblemLimits{
		max_vars:        3
		max_constraints: 2
	})!
	defer {
		p_nd_ub2.destroy()
	}
	_ = p_nd_ub2.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_nd_ub2.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_nd_ub2.add_variable(1.0, 0.0, math.inf(1))!
	cnu2_0 := [0.48749959667037046, -0.6530866103927836, 0.0]
	cnu2_1 := [0.0, 0.6530866103927836, -0.3712345678901234]
	defer {
		unsafe {
			cnu2_0.free()
			cnu2_1.free()
		}
	}
	_ = p_nd_ub2.add_constraint(cnu2_0, .eq, 0.0)!
	_ = p_nd_ub2.add_constraint(cnu2_1, .le, 1.0)!
	mut sol_nd_ub2 := solver.solve(&bg, &p_nd_ub2)!
	defer {
		sol_nd_ub2.destroy()
	}
	assert sol_nd_ub2.status() == .unbounded && !sol_nd_ub2.has_primal()

	mut p_par_ub := new_problem(.maximize, ProblemLimits{
		max_vars:        2
		max_constraints: 2
	})!
	defer {
		p_par_ub.destroy()
	}
	_ = p_par_ub.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_par_ub.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_par_ub.add_constraint(cnu1, .le, 1.0)!
	_ = p_par_ub.add_constraint(cnu1, .le, 2.0)!
	mut sol_par_ub := solver.solve(&bg, &p_par_ub)!
	defer {
		sol_par_ub.destroy()
	}
	assert sol_par_ub.status() == .unbounded && !sol_par_ub.has_primal()

	mut p_dup_eq := new_problem(.minimize, ProblemLimits{
		max_vars:        3
		max_constraints: 2
	})!
	defer {
		p_dup_eq.destroy()
	}
	_ = p_dup_eq.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_dup_eq.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_dup_eq.add_variable(1.0, 0.0, math.inf(1))!
	cdup := [0.2469199745477622, 0.34291693666331746, 0.7109911500045955]
	defer {
		unsafe { cdup.free() }
	}
	_ = p_dup_eq.add_constraint(cdup, .eq, 1.0)!
	_ = p_dup_eq.add_constraint(cdup, .eq, 1.0)!
	mut sol_dup_eq := solver.solve(&bg, &p_dup_eq)!
	defer {
		sol_dup_eq.destroy()
	}
	assert sol_dup_eq.status() == .optimal
	assert math.abs((sol_dup_eq.objective() or { 0.0 }) - 1.0 / 0.7109911500045955) <= 1e-9

	mut p_3v_ub := new_problem(.minimize, ProblemLimits{
		max_vars:        3
		max_constraints: 2
	})!
	defer {
		p_3v_ub.destroy()
	}
	a3 := 0.5342000854357443
	b3 := 0.714181990239215
	c3 := 0.9193274514612821
	_ = p_3v_ub.add_variable(-1.0, 0.0, math.inf(1))!
	_ = p_3v_ub.add_variable(a3, 0.0, math.inf(1))!
	_ = p_3v_ub.add_variable(b3, 0.0, 7.0)!
	c3_0 := [a3, -b3, c3]
	c3_1 := [c3, a3, b3]
	defer {
		unsafe {
			c3_0.free()
			c3_1.free()
		}
	}
	_ = p_3v_ub.add_constraint(c3_0, .eq, 0.5)!
	_ = p_3v_ub.add_constraint(c3_1, .ge, 0.1)!
	mut sol_3v_ub := solver.solve(&bg, &p_3v_ub)!
	defer {
		sol_3v_ub.destroy()
	}
	assert sol_3v_ub.status() == .unbounded && !sol_3v_ub.has_primal()

	// True exact zero elimination on a genuinely unbounded LP still certifies .unbounded.
	mut p_ub := new_problem(.maximize, ProblemLimits{
		max_vars:        2
		max_constraints: 2
	})!
	defer {
		p_ub.destroy()
	}
	_ = p_ub.add_variable(1.0, 0.0, math.inf(1))!
	_ = p_ub.add_variable(1.0, 0.0, math.inf(1))!
	cub := [1.0, -1.0]
	defer {
		unsafe { cub.free() }
	}
	_ = p_ub.add_constraint(cub, .eq, 0.0)!
	_ = p_ub.add_constraint(cub, .le, 1.0)!
	mut sol_ub := solver.solve(&bg, &p_ub)!
	defer {
		sol_ub.destroy()
	}
	assert sol_ub.status() == .unbounded && !sol_ub.has_primal()

	// 4. Valid subnormal pivot (> configured pivot_tol) must not turn zero entries into 0 * +Inf = NaN.
	mut p_sub := new_problem(.minimize, ProblemLimits{
		max_vars:        2
		max_constraints: 2
	})!
	defer {
		p_sub.destroy()
	}
	sv0 := p_sub.add_variable(1.0, 0.0, math.inf(1))!
	sv1 := p_sub.add_variable(1.0, 0.0, math.inf(1))!
	sr0 := [1e-315, 0.0]
	sr1 := [0.0, 1.0]
	defer {
		unsafe {
			sr0.free()
			sr1.free()
		}
	}
	_ = p_sub.add_constraint(sr0, .eq, 1e-315)!
	_ = p_sub.add_constraint(sr1, .ge, 2.0)!
	sub_solver := new_solver(LpSolverConfig{
		max_iterations:  32
		feasibility_tol: 1e-9
		optimality_tol:  1e-9
		pivot_tol:       1e-320
	})!
	mut sol_sub := sub_solver.solve(&bg, &p_sub)!
	defer {
		sol_sub.destroy()
	}
	assert sol_sub.status() == .optimal
	assert math.abs((sol_sub.value(sv0) or { -1.0 }) - 1.0) <= 1e-9
	assert math.abs((sol_sub.value(sv1) or { -1.0 }) - 2.0) <= 1e-9
}

fn test_hardening_continuous_lbfgs_huge_grad_subnormal_curv_and_steep_step() ! {
	bg := bctx.background()

	// 1. L-BFGS with ||g|| > 1.34e154 (so g . (-g) overflows to -Inf) must still accept the exact
	//    finite minimum rather than rejecting every trial point with f_trial > -Inf.
	mut obj_huge := new_objective(1, huge_quad_eval, unsafe { nil })!
	defer {
		obj_huge.destroy()
	}
	x0_h := [2.0]
	defer {
		unsafe { x0_h.free() }
	}
	cfg_huge := ContinuousConfig{
		method:          .lbfgs
		max_iterations:  20
		max_evals:       100
		grad_tol:        1e-6
		approx_grad_tol: 1e-3
		step_tol:        1e-12
		armijo_c1:       1e-4
		backtrack_ratio: 0.5
		initial_step:    0.5e-160
		history_size:    5
	}
	mut sol_huge := minimize(&bg, &obj_huge, x0_h, cfg_huge)!
	defer {
		sol_huge.destroy()
	}
	assert sol_huge.status() == .optimal
	assert math.abs((sol_huge.value_at(0) or { 0.0 }) - 1.0) <= 1e-12

	// 2. Steep objective with valid small initial_step (2e-20 < 1e-16) must backtrack to 1e-20
	//    instead of aborting immediately on a hardcoded alpha < 1e-16 cutoff.
	mut obj_steep := new_objective(1, steep_quad_eval, unsafe { nil })!
	defer {
		obj_steep.destroy()
	}
	methods := [ContinuousMethod.gradient_descent, ContinuousMethod.lbfgs]!
	for method in methods {
		cfg_steep := ContinuousConfig{
			method:          method
			max_iterations:  20
			max_evals:       100
			grad_tol:        1e-6
			approx_grad_tol: 1e-3
			step_tol:        1e-12
			armijo_c1:       1e-4
			backtrack_ratio: 0.5
			initial_step:    2e-20
			history_size:    if method == .lbfgs { 5 } else { 0 }
		}
		mut sol_steep := minimize(&bg, &obj_steep, x0_h, cfg_steep)!
		defer {
			sol_steep.destroy()
		}
		assert sol_steep.status() == .optimal
		assert math.abs((sol_steep.value_at(0) or { 0.0 }) - 1.0) <= 1e-12
	}

	// 3. L-BFGS curvature admissibility must reject non-finite 1/sy (subnormal sy) and
	//    nearly-orthogonal pairs whose ss*yy underflows to 0.0 while admitting valid pairs.
	admit_sub, _, _ := lbfgs_admit_curvature(1e-316, 1e-316, 1e-316)
	assert !admit_sub
	admit_orth, _, _ := lbfgs_admit_curvature(1e-200, 1e-200, 1e-215)
	assert !admit_orth
	admit_inf, _, _ := lbfgs_admit_curvature(math.inf(1), 1.0, 1.0)
	assert !admit_inf
	admit_ok, rho_ok, gamma_ok := lbfgs_admit_curvature(1e-200, 1e-200, 1e-200)
	assert admit_ok && math.is_finite(rho_ok) && math.is_finite(gamma_ok) && gamma_ok > 0.0

	// 4. L-BFGS at underflowed objective scale (x = 2^-540, initial_step = 2.0 on f = 0.5 * x^2)
	//    must not accept oscillating non-improving x_trial = -x and must backtrack to x = 0.0.
	mut obj_osc := new_objective(1, quadratic_eval, unsafe { nil })!
	defer {
		obj_osc.destroy()
	}
	x0_osc := [math.ldexp(1.0, -540)]
	defer {
		unsafe { x0_osc.free() }
	}
	cfg_osc := ContinuousConfig{
		method:          .lbfgs
		max_iterations:  20
		max_evals:       100
		grad_tol:        1e-170
		approx_grad_tol: 1e-165
		step_tol:        1e-170
		armijo_c1:       1e-4
		backtrack_ratio: 0.5
		initial_step:    2.0
		history_size:    4
	}
	mut sol_osc := minimize(&bg, &obj_osc, x0_osc, cfg_osc)!
	defer {
		sol_osc.destroy()
	}
	assert sol_osc.status() == .optimal && sol_osc.iterations() <= 2
	assert math.abs(sol_osc.value_at(0) or { 1.0 }) <= 1e-170

	// 5. Shifted objective f(x) = 1e20 + 0.5 * x^2 where f + c1 * pred_dot rounds to f even though
	//    c1 * pred_dot != 0 must also backtrack from initial_step = 2.0 to x = 0.0 instead of oscillating.
	mut obj_sh := new_objective(1, shifted_quad_eval, unsafe { nil })!
	defer {
		obj_sh.destroy()
	}
	x0_sh := [1.0]
	defer {
		unsafe { x0_sh.free() }
	}
	cfg_sh := ContinuousConfig{
		method:          .lbfgs
		max_iterations:  20
		max_evals:       100
		grad_tol:        1e-8
		approx_grad_tol: 1e-4
		step_tol:        1e-12
		armijo_c1:       1e-4
		backtrack_ratio: 0.5
		initial_step:    2.0
		history_size:    4
	}
	mut sol_sh := minimize(&bg, &obj_sh, x0_sh, cfg_sh)!
	defer {
		sol_sh.destroy()
	}
	assert sol_sh.status() == .optimal && sol_sh.iterations() <= 2
	assert math.abs(sol_sh.value_at(0) or { 1.0 }) <= 1e-12

	// 6. Shifted smooth convex objective f(x) = 1e20 + log(cosh(x)) starting on a flat-slope
	//    plateau (x0 = 32, initial_step = 1) must still expand via Wolfe to reach x = 0.0.
	mut obj_lc := new_objective(1, shifted_log_cosh_eval, unsafe { nil })!
	defer {
		obj_lc.destroy()
	}
	x0_lc := [32.0]
	defer {
		unsafe { x0_lc.free() }
	}
	cfg_lc := ContinuousConfig{
		method:          .lbfgs
		max_iterations:  20
		max_evals:       100
		grad_tol:        1e-8
		approx_grad_tol: 1e-4
		step_tol:        1e-12
		armijo_c1:       1e-4
		backtrack_ratio: 0.5
		initial_step:    1.0
		history_size:    4
	}
	mut sol_lc := minimize(&bg, &obj_lc, x0_lc, cfg_lc)!
	defer {
		sol_lc.destroy()
	}
	assert sol_lc.status() == .optimal
	assert math.abs(sol_lc.value_at(0) or { 1.0 }) <= 1e-8

	mut obj_tiny := new_objective(2, tiny_step_curv_eval, unsafe { nil })!
	defer {
		obj_tiny.destroy()
	}
	x0_tiny := [1e-158, 1e-158]
	defer {
		unsafe { x0_tiny.free() }
	}
	cfg_tiny := ContinuousConfig{
		method:          .lbfgs
		max_iterations:  100
		max_evals:       300
		grad_tol:        1e-162
		approx_grad_tol: 1e-160
		step_tol:        1e-165
		armijo_c1:       1e-4
		backtrack_ratio: 0.5
		initial_step:    0.25
		history_size:    4
	}
	mut sol_tiny := minimize(&bg, &obj_tiny, x0_tiny, cfg_tiny)!
	defer {
		sol_tiny.destroy()
	}
	assert sol_tiny.status() == .optimal
	assert math.abs(sol_tiny.value_at(0) or { 1.0 }) <= 1e-161
	assert math.abs(sol_tiny.value_at(1) or { 1.0 }) <= 1e-161
}
