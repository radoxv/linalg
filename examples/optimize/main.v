module main

import base.context as bctx
import base.errors
import linalg.autodiff
import linalg.optimize
import math

// Evaluate Rosenbrock f(x, y) = (1 - x)^2 + 100*(y - x^2)^2 and its gradient
// directly via a reusable autodiff.Tape (demonstrating sibling composition).
fn rosenbrock_via_tape(x []f64, mut grad []f64, user_data voidptr) !f64 {
	mut tape := unsafe { &autodiff.Tape(user_data) }
	tape.reset()
	v0 := tape.param(x[0])!
	v1 := tape.param(x[1])!
	one := tape.constant(1.0)!
	t1 := tape.sub(one, v0)!
	t1_sq := tape.square(t1)!
	v0_sq := tape.square(v0)!
	t2 := tape.sub(v1, v0_sq)!
	t2_sq := tape.square(t2)!
	term2 := tape.scale(t2_sq, 100.0)!
	loss := tape.add(t1_sq, term2)!
	tape.backward(loss)!
	vars := [v0, v1]
	defer {
		unsafe { vars.free() }
	}
	_ = tape.copy_grads_into(mut grad, vars)!
	return tape.value(loss)
}

fn box_quad(x []f64, mut grad []f64, _ voidptr) !f64 {
	mut f := 0.0
	for i := 0; i < x.len; i++ {
		grad[i] = x[i]
		f += 0.5 * x[i] * x[i]
	}
	return f
}

fn run() ! {
	bg := bctx.background()

	// 1. Two-phase Simplex LP: maximize 3*x0 + 5*x1 subject to x0 <= 4, 2*x1 <= 12, 3*x0 + 2*x1 <= 18.
	mut prob := optimize.new_problem(.maximize, optimize.ProblemLimits{
		max_vars:        2
		max_constraints: 3
	})!
	defer {
		prob.destroy()
	}
	v0 := prob.add_variable(3.0, 0.0, math.inf(1))!
	v1 := prob.add_variable(5.0, 0.0, math.inf(1))!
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
	_ = prob.add_constraint(c0, .le, 4.0)!
	_ = prob.add_constraint(c1, .le, 12.0)!
	_ = prob.add_constraint(c2, .le, 18.0)!
	solver := optimize.new_solver(optimize.strict_lp_config(64)!)!
	mut lp_sol := solver.solve(&bg, &prob)!
	defer {
		lp_sol.destroy()
	}
	assert lp_sol.status() == .optimal
	assert math.abs((lp_sol.objective() or { 0.0 }) - 36.0) < 1e-9
	assert math.abs((lp_sol.value(v0) or { 0.0 }) - 2.0) < 1e-9
	assert math.abs((lp_sol.value(v1) or { 0.0 }) - 6.0) < 1e-9

	// 2. Unconstrained L-BFGS minimizing Rosenbrock with reverse-mode autodiff.Tape gradients.
	mut tape := autodiff.new_tape(autodiff.strict_tape_config(32)!)!
	defer {
		tape.destroy()
	}
	mut obj := optimize.new_objective(2, rosenbrock_via_tape, voidptr(&tape))!
	defer {
		obj.destroy()
	}
	x0 := [-1.2, 1.0]
	defer {
		unsafe { x0.free() }
	}
	lbfgs_cfg := optimize.ContinuousConfig{
		method:          .lbfgs
		max_iterations:  300
		max_evals:       600
		grad_tol:        1e-10
		approx_grad_tol: 1e-4
		step_tol:        1e-12
		armijo_c1:       1e-4
		backtrack_ratio: 0.5
		initial_step:    1.0
		history_size:    10
	}
	mut r_sol := optimize.minimize(&bg, &obj, x0, lbfgs_cfg)!
	defer {
		r_sol.destroy()
	}
	assert r_sol.status() == .optimal
	mut r_vals := [0.0, 0.0]
	defer {
		unsafe { r_vals.free() }
	}
	_ = r_sol.copy_values_into(mut r_vals)!
	assert math.abs(r_vals[0] - 1.0) < 1e-6 && math.abs(r_vals[1] - 1.0) < 1e-6

	// 3. Box-constrained Barzilai-Borwein projected gradient + forward-mode Dual check.
	lo := [1.0, 2.0]
	hi := [4.0, 5.0]
	bx0 := [2.0, 3.0]
	defer {
		unsafe {
			lo.free()
			hi.free()
			bx0.free()
		}
	}
	mut b_obj := optimize.new_box_objective(lo, hi, box_quad, unsafe { nil })!
	defer {
		b_obj.destroy()
	}
	mut b_sol := optimize.minimize(&bg, &b_obj, bx0, optimize.strict_projected_gd_config(100,
		300)!)!
	defer {
		b_sol.destroy()
	}
	assert b_sol.status() == .optimal
	d := autodiff.dual_var(3.0).square()
	assert d.val == 9.0 && d.deriv == 6.0
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('optimize example failed')
		exit(1)
	}
}
