module optimize

import base.context as bctx
import base.errors
import kernels.random
import math

fn law_quad_eval(x []f64, mut grad []f64, _ voidptr) !f64 {
	mut f := 0.0
	for i := 0; i < x.len; i++ {
		w := f64(i + 1)
		d := x[i] - f64(i) * 0.5
		grad[i] = w * d
		f += 0.5 * w * d * d
	}
	return f
}

// Independent vertex-enumeration oracle for 2D bounded LP:
// min/max c^T x s.t. A x <= b, 0 <= x <= u.
fn oracle_2d_lp(sense Sense, c0 f64, c1 f64, a_flat []f64, b []f64, u0 f64, u1 f64) f64 {
	// Build all half-plane lines: a_i0 x0 + a_i1 x1 = b_i, plus x0=0, x0=u0, x1=0, x1=u1.
	mut l_a0 := []f64{cap: b.len + 4}
	mut l_a1 := []f64{cap: b.len + 4}
	mut l_b := []f64{cap: b.len + 4}
	defer {
		unsafe {
			l_a0.free()
			l_a1.free()
			l_b.free()
		}
	}
	for i := 0; i < b.len; i++ {
		l_a0 << a_flat[i * 2]
		l_a1 << a_flat[i * 2 + 1]
		l_b << b[i]
	}
	l_a0 << 1.0
	l_a1 << 0.0
	l_b << 0.0
	l_a0 << 1.0
	l_a1 << 0.0
	l_b << u0
	l_a0 << 0.0
	l_a1 << 1.0
	l_b << 0.0
	l_a0 << 0.0
	l_a1 << 1.0
	l_b << u1

	mut best := if sense == .maximize { math.inf(-1) } else { math.inf(1) }
	for i := 0; i < l_b.len; i++ {
		for j := i + 1; j < l_b.len; j++ {
			det := l_a0[i] * l_a1[j] - l_a0[j] * l_a1[i]
			if math.abs(det) < 1e-12 {
				continue
			}
			x0 := (l_b[i] * l_a1[j] - l_b[j] * l_a1[i]) / det
			x1 := (l_a0[i] * l_b[j] - l_a0[j] * l_b[i]) / det
			if x0 < -1e-9 || x0 > u0 + 1e-9 || x1 < -1e-9 || x1 > u1 + 1e-9 {
				continue
			}
			mut ok := true
			for k := 0; k < b.len; k++ {
				if a_flat[k * 2] * x0 + a_flat[k * 2 + 1] * x1 > b[k] + 1e-9 {
					ok = false
					break
				}
			}
			if !ok {
				continue
			}
			obj := c0 * x0 + c1 * x1
			if sense == .maximize {
				if obj > best {
					best = obj
				}
			} else {
				if obj < best {
					best = obj
				}
			}
		}
	}
	return best
}

fn run_single_2d_lp_trial(mut rng random.Rng, solver Solver, ctx &bctx.Context, sense Sense) ! {
	c0 := rng.uniform_f64(-5.0, 5.0)!
	c1 := rng.uniform_f64(-5.0, 5.0)!
	u0 := rng.uniform_f64(2.0, 8.0)!
	u1 := rng.uniform_f64(2.0, 8.0)!

	mut p := new_problem(sense, ProblemLimits{
		max_vars:        2
		max_constraints: 3
	})!
	defer {
		p.destroy()
	}
	_ = p.add_variable(c0, 0.0, u0)!
	_ = p.add_variable(c1, 0.0, u1)!

	mut a_flat := []f64{len: 6}
	mut b_vals := []f64{len: 3}
	mut row := []f64{len: 2}
	defer {
		unsafe {
			a_flat.free()
			b_vals.free()
			row.free()
		}
	}
	for i := 0; i < 3; i++ {
		a0 := rng.uniform_f64(0.5, 3.0)!
		a1 := rng.uniform_f64(0.5, 3.0)!
		rhs := rng.uniform_f64(2.0, 12.0)!
		a_flat[i * 2] = a0
		a_flat[i * 2 + 1] = a1
		b_vals[i] = rhs
		row[0] = a0
		row[1] = a1
		_ = p.add_constraint(row, .le, rhs)!
	}

	mut sol := solver.solve(ctx, &p)!
	defer {
		sol.destroy()
	}
	assert sol.status() == .optimal
	assert sol.has_primal()
	assert sol.primal_residual() <= 1e-8
	oracle_obj := oracle_2d_lp(sense, c0, c1, a_flat, b_vals, u0, u1)
	got_obj := sol.objective() or { return error('missing optimal obj') }
	assert math.abs(got_obj - oracle_obj) <= 1e-7
}

fn test_law_random_2d_lp_vs_vertex_oracle() ! {
	mut rng := random.seeded(random.seed_from_u64(0x51a7_c0de_1234), .pcg32_v1)!
	solver := new_solver(strict_lp_config(128)!)!
	ctx := bctx.background()

	for trial := 0; trial < 20; trial++ {
		sense := if trial % 2 == 0 { Sense.maximize } else { Sense.minimize }
		run_single_2d_lp_trial(mut rng, solver, &ctx, sense)!
	}
}

fn test_law_status_solution_separation() ! {
	z := Solution{}
	assert !z.is_valid()
	assert !z.has_primal()
	assert z.status() == .unset
	assert z.value_at(0) == none
	assert z.objective() == none

	mut dst := []f64{len: 2}
	defer {
		unsafe { dst.free() }
	}
	if _ := z.copy_values_into(mut dst) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
}

fn test_law_continuous_armijo_descent_and_kkt() ! {
	mut rng := random.seeded(random.seed_from_u64(0x9e37_79b9), .pcg32_v1)!
	lo := [0.0, 0.25, 1.0]
	hi := [3.0, 2.0, 4.0]
	defer {
		unsafe {
			lo.free()
			hi.free()
		}
	}
	mut obj_box := new_box_objective(lo, hi, law_quad_eval, unsafe { nil })!
	mut obj_unc := new_objective(3, law_quad_eval, unsafe { nil })!
	defer {
		obj_box.destroy()
		obj_unc.destroy()
	}
	ctx := bctx.background()
	cfg_pgd := strict_projected_gd_config(200, 600)!
	cfg_lbfgs := strict_lbfgs_config(200, 600, 8)!

	mut x0 := []f64{len: 3}
	mut g0 := []f64{len: 3}
	defer {
		unsafe {
			x0.free()
			g0.free()
		}
	}
	for _ in 0 .. 10 {
		for i := 0; i < 3; i++ {
			x0[i] = rng.uniform_f64(lo[i], hi[i])!
		}
		f0 := obj_box.evaluate_into(x0, mut g0)!
		mut sol_b := minimize(&ctx, &obj_box, x0, cfg_pgd)!
		assert sol_b.status() == .optimal
		assert sol_b.primal_residual() <= 1e-12
		assert sol_b.dual_residual() <= cfg_pgd.grad_tol
		assert (sol_b.objective() or { return error('missing box obj') }) <= f0 + 1e-12
		sol_b.destroy()

		mut sol_u := minimize(&ctx, &obj_unc, x0, cfg_lbfgs)!
		assert sol_u.status() == .optimal
		assert sol_u.dual_residual() <= cfg_lbfgs.grad_tol
		assert (sol_u.objective() or { return error('missing unc obj') }) <= f0 + 1e-12
		sol_u.destroy()
	}
}
