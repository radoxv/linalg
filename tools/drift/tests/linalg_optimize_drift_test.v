module main

import base.clock
import base.context as bctx
import base.errors
import drift_v
import linalg.optimize
import math
import x.json2

fn decode_f64_val(any_val json2.Any) !f64 {
	return match any_val {
		f64 { any_val }
		i64 { f64(any_val) }
		int { f64(any_val) }
		else { error('value is not numeric') }
	}
}

fn decode_f64_opt(any_val json2.Any) ![]f64 {
	arr := any_val as []json2.Any
	mut out := []f64{cap: arr.len}
	for item in arr {
		match item {
			f64 { out << item }
			i64 { out << f64(item) }
			int { out << f64(item) }
			else { return error('sample item is not numeric') }
		}
	}
	return out
}

fn fmt_f64_opt(vals []f64) string {
	mut parts := []string{cap: vals.len}
	defer {
		unsafe { parts.free() }
	}
	for v in vals {
		if math.abs(v - math.round(v)) < 1e-7 && math.abs(v) < 9e15 {
			parts << '${i64(math.round(v))}'
		} else {
			parts << '${v}'
		}
	}
	return parts.join(',')
}

fn drift_rosenbrock(x []f64, mut grad []f64, _ voidptr) !f64 {
	x0 := x[0]
	x1 := x[1]
	t1 := 1.0 - x0
	t2 := x1 - x0 * x0
	grad[0] = -2.0 * t1 - 400.0 * x0 * t2
	grad[1] = 200.0 * t2
	return t1 * t1 + 100.0 * t2 * t2
}

fn drift_quadratic(x []f64, mut grad []f64, _ voidptr) !f64 {
	mut f := 0.0
	for i := 0; i < x.len; i++ {
		grad[i] = x[i]
		f += 0.5 * x[i] * x[i]
	}
	return f
}

fn run_optimize_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut text_out := ''
	mut float_out := 0.0
	mut bool_out := false
	mut int_out := i64(0)
	mut items_out := []f64{}
	mut observed_writes := []string{}
	mut check_frame_needed := true
	mut dst_before := 'empty'
	mut dst_after := 'empty'
	mut prob_before := 'empty'
	mut prob_after := 'empty'
	defer {
		unsafe {
			if ctx.in_mutation && items_out.cap > 0 {
				items_out.free()
			}
			if ctx.in_mutation && observed_writes.cap > 0 {
				observed_writes.free()
			}
			if dst_before != 'empty' {
				dst_before.free()
			}
			if dst_after != 'empty' {
				dst_after.free()
			}
			if prob_before != 'empty' {
				prob_before.free()
			}
			if prob_after != 'empty' {
				prob_after.free()
			}
		}
	}

	match op {
		'lp_maximize_optimal' {
			check_frame_needed = true
			costs := decode_f64_opt(ctx.when_any(case_id, 'samples')!)!
			cons := decode_f64_opt(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					costs.free()
					cons.free()
				}
			}
			mut p := optimize.new_problem(.maximize, optimize.ProblemLimits{
				max_vars:        2
				max_constraints: 3
			})!
			defer {
				p.destroy()
			}
			prob_before = 'vars=0,cons=0'
			_ = p.add_variable(costs[0], 0.0, math.inf(1))!
			_ = p.add_variable(costs[1], 0.0, math.inf(1))!
			for r := 0; r < 3; r++ {
				row := [cons[r * 3], cons[r * 3 + 1]]
				_ = p.add_constraint(row, .le, cons[r * 3 + 2])!
				unsafe { row.free() }
			}
			prob_after = 'vars=${p.var_count()},cons=${p.constraint_count()}'
			solver := optimize.new_solver(optimize.strict_lp_config(64)!)!
			bctx_bg := bctx.background()
			mut sol := solver.solve(&bctx_bg, &p)!
			defer {
				sol.destroy()
			}
			mut dst := [0.0, 0.0]
			defer {
				unsafe { dst.free() }
			}
			dst_before = fmt_f64_opt(dst)
			_ = sol.copy_values_into(mut dst)!
			dst_after = fmt_f64_opt(dst)
			text_out = sol.status().str()
			float_out = sol.objective() or { 0.0 }
			bool_out = sol.has_primal()
			items_out = dst.clone()
			observed_writes << 'dst'
			observed_writes << 'problem'
		}
		'lp_minimize_general_bounds' {
			check_frame_needed = true
			costs := decode_f64_opt(ctx.when_any(case_id, 'samples')!)!
			params := decode_f64_opt(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					costs.free()
					params.free()
				}
			}
			mut p := optimize.new_problem(.minimize, optimize.ProblemLimits{
				max_vars:        2
				max_constraints: 2
			})!
			defer {
				p.destroy()
			}
			prob_before = 'vars=0,cons=0'
			_ = p.add_variable(costs[0], params[0], params[1])!
			_ = p.add_variable(costs[1], params[2], params[3])!
			row_eq := [1.0, 0.0]
			row_ge := [1.0, 1.0]
			defer {
				unsafe {
					row_eq.free()
					row_ge.free()
				}
			}
			_ = p.add_constraint(row_eq, .eq, params[0])!
			_ = p.add_constraint(row_ge, .ge, params[4])!
			prob_after = 'vars=${p.var_count()},cons=${p.constraint_count()}'
			solver := optimize.new_solver(optimize.strict_lp_config(64)!)!
			bctx_bg := bctx.background()
			mut sol := solver.solve(&bctx_bg, &p)!
			defer {
				sol.destroy()
			}
			mut dst := [0.0, 0.0]
			defer {
				unsafe { dst.free() }
			}
			dst_before = fmt_f64_opt(dst)
			_ = sol.copy_values_into(mut dst)!
			dst_after = fmt_f64_opt(dst)
			text_out = sol.status().str()
			float_out = sol.objective() or { 0.0 }
			bool_out = sol.has_primal()
			items_out = dst.clone()
			observed_writes << 'dst'
			observed_writes << 'problem'
		}
		'lp_infeasible' {
			cons := decode_f64_opt(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { cons.free() }
			}
			mut p := optimize.new_problem(.minimize, optimize.ProblemLimits{
				max_vars:        2
				max_constraints: 2
			})!
			defer {
				p.destroy()
			}
			_ = p.add_variable(1.0, 0.0, math.inf(1))!
			_ = p.add_variable(1.0, 0.0, math.inf(1))!
			r0 := [cons[0], cons[1]]
			r1 := [cons[3], cons[4]]
			defer {
				unsafe {
					r0.free()
					r1.free()
				}
			}
			_ = p.add_constraint(r0, .le, cons[2])!
			_ = p.add_constraint(r1, .ge, cons[5])!
			solver := optimize.new_solver(optimize.strict_lp_config(64)!)!
			bctx_bg := bctx.background()
			mut sol := solver.solve(&bctx_bg, &p)!
			defer {
				sol.destroy()
			}
			mut dst := [7.5, -3.25]
			defer {
				unsafe { dst.free() }
			}
			dst_before = fmt_f64_opt(dst)
			if _ := sol.copy_values_into(mut dst) {
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			dst_after = fmt_f64_opt(dst)
			text_out = sol.status().str()
			bool_out = sol.has_primal() || dst_before != dst_after
		}
		'lp_unbounded' {
			costs := decode_f64_opt(ctx.when_any(case_id, 'samples')!)!
			con := decode_f64_opt(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					costs.free()
					con.free()
				}
			}
			mut p := optimize.new_problem(.maximize, optimize.ProblemLimits{
				max_vars:        2
				max_constraints: 1
			})!
			defer {
				p.destroy()
			}
			_ = p.add_variable(costs[0], 0.0, math.inf(1))!
			_ = p.add_variable(costs[1], 0.0, math.inf(1))!
			row := [con[0], con[1]]
			defer {
				unsafe { row.free() }
			}
			_ = p.add_constraint(row, .le, con[2])!
			solver := optimize.new_solver(optimize.strict_lp_config(64)!)!
			bctx_bg := bctx.background()
			mut sol := solver.solve(&bctx_bg, &p)!
			defer {
				sol.destroy()
			}
			text_out = sol.status().str()
			bool_out = sol.has_primal()
		}
		'lp_iter_limit' {
			lim := ctx.when_int(case_id, 'int_limit')!
			costs := decode_f64_opt(ctx.when_any(case_id, 'samples')!)!
			cons := decode_f64_opt(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					costs.free()
					cons.free()
				}
			}
			mut p := optimize.new_problem(.maximize, optimize.ProblemLimits{
				max_vars:        2
				max_constraints: 3
			})!
			defer {
				p.destroy()
			}
			_ = p.add_variable(costs[0], 0.0, math.inf(1))!
			_ = p.add_variable(costs[1], 0.0, math.inf(1))!
			for r := 0; r < 3; r++ {
				row := [cons[r * 3], cons[r * 3 + 1]]
				_ = p.add_constraint(row, .le, cons[r * 3 + 2])!
				unsafe { row.free() }
			}
			solver := optimize.new_solver(optimize.strict_lp_config(int(lim))!)!
			bctx_bg := bctx.background()
			mut sol := solver.solve(&bctx_bg, &p)!
			defer {
				sol.destroy()
			}
			text_out = sol.status().str()
			bool_out = sol.has_primal()
		}
		'lp_context_cancel_deadline' {
			mut p := optimize.new_problem(.maximize, optimize.ProblemLimits{
				max_vars:        2
				max_constraints: 1
			})!
			defer {
				p.destroy()
			}
			_ = p.add_variable(1.0, 0.0, 5.0)!
			_ = p.add_variable(1.0, 0.0, 5.0)!
			solver := optimize.new_solver(optimize.strict_lp_config(16)!)!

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
			mut sol_c := solver.solve(&cctx, &p)!
			defer {
				sol_c.destroy()
			}

			ts0 := clock.new_timestamp(0, 0, 0, .utc_z, 0, .manual)!
			mut mclk := clock.new_manual_clock(ts0, 100)!
			defer {
				mclk.destroy()
			}
			mref := mclk.monotonic_source()!
			mut mroot := bctx.background_with_clock(mref)!
			mut dctx, mut dcancel := bctx.with_deadline(mut mroot, 200, bctx.ContextOptions{
				max_callbacks: 2
				max_children:  2
			})!
			defer {
				dcancel.close()
				dctx.destroy()
			}
			mclk.advance(200)!
			mut sol_d := solver.solve(&dctx, &p)!
			defer {
				sol_d.destroy()
			}

			uninit := bctx.Context{}
			mut uninit_code := ''
			if _ := solver.solve(&uninit, &p) {
			} else {
				uninit_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			c_str := sol_c.status().str()
			d_str := sol_d.status().str()
			text_out = 'cancel=${c_str}|deadline=${d_str}|uninit_ctx=${uninit_code}'
			bool_out = sol_c.has_primal() || sol_d.has_primal()
			unsafe {
				uninit_code.free()
			}
		}
		'lp_varid_isolation' {
			mut p1 := optimize.new_problem(.minimize, optimize.ProblemLimits{
				max_vars:        1
				max_constraints: 1
			})!
			defer {
				p1.destroy()
			}
			v1 := p1.add_variable(1.0, 0.0, 5.0)!

			mut p2 := optimize.new_problem(.minimize, optimize.ProblemLimits{
				max_vars:        1
				max_constraints: 1
			})!
			defer {
				p2.destroy()
			}
			v2 := p2.add_variable(1.0, 0.0, 5.0)!

			solver := optimize.new_solver(optimize.strict_lp_config(16)!)!
			bg := bctx.background()
			mut sol1 := solver.solve(&bg, &p1)!
			defer {
				sol1.destroy()
			}
			own_some := sol1.value(v1) != none
			foreign_none := sol1.value(v2) == none
			zero_none := sol1.value(optimize.VarId{}) == none
			text_out = 'own_some=${own_some}|foreign_none=${foreign_none}|zero_none=${zero_none}'
			bool_out = own_some && foreign_none && zero_none
		}
		'continuous_lbfgs_rosenbrock' {
			check_frame_needed = true
			x0 := decode_f64_opt(ctx.when_any(case_id, 'samples')!)!
			tol := decode_f64_val(ctx.when_any(case_id, 'float_tol')!)!
			defer {
				unsafe { x0.free() }
			}
			mut obj := optimize.new_objective(2, drift_rosenbrock, unsafe { nil })!
			defer {
				obj.destroy()
			}
			bg := bctx.background()
			cfg := optimize.ContinuousConfig{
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
			mut sol := optimize.minimize(&bg, &obj, x0, cfg)!
			defer {
				sol.destroy()
			}
			mut dst := [0.0, 0.0]
			defer {
				unsafe { dst.free() }
			}
			dst_before = fmt_f64_opt(dst)
			_ = sol.copy_values_into(mut dst)!
			dst_after = fmt_f64_opt(dst)
			text_out = sol.status().str()
			bool_out = sol.has_primal()
			items_out = []f64{cap: dst.len}
			for v in dst {
				r := math.round(v)
				items_out << if math.abs(v - r) <= tol { r } else { v }
			}
			observed_writes << 'dst'
		}
		'continuous_box_pgd' {
			check_frame_needed = true
			x0 := decode_f64_opt(ctx.when_any(case_id, 'samples')!)!
			bounds := decode_f64_opt(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					x0.free()
					bounds.free()
				}
			}
			lo := [bounds[0], bounds[1]]
			hi := [bounds[2], bounds[3]]
			defer {
				unsafe {
					lo.free()
					hi.free()
				}
			}
			mut obj := optimize.new_box_objective(lo, hi, drift_quadratic, unsafe { nil })!
			defer {
				obj.destroy()
			}
			bg := bctx.background()
			mut sol := optimize.minimize(&bg, &obj, x0, optimize.strict_projected_gd_config(100,
				300)!)!
			defer {
				sol.destroy()
			}
			mut dst := [0.0, 0.0]
			defer {
				unsafe { dst.free() }
			}
			dst_before = fmt_f64_opt(dst)
			_ = sol.copy_values_into(mut dst)!
			dst_after = fmt_f64_opt(dst)
			text_out = sol.status().str()
			bool_out = sol.has_primal()
			items_out = dst.clone()
			observed_writes << 'dst'
		}
		'continuous_limit_vs_approx' {
			check_frame_needed = true
			x0 := decode_f64_opt(ctx.when_any(case_id, 'samples')!)!
			lim := int(ctx.when_int(case_id, 'int_limit')!)
			approx_tol := decode_f64_val(ctx.when_any(case_id, 'float_arg')!)!
			defer {
				unsafe { x0.free() }
			}
			mut obj := optimize.new_objective(2, drift_quadratic, unsafe { nil })!
			defer {
				obj.destroy()
			}
			bg := bctx.background()
			cfg_lim := optimize.ContinuousConfig{
				method:          .gradient_descent
				max_iterations:  lim
				max_evals:       20
				grad_tol:        1e-8
				approx_grad_tol: 1e-4
				step_tol:        1e-12
				armijo_c1:       1e-4
				backtrack_ratio: 0.5
				initial_step:    0.5
				history_size:    0
			}
			mut sol_lim := optimize.minimize(&bg, &obj, x0, cfg_lim)!
			defer {
				sol_lim.destroy()
			}

			cfg_app := optimize.ContinuousConfig{
				method:          .gradient_descent
				max_iterations:  lim
				max_evals:       20
				grad_tol:        1e-8
				approx_grad_tol: approx_tol
				step_tol:        1e-12
				armijo_c1:       1e-4
				backtrack_ratio: 0.5
				initial_step:    0.5
				history_size:    0
			}
			mut sol_app := optimize.minimize(&bg, &obj, x0, cfg_app)!
			defer {
				sol_app.destroy()
			}
			mut dst := [0.0, 0.0]
			defer {
				unsafe { dst.free() }
			}
			dst_before = fmt_f64_opt(dst)
			_ = sol_app.copy_values_into(mut dst)!
			dst_after = fmt_f64_opt(dst)
			lim_str := sol_lim.status().str()
			app_str := sol_app.status().str()
			text_out = 'limit=${lim_str}|limit_primal=${sol_lim.has_primal()}|approx=${app_str}|approx_primal=${sol_app.has_primal()}'
			bool_out = sol_app.has_primal() && !sol_lim.has_primal()
			observed_writes << 'dst'
		}
		'optimize_zero_invalid' {
			mut sense_code := ''
			if _ := optimize.new_problem(.unset, optimize.ProblemLimits{
				max_vars:        1
				max_constraints: 1
			})
			{
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				sense_code = err_code.clone()
				errors.destroy_error(err)
			}

			mut p := optimize.new_problem(.minimize, optimize.ProblemLimits{
				max_vars:        1
				max_constraints: 1
			})!
			defer {
				p.destroy()
			}
			mut bounds_code := ''
			if _ := p.add_variable(1.0, 5.0, 2.0) {
			} else {
				bounds_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			_ = p.add_variable(1.0, 0.0, 5.0)!
			c_row := [1.0]
			defer {
				unsafe { c_row.free() }
			}
			_ = p.add_constraint(c_row, .le, 4.0)!
			prob_before = 'vars=${p.var_count()},cons=${p.constraint_count()}'
			mut vac_code := ''
			if _ := p.add_variable(1.0, 0.0, 5.0) {
			} else {
				vac_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut cap_code := ''
			if _ := p.add_constraint(c_row, .le, 3.0) {
			} else {
				cap_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			prob_after = 'vars=${p.var_count()},cons=${p.constraint_count()}'
			mut nil_code := ''
			if _ := optimize.new_objective(2, unsafe { nil }, unsafe { nil }) {
			} else {
				nil_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut uninit_code := ''
			z_sol := optimize.Solution{}
			mut dst := [9.0]
			defer {
				unsafe { dst.free() }
			}
			dst_before = fmt_f64_opt(dst)
			if _ := z_sol.copy_values_into(mut dst) {
			} else {
				uninit_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			dst_after = fmt_f64_opt(dst)
			text_out = 'sense=${sense_code}|bounds=${bounds_code}|var_after_con=${vac_code}|cap=${cap_code}|nil_cb=${nil_code}|uninit=${uninit_code}'
			unsafe {
				sense_code.free()
				bounds_code.free()
				vac_code.free()
				cap_code.free()
				nil_code.free()
				uninit_code.free()
			}
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	if check_frame_needed {
		mut dst_frame := map[string]json2.Any{}
		dst_frame['before'] = json2.Any(dst_before)
		dst_frame['after'] = json2.Any(dst_after)
		mut prob_frame := map[string]json2.Any{}
		prob_frame['before'] = json2.Any(prob_before)
		prob_frame['after'] = json2.Any(prob_after)
		mut frame_map := map[string]json2.Any{}
		frame_map['dst'] = json2.Any(dst_frame)
		frame_map['problem'] = json2.Any(prob_frame)
		frame_json := json2.Any(frame_map).json_str()
		defer {
			unsafe { frame_json.free() }
		}
		ctx.check_frame(case_id, frame_json)!
	}

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['text_output'] = json2.Any(text_out)
	obs_map['float_output'] = json2.Any(float_out)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['int_output'] = json2.Any(int_out)
	mut item_arr := []json2.Any{cap: items_out.len}
	for v in items_out {
		item_arr << json2.Any(v)
	}
	obs_map['items'] = json2.Any(item_arr)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			obs.free()
			item_arr.free()
			if err_code != '' {
				err_code.free()
			}
			if text_out != '' {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, observed_writes)
	}
}

fn test_linalg_optimize_contract() ! {
	cases := [
		'lp-maximize-optimal-and-primal-extraction',
		'lp-minimize-eq-ge-and-general-bounds',
		'lp-infeasible-denies-primal',
		'lp-unbounded-denies-primal',
		'lp-iteration-limit-denies-primal',
		'lp-context-cancel-and-deadline',
		'lp-varid-cross-problem-rejected',
		'continuous-lbfgs-rosenbrock-optimal',
		'continuous-box-projected-gd-active-boundary',
		'continuous-iteration-limit-vs-approximate',
		'optimize-invalid-limits-and-zero-value-fail-closed',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'linalg-optimize'
		test:     'tools.drift.tests.linalg_optimize_drift_test#test_linalg_optimize_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_optimize_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
