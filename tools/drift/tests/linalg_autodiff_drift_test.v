module main

import base.errors
import drift_v
import linalg.autodiff
import math
import tensor
import x.json2

fn decode_f64_ad(any_val json2.Any) !f64 {
	return match any_val {
		f64 { any_val }
		i64 { f64(any_val) }
		int { f64(any_val) }
		else { error('value is not numeric') }
	}
}

fn decode_f64_slice_ad(any_val json2.Any) ![]f64 {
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

fn fmt_f64_ad(vals []f64) string {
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

fn drift_ad_scalar_comp(x autodiff.Dual, _ voidptr) !autodiff.Dual {
	t1 := x.sin().exp()
	num := x.square().add_const(1.0).ln()!
	den := x.sqrt()!
	t2 := num.div(den)!
	return t1.add(t2).add(x.tanh()).add(x.sigmoid())
}

fn drift_ad_sum_sq(xs []autodiff.Dual, _ voidptr) !autodiff.Dual {
	mut acc := autodiff.dual_const(0.0)
	for x in xs {
		acc = acc.add(x.square())
	}
	return acc
}

fn drift_ad_2d_dual(xs []autodiff.Dual, _ voidptr) !autodiff.Dual {
	x := xs[0]
	y := xs[1]
	t1 := x.mul(y).sin()
	t2 := x.square().add(y.square()).add_const(1.0).ln()!
	t3 := x.sub(y).exp()
	return t1.add(t2).add(t3)
}

fn drift_ad_3d_dual(xs []autodiff.Dual, _ voidptr) !autodiff.Dual {
	p0 := xs[0].pow_const(3.0)!
	p1 := xs[0].mul(xs[1]).scale(2.0)
	p2 := xs[1].sin()
	p3 := xs[2].exp()
	return p0.add(p1).sub(p2).add(p3)
}

fn drift_ad_3d_primal(xs []f64, _ voidptr) !f64 {
	return xs[0] * xs[0] * xs[0] + 2.0 * xs[0] * xs[1] - math.sin(xs[1]) + math.exp(xs[2])
}

fn run_autodiff_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut text_out := ''
	mut float_out := 0.0
	mut float_sec := 0.0
	mut bool_out := false
	mut int_out := i64(0)
	mut items_out := []f64{}
	mut observed_writes := []string{}
	mut dst_before := 'empty'
	mut dst_after := 'empty'
	mut tape_before := 'empty'
	mut tape_after := 'empty'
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
			if tape_before != 'empty' {
				tape_before.free()
			}
			if tape_after != 'empty' {
				tape_after.free()
			}
		}
	}

	match op {
		'dual_analytic' {
			x := decode_f64_ad(ctx.when_any(case_id, 'float_input')!)!
			tol := decode_f64_ad(ctx.when_any(case_id, 'float_tol')!)!
			res := autodiff.derivative(drift_ad_scalar_comp, x, unsafe { nil }, .reject)!
			s := math.sin(x)
			c := math.cos(x)
			e := math.exp(s)
			x2p1 := x * x + 1.0
			ln_v := math.log(x2p1)
			sq := math.sqrt(x)
			th := math.tanh(x)
			sig := 1.0 / (1.0 + math.exp(-x))
			ev := e + ln_v / sq + th + sig
			ed := e * c + ((2.0 * x / x2p1) * sq - ln_v / (2.0 * sq)) / x + (1.0 - th * th) +
				sig * (1.0 - sig)
			nan_abs := autodiff.dual(math.nan(), 1.0).abs()
			p_big := math.ldexp(1.0, 54)
			par := autodiff.dual_var(-1.0).pow_const(p_big)!
			bool_out = math.abs(res.val - ev) <= tol && math.abs(res.deriv - ed) <= tol
				&& math.is_nan(nan_abs.val) && math.is_nan(nan_abs.deriv) && par.val == 1.0
				&& par.deriv == -p_big
		}
		'dual_grad_forward' {
			xv := decode_f64_slice_ad(ctx.when_any(case_id, 'samples')!)!
			dir := decode_f64_slice_ad(ctx.when_any(case_id, 'samples_b')!)!
			tol := decode_f64_ad(ctx.when_any(case_id, 'float_tol')!)!
			defer {
				unsafe {
					xv.free()
					dir.free()
				}
			}
			dd := autodiff.directional_derivative(drift_ad_sum_sq, xv, dir, unsafe { nil },
				.reject)!
			mut dst := []f64{len: xv.len}
			defer {
				unsafe { dst.free() }
			}
			dst_before = fmt_f64_ad(dst)
			fv := autodiff.gradient_forward_into(drift_ad_sum_sq, xv, mut dst, unsafe { nil },
				.reject)!
			dst_after = fmt_f64_ad(dst)
			float_out = dd.deriv
			items_out = dst.clone()
			bool_out = math.abs(fv - dd.val) <= tol
			observed_writes << 'dst'
		}
		'dual_domain_errors' {
			mut div0 := ''
			mut sqrt0 := ''
			mut ln0 := ''
			mut pow0 := ''
			if _ := autodiff.dual_var(1.0).div(autodiff.dual_const(0.0)) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				div0 = err_code.clone()
				errors.destroy_error(err)
			}
			if _ := autodiff.dual_var(0.0).sqrt() {
			} else {
				sqrt0 = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			if _ := autodiff.dual_var(0.0).ln() {
			} else {
				ln0 = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			if _ := autodiff.dual_var(0.0).pow(autodiff.dual_const(2.0)) {
			} else {
				pow0 = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'div0=${div0}|sqrt0=${sqrt0}|ln0=${ln0}|pow0=${pow0}'
			unsafe {
				div0.free()
				sqrt0.free()
				ln0.free()
				pow0.free()
			}
		}
		'tape_vs_dual' {
			pts := decode_f64_slice_ad(ctx.when_any(case_id, 'samples')!)!
			tol := decode_f64_ad(ctx.when_any(case_id, 'float_tol')!)!
			defer {
				unsafe { pts.free() }
			}
			mut g_fwd := [0.0, 0.0]
			defer {
				unsafe { g_fwd.free() }
			}
			f_fwd := autodiff.gradient_forward_into(drift_ad_2d_dual, pts, mut g_fwd, unsafe { nil },
				.reject)!
			mut t := autodiff.new_tape(autodiff.strict_tape_config(64)!)!
			defer {
				t.destroy()
			}
			tape_before = 'len=${t.len()},has_grads=${t.has_gradients()}'
			x := t.param(pts[0])!
			y := t.param(pts[1])!
			t1 := t.sin(t.mul(x, y)!)!
			x2 := t.square(x)!
			y2 := t.square(y)!
			t2 := t.ln(t.add_const(t.add(x2, y2)!, 1.0)!)!
			t3 := t.exp(t.sub(x, y)!)!
			loss := t.add(t.add(t1, t2)!, t3)!
			t.backward(loss)!
			tape_after = 'len=${t.len()},has_grads=${t.has_gradients()}'
			gx := t.grad(x) or { math.nan() }
			gy := t.grad(y) or { math.nan() }
			// Independent analytic check.
			xv := pts[0]
			yv := pts[1]
			denom := xv * xv + yv * yv + 1.0
			ex := math.exp(xv - yv)
			ax := math.cos(xv * yv) * yv + (2.0 * xv) / denom + ex
			ay := math.cos(xv * yv) * xv + (2.0 * yv) / denom - ex
			bool_out = math.abs(t.value(loss)! - f_fwd) <= tol && math.abs(gx - g_fwd[0]) <= tol
				&& math.abs(gy - g_fwd[1]) <= tol && math.abs(gx - ax) <= tol
				&& math.abs(gy - ay) <= tol
			observed_writes << 'tape'
		}
		'tape_accumulate_zero' {
			xv := decode_f64_ad(ctx.when_any(case_id, 'float_input')!)!
			seed := decode_f64_ad(ctx.when_any(case_id, 'float_arg')!)!
			mut t := autodiff.new_tape(autodiff.strict_tape_config(16)!)!
			defer {
				t.destroy()
			}
			tape_before = 'len=${t.len()},has_grads=${t.has_gradients()}'
			x := t.param(xv)!
			u := t.square(x)!
			y := t.square(u)!
			t.backward(y)!
			float_out = t.grad(x) or { 0.0 }
			t.backward_accumulate(y, seed)!
			float_sec = t.grad(x) or { 0.0 }
			t.zero_grad()!
			tape_after = 'len=${t.len()},has_grads=${t.has_gradients()}'
			bool_out = !t.has_gradients() && t.grad(x) == none
			observed_writes << 'tape'
		}
		'tape_matvec_and_dot' {
			a_data := decode_f64_slice_ad(ctx.when_any(case_id, 'samples')!)!
			x_data := decode_f64_slice_ad(ctx.when_any(case_id, 'samples_b')!)!
			tol := decode_f64_ad(ctx.when_any(case_id, 'float_tol')!)!
			defer {
				unsafe {
					a_data.free()
					x_data.free()
				}
			}
			a_shape := tensor.shape_2d(2, 2)!
			mut a_ten := tensor.from_slice[f64](a_data, a_shape, .row_major)!
			defer {
				a_ten.destroy()
			}
			mut t := autodiff.new_tape(autodiff.strict_tape_config(64)!)!
			defer {
				t.destroy()
			}
			tape_before = 'len=${t.len()},has_grads=${t.has_gradients()}'
			mut xv := []autodiff.Var{len: 2}
			mut yv := []autodiff.Var{len: 2}
			defer {
				unsafe {
					xv.free()
					yv.free()
				}
			}
			_ = t.params_from_slice_into(x_data, mut xv)!
			t.matvec_into(a_ten.as_view()!, xv, mut yv)!
			loss_sum := t.sum(yv)!
			t.backward(loss_sum)!
			mut dst := [0.0, 0.0]
			defer {
				unsafe { dst.free() }
			}
			dst_before = fmt_f64_ad(dst)
			_ = t.copy_grads_into(mut dst, xv)!
			dst_after = fmt_f64_ad(dst)

			// Also verify dot(x, A*x) gradient = (A + A^T) * x.
			q := t.dot(xv, yv)!
			t.backward(q)!
			tape_after = 'len=${t.len()},has_grads=${t.has_gradients()}'
			dq0 := t.grad(xv[0]) or { math.nan() }
			dq1 := t.grad(xv[1]) or { math.nan() }
			ex0 := 2.0 * a_data[0] * x_data[0] + (a_data[1] + a_data[2]) * x_data[1]
			ex1 := (a_data[1] + a_data[2]) * x_data[0] + 2.0 * a_data[3] * x_data[1]
			items_out = dst.clone()
			bool_out = math.abs(dq0 - ex0) <= tol && math.abs(dq1 - ex1) <= tol
			observed_writes << 'dst'
			observed_writes << 'tape'
		}
		'tape_handle_lifetime' {
			mut t1 := autodiff.new_tape(autodiff.strict_tape_config(8)!)!
			mut t2 := autodiff.new_tape(autodiff.strict_tape_config(8)!)!
			defer {
				t1.destroy()
				t2.destroy()
			}
			v1 := t1.param(1.0)!
			t1.reset()
			// Populate t1 at index 0 with live gradients so stale check isolates generation (not bounds)
			// and align t2's generation with t1 so cross-tape check isolates tape_id (not generation/bounds).
			v1_live := t1.param(9.0)!
			t1.backward(v1_live)!
			t2.reset()
			v2 := t2.param(2.0)!
			tape_before = 'len=${t1.len()},gen=${t1.generation()},has_grads=${t1.has_gradients()},g0=${t1.grad(v1_live) or { -1.0 }}'

			mut stale := ''
			mut cross := ''
			mut zero := ''
			if _ := t1.square(v1) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				stale = err_code.clone()
				errors.destroy_error(err)
			}
			if _ := t1.square(v2) {
			} else {
				cross = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			if _ := t1.square(autodiff.Var{}) {
			} else {
				zero = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			stale_grad_none := t1.grad(v1) == none && t1.grad(v2) == none
				&& (t1.grad(v1_live) or { 0.0 }) == 1.0
			tape_after = 'len=${t1.len()},gen=${t1.generation()},has_grads=${t1.has_gradients()},g0=${t1.grad(v1_live) or { -1.0 }}'
			text_out = 'stale=${stale}|cross=${cross}|zero=${zero}|stale_grad_none=${stale_grad_none}'
			unsafe {
				stale.free()
				cross.free()
				zero.free()
			}
		}
		'tape_capacity_atomic' {
			lim := int(ctx.when_int(case_id, 'int_limit')!)
			vals := decode_f64_slice_ad(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { vals.free() }
			}
			mut t := autodiff.new_tape(autodiff.strict_tape_config(lim)!)!
			defer {
				t.destroy()
			}
			mut pvars := []autodiff.Var{len: vals.len}
			defer {
				unsafe { pvars.free() }
			}
			_ = t.params_from_slice_into(vals, mut pvars)!
			// Establish live gradients before overflow attempt to prove adjoints survive untouched.
			t.backward(pvars[0])!
			tape_before = 'len=${t.len()},has_grads=${t.has_gradients()},g0=${t.grad(pvars[0]) or { -1.0 }},v0=${t.value(pvars[0])!},v2=${t.value(pvars[2])!}'
			if _ := t.add(pvars[0], pvars[1]) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			tape_after = 'len=${t.len()},has_grads=${t.has_gradients()},g0=${t.grad(pvars[0]) or { -1.0 }},v0=${t.value(pvars[0])!},v2=${t.value(pvars[2])!}'
			int_out = i64(t.len())
			bool_out = t.len() == lim && t.has_gradients() && (t.grad(pvars[0]) or { 0.0 }) == 1.0
				&& t.value(pvars[0])! == vals[0] && t.value(pvars[1])! == vals[1]
				&& t.value(pvars[2])! == vals[2]
		}
		'grad_check_pass' {
			xv := decode_f64_slice_ad(ctx.when_any(case_id, 'samples')!)!
			tol := decode_f64_ad(ctx.when_any(case_id, 'float_tol')!)!
			defer {
				unsafe { xv.free() }
			}
			mut g := []f64{len: xv.len}
			defer {
				unsafe { g.free() }
			}
			_ = autodiff.gradient_forward_into(drift_ad_3d_dual, xv, mut g, unsafe { nil },
				.reject)!
			cfg := autodiff.strict_gradient_check_config(1e-6, tol, tol)!
			rep := autodiff.check_gradient(drift_ad_3d_primal, xv, g, unsafe { nil }, cfg)!
			bool_out = rep.passed
			int_out = i64(rep.checked_count)
		}
		'grad_check_fail' {
			xv := decode_f64_slice_ad(ctx.when_any(case_id, 'samples')!)!
			tol := decode_f64_ad(ctx.when_any(case_id, 'float_tol')!)!
			defer {
				unsafe { xv.free() }
			}
			mut g := []f64{len: xv.len}
			defer {
				unsafe { g.free() }
			}
			_ = autodiff.gradient_forward_into(drift_ad_3d_dual, xv, mut g, unsafe { nil },
				.reject)!
			g[1] += 0.5
			cfg := autodiff.strict_gradient_check_config(1e-6, tol, tol)!
			rep := autodiff.check_gradient(drift_ad_3d_primal, xv, g, unsafe { nil }, cfg)!
			bool_out = rep.passed
			int_out = i64(rep.worst_index)
		}
		'autodiff_zero_unset' {
			mut cfg_c := ''
			mut chk_c := ''
			mut uninit_c := ''
			mut nil_c := ''
			if _ := (autodiff.TapeConfig{}).validate() {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				cfg_c = err_code.clone()
				errors.destroy_error(err)
			}
			if _ := (autodiff.GradientCheckConfig{}).validate() {
			} else {
				chk_c = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut z := autodiff.Tape{}
			if _ := z.param(1.0) {
			} else {
				uninit_c = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			if _ := autodiff.derivative(unsafe { nil }, 1.0, unsafe { nil }, .reject) {
			} else {
				nil_c = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'cfg=${cfg_c}|chk=${chk_c}|uninit=${uninit_c}|nil_cb=${nil_c}'
			unsafe {
				cfg_c.free()
				chk_c.free()
				uninit_c.free()
				nil_c.free()
			}
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	mut dst_frame := map[string]json2.Any{}
	dst_frame['before'] = json2.Any(dst_before)
	dst_frame['after'] = json2.Any(dst_after)
	mut tape_frame := map[string]json2.Any{}
	tape_frame['before'] = json2.Any(tape_before)
	tape_frame['after'] = json2.Any(tape_after)
	mut frame_map := map[string]json2.Any{}
	frame_map['dst'] = json2.Any(dst_frame)
	frame_map['tape'] = json2.Any(tape_frame)
	frame_json := json2.Any(frame_map).json_str()
	defer {
		unsafe { frame_json.free() }
	}
	ctx.check_frame(case_id, frame_json)!

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['text_output'] = json2.Any(text_out)
	obs_map['float_output'] = json2.Any(float_out)
	obs_map['float_secondary'] = json2.Any(float_sec)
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

fn test_linalg_autodiff_contract() ! {
	cases := [
		'dual-derivative-analytic-composition',
		'dual-directional-and-forward-gradient',
		'dual-domain-errors-rejected',
		'tape-reverse-matches-forward-and-analytic',
		'tape-backward-accumulate-no-double-count',
		'tape-vector-ops-and-tensor-matvec',
		'tape-stale-cross-and-zero-handles-rejected',
		'tape-capacity-exceeded-error-atomic',
		'gradient-check-passes-analytic-gradient',
		'gradient-check-detects-perturbed-gradient',
		'autodiff-zero-value-and-unset-fail-closed',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'linalg-autodiff'
		test:     'tools.drift.tests.linalg_autodiff_drift_test#test_linalg_autodiff_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_autodiff_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
