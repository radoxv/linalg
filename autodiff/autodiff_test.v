module autodiff

import base.errors
import base.resources
import math
import tensor

fn approx(a f64, b f64, tol f64) bool {
	return math.abs(a - b) <= tol
}

fn scalar_comp_dual(x Dual, _ voidptr) !Dual {
	// f(x) = exp(sin(x)) + ln(x^2 + 1) / sqrt(x) + tanh(x) + sigmoid(x)
	t1 := x.sin().exp()
	num := x.square().add_const(1.0).ln()!
	den := x.sqrt()!
	t2 := num.div(den)!
	return t1.add(t2).add(x.tanh()).add(x.sigmoid())
}

fn scalar_comp_analytic(x f64) (f64, f64) {
	s := math.sin(x)
	c := math.cos(x)
	e := math.exp(s)
	v1 := e
	d1 := e * c

	x2p1 := x * x + 1.0
	ln_x2p1 := math.log(x2p1)
	sq := math.sqrt(x)
	v2 := ln_x2p1 / sq
	d_num := (2.0 * x) / x2p1
	d_den := 1.0 / (2.0 * sq)
	d2 := (d_num * sq - ln_x2p1 * d_den) / x

	th := math.tanh(x)
	v3 := th
	d3 := 1.0 - th * th

	sig := 1.0 / (1.0 + math.exp(-x))
	v4 := sig
	d4 := sig * (1.0 - sig)
	return v1 + v2 + v3 + v4, d1 + d2 + d3 + d4
}

fn vec_sum_squares_dual(xs []Dual, _ voidptr) !Dual {
	mut acc := dual_const(0.0)
	for x in xs {
		acc = acc.add(x.square())
	}
	return acc
}

fn vec_fail_last_seed(xs []Dual, user_data voidptr) !Dual {
	if xs[xs.len - 1].deriv != 0.0 {
		return dual(0.0, math.nan())
	}
	return vec_sum_squares_dual(xs, user_data)
}

fn test_gradient_forward_into_atomic_at_scratch_boundary() ! {
	for n in 32 .. 34 {
		mut x := []f64{len: n, init: 2.0}
		defer {
			unsafe { x.free() }
		}
		if _ := gradient_forward_into(vec_fail_last_seed, x, mut x, unsafe { nil },
			.reject)
		{
			assert false
		} else {
			assert errors.code_of(err) == err_nan_or_inf
			errors.destroy_error(err)
		}
		for v in x {
			assert v == 2.0
		}
		assert gradient_forward_into(vec_sum_squares_dual, x, mut x, unsafe { nil },
			.reject)! == 4.0 * f64(n)
		for v in x {
			assert v == 4.0
		}
	}
}

fn vec_poly_dual(xs []Dual, _ voidptr) !Dual {
	// f(x0, x1, x2) = x0^3 + 2*x0*x1 - sin(x1) + exp(x2)
	p0 := xs[0].pow_const(3.0)!
	p1 := xs[0].mul(xs[1]).scale(2.0)
	p2 := xs[1].sin()
	p3 := xs[2].exp()
	return p0.add(p1).sub(p2).add(p3)
}

fn vec_poly_primal(xs []f64, _ voidptr) !f64 {
	return xs[0] * xs[0] * xs[0] + 2.0 * xs[0] * xs[1] - math.sin(xs[1]) + math.exp(xs[2])
}

fn scalar_cubic_primal(x f64, _ voidptr) !f64 {
	return x * x * x - 2.0 * x + math.cos(x)
}

fn failing_dual_cb(_ Dual, _ voidptr) !Dual {
	return error('boom')
}

fn domain_fail_dual_cb(x Dual, _ voidptr) !Dual {
	return x.ln()
}

fn failing_primal_cb(_ []f64, _ voidptr) !f64 {
	return error('primal failure')
}

fn scaled_quad_dual(xs []Dual, ud voidptr) !Dual {
	scale := unsafe { *(&f64(ud)) }
	return xs[0].square().scale(scale)
}

fn test_autodiff_config_and_zero_value_fail_closed() {
	if _ := (TapeConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := (TapeConfig{
		max_nodes:  0
		nan_policy: .reject
	}).validate()
	{
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := (GradientCheckConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := (GradientCheckConfig{
		method:     .central
		step:       1e-6
		abs_tol:    0.0
		rel_tol:    0.0
		nan_policy: .reject
	}).validate()
	{
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}

	mut z := Tape{}
	assert !z.is_valid()
	assert z.len() == 0
	assert z.cap() == 0
	assert z.generation() == 0
	assert !z.has_gradients()
	assert z.grad(Var{}) == none
	if _ := z.param(1.0) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	if _ := z.zero_grad() {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	z.reset()
	z.destroy()
	z.destroy()

	z_var := Var{}
	assert !z_var.is_valid()
	assert z_var.index() == -1
}

fn test_dual_elementary_domain_and_drivers() ! {
	// Dual.abs preserves NaN and uses 0.0 subgradient at 0.0.
	nan_abs := dual(math.nan(), 1.0).abs()
	assert math.is_nan(nan_abs.val) && math.is_nan(nan_abs.deriv)
	z_abs := dual_var(0.0).abs()
	assert z_abs.val == 0.0 && z_abs.deriv == 0.0
	n_abs := dual_var(-3.0).abs()
	assert n_abs.val == 3.0 && n_abs.deriv == -1.0

	// Dual.pow_const parity sign for large exact-integer power.
	p_big := math.ldexp(1.0, 54)
	r := dual_var(-1.0).pow_const(p_big)!
	assert r.val == 1.0 && r.deriv == -p_big

	// Analytic composition via derivative driver.
	x := 1.5
	res := derivative(scalar_comp_dual, x, unsafe { nil }, .reject)!
	ev, ed := scalar_comp_analytic(x)
	assert approx(res.val, ev, 1e-12)
	assert approx(res.deriv, ed, 1e-12)

	// Directional derivative & forward gradient (including aliased x == dst).
	xv := [2.0, -3.0, 4.0]
	dir := [1.0, 2.0, -1.0]
	defer {
		unsafe {
			xv.free()
			dir.free()
		}
	}
	dd := directional_derivative(vec_sum_squares_dual, xv, dir, unsafe { nil }, .reject)!
	assert approx(dd.val, 29.0, 1e-12)
	assert approx(dd.deriv, -16.0, 1e-12)

	mut g := [0.0, 0.0, 0.0]
	defer {
		unsafe { g.free() }
	}
	fv := gradient_forward_into(vec_sum_squares_dual, xv, mut g, unsafe { nil }, .reject)!
	assert approx(fv, 29.0, 1e-12)
	assert approx(g[0], 4.0, 1e-12) && approx(g[1], -6.0, 1e-12) && approx(g[2], 8.0, 1e-12)

	// Aliasing x and dst safely via staged buffer.
	mut aliased := [2.0, -3.0, 4.0]
	defer {
		unsafe { aliased.free() }
	}
	fv_alias := gradient_forward_into(vec_sum_squares_dual, aliased, mut aliased, unsafe { nil },
		.reject)!
	assert approx(fv_alias, 29.0, 1e-12)
	assert approx(aliased[0], 4.0, 1e-12) && approx(aliased[1], -6.0, 1e-12)
		&& approx(aliased[2], 8.0, 1e-12)

	// user_data forwarding.
	factor := 3.5
	ux := [2.0]
	mut ug := [0.0]
	defer {
		unsafe {
			ux.free()
			ug.free()
		}
	}
	uf := gradient_forward_into(scaled_quad_dual, ux, mut ug, voidptr(&factor), .reject)!
	assert approx(uf, 14.0, 1e-12) && approx(ug[0], 14.0, 1e-12)

	// Domain error rejections.
	if _ := dual_var(1.0).div(dual_const(0.0)) {
		assert false
	} else {
		assert errors.code_of(err) == err_domain_error
		errors.destroy_error(err)
	}
	if _ := dual_var(0.0).sqrt() {
		assert false
	} else {
		assert errors.code_of(err) == err_domain_error
		errors.destroy_error(err)
	}
	if _ := dual_var(0.0).ln() {
		assert false
	} else {
		assert errors.code_of(err) == err_domain_error
		errors.destroy_error(err)
	}
	if _ := dual_var(0.0).pow(dual_const(2.0)) {
		assert false
	} else {
		assert errors.code_of(err) == err_domain_error
		errors.destroy_error(err)
	}
	if _ := dual_var(0.0).pow_const(0.5) {
		assert false
	} else {
		assert errors.code_of(err) == err_domain_error
		errors.destroy_error(err)
	}
	if _ := dual_var(-2.0).pow_const(0.5) {
		assert false
	} else {
		assert errors.code_of(err) == err_domain_error
		errors.destroy_error(err)
	}

	// Nil callback, callback error, and domain propagation through derivative.
	if _ := derivative(unsafe { nil }, 1.0, unsafe { nil }, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nil_callback
		errors.destroy_error(err)
	}
	if _ := derivative(failing_dual_cb, 1.0, unsafe { nil }, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_callback_failed
		errors.destroy_error(err)
	}
	if _ := derivative(domain_fail_dual_cb, 0.0, unsafe { nil }, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_domain_error
		errors.destroy_error(err)
	}

	// NaN reject vs propagate.
	if _ := derivative(scalar_comp_dual, math.nan(), unsafe { nil }, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	nan_x := [math.nan()]
	mut dst_guard := [9.0]
	defer {
		unsafe {
			nan_x.free()
			dst_guard.free()
		}
	}
	if _ := gradient_forward_into(vec_sum_squares_dual, nan_x, mut dst_guard, unsafe { nil },
		.reject)
	{
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert dst_guard[0] == 9.0
}

fn test_tape_recording_accumulation_handles_and_budget() ! {
	cfg := strict_tape_config(64)!
	mut t := new_tape(cfg)!
	defer {
		t.destroy()
	}
	assert t.is_valid() && t.cap() == 64 && t.len() == 0 && t.generation() == 1
	assert !t.has_gradients()

	// y = (x^2)^2 = x^4 at x = 2 => dy/dx = 32; backward_accumulate(y, 2) => 96.
	x := t.param(2.0)!
	u := t.square(x)!
	y := t.square(u)!
	assert t.value(y)! == 16.0
	assert t.grad(x) == none

	mut g_dst := [7.0]
	vars_x := [x]
	defer {
		unsafe {
			g_dst.free()
			vars_x.free()
		}
	}
	if _ := t.copy_grads_into(mut g_dst, vars_x) {
		assert false
	} else {
		assert errors.code_of(err) == err_no_gradients
		errors.destroy_error(err)
	}
	assert g_dst[0] == 7.0

	t.backward(y)!
	assert t.has_gradients()
	g1 := t.grad(x) or { return error('missing grad') }
	assert approx(g1, 32.0, 1e-12)

	t.backward_accumulate(y, 2.0)!
	g2 := t.grad(x) or { return error('missing accumulated grad') }
	assert approx(g2, 96.0, 1e-12)

	// Appending a new node invalidates has_gradients().
	_ = t.add_const(y, 1.0)!
	assert !t.has_gradients()
	assert t.grad(x) == none

	t.backward(y)!
	t.zero_grad()!
	assert !t.has_gradients()
	assert t.grad(x) == none

	// Stale handle after reset() and cross-tape isolation.
	t.reset()
	assert t.len() == 0 && t.generation() == 2
	if _ := t.value(x) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_handle
		errors.destroy_error(err)
	}
	assert t.grad(x) == none

	mut t2 := new_tape(strict_tape_config(8)!)!
	defer {
		t2.destroy()
	}
	x2 := t2.param(3.0)!
	if _ := t.square(x2) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_handle
		errors.destroy_error(err)
	}
	if _ := t.square(Var{}) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_handle
		errors.destroy_error(err)
	}

	// Budgeted allocation and closed/exhausted budget rejection.
	mut b_ok := resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(1024 * 1024)
			hard: resources.finite_limit(1024 * 1024)
		}
		max_active_leases: 8
	})!
	defer {
		b_ok.destroy()
	}
	mut tb := new_tape_with_budget(strict_tape_config(16)!, mut b_ok)!
	assert tb.is_valid()
	assert b_ok.used() > 0
	tb.destroy()
	tb.destroy()
	assert b_ok.used() == 0

	mut b_small := resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(16)
			hard: resources.finite_limit(16)
		}
		max_active_leases: 4
	})!
	defer {
		b_small.destroy()
	}
	if _ := new_tape_with_budget(strict_tape_config(16)!, mut b_small) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	b_small.close()
	if _ := new_tape_with_budget(strict_tape_config(1)!, mut b_small) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
}

fn test_tape_tensor_matvec_dot_and_atomicity() ! {
	a_data := [1.0, 2.0, 3.0, 4.0]
	x_data := [2.0, -1.0]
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
	x_shape := tensor.shape_1d(2)!
	mut x_ten := tensor.from_slice[f64](x_data, x_shape, .row_major)!
	defer {
		x_ten.destroy()
	}
	mut g_ten := tensor.zeros[f64](x_shape, .row_major)!
	defer {
		g_ten.destroy()
	}

	mut t := new_tape(strict_tape_config(64)!)!
	defer {
		t.destroy()
	}
	mut xv := []Var{len: 2}
	mut yv := []Var{len: 2}
	defer {
		unsafe {
			xv.free()
			yv.free()
		}
	}
	n_read := t.params_from_tensor_into(x_ten.as_view()!, mut xv)!
	assert n_read == 2
	t.matvec_into(a_ten.as_view()!, xv, mut yv)!
	assert approx(t.value(yv[0])!, 0.0, 1e-12)
	assert approx(t.value(yv[1])!, 2.0, 1e-12)

	loss := t.sum(yv)!
	t.backward(loss)!
	mut g_mv := g_ten.as_mut_view()!
	copied := t.copy_grads_tensor_into(mut g_mv, xv)!
	assert copied == 2
	assert approx(g_ten.at_1d(0)!, 4.0, 1e-12)
	assert approx(g_ten.at_1d(1)!, 6.0, 1e-12)

	// In-place aliased matvec_into (x == dst) and squared_norm / dot.
	mut aliased_v := [xv[0], xv[1]]
	defer {
		unsafe { aliased_v.free() }
	}
	t.matvec_into(a_ten.as_view()!, aliased_v, mut aliased_v)!
	assert approx(t.value(aliased_v[0])!, 0.0, 1e-12)
	assert approx(t.value(aliased_v[1])!, 2.0, 1e-12)

	sn := t.squared_norm(aliased_v)!
	t.backward(sn)!
	// y = [0, 2], d(||Ax||^2)/dx = 2 * A^T * y = 2 * [1*0 + 3*2, 2*0 + 4*2] = [12, 16]
	assert approx(t.grad(xv[0]) or { 0.0 }, 12.0, 1e-12)
	assert approx(t.grad(xv[1]) or { 0.0 }, 16.0, 1e-12)

	// A finite coefficient overflows only while recording the second row.
	a_ten.set_2d(1, 0, math.max_f64)!
	saved_len := t.len()
	if _ := t.matvec_into(a_ten.as_view()!, xv, mut yv) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert t.len() == saved_len && t.has_gradients()
	assert t.value(yv[0])! == 0.0 && t.value(yv[1])! == 2.0

	// Capacity-exceeded error atomicity on single-node and matvec_into.
	mut small := new_tape(strict_tape_config(3)!)!
	defer {
		small.destroy()
	}
	p_in := [1.0, 2.0, 3.0]
	mut p_vars := []Var{len: 3}
	defer {
		unsafe {
			p_in.free()
			p_vars.free()
		}
	}
	_ = small.params_from_slice_into(p_in, mut p_vars)!
	assert small.len() == 3
	if _ := small.add(p_vars[0], p_vars[1]) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert small.len() == 3
	assert small.value(p_vars[0])! == 1.0
	assert small.value(p_vars[2])! == 3.0

	// Recording overflow fails closed atomically; backward_accumulate overflow preserves prior adjoints.
	mut t_ov := new_tape(strict_tape_config(16)!)!
	defer {
		t_ov.destroy()
	}
	a0 := t_ov.param(1e200)!
	if _ := t_ov.scale(a0, 1e200) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert t_ov.len() == 1
	t_ov.reset()
	b0 := t_ov.param(1.0)!
	b1 := t_ov.scale(b0, 1e308)!
	t_ov.backward(b1)!
	assert approx(t_ov.grad(b0) or { 0.0 }, 1e308, 1e295)
	if _ := t_ov.backward_accumulate(b1, 2.0) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	// Previous adjoint preserved atomically!
	assert approx(t_ov.grad(b0) or { 0.0 }, 1e308, 1e295)
}

fn concurrent_tape_worker(seed int) u64 {
	cfg := TapeConfig{
		max_nodes:  4
		nan_policy: .reject
	}
	mut first_id := u64(0)
	for i in 0 .. 64 {
		mut tape := new_tape(cfg) or {
			errors.destroy_error(err)
			return 0
		}
		defer {
			tape.destroy()
		}
		x := f64(seed + i)
		p := tape.param(x) or {
			errors.destroy_error(err)
			return 0
		}
		loss := tape.square(p) or {
			errors.destroy_error(err)
			return 0
		}
		tape.backward(loss) or {
			errors.destroy_error(err)
			return 0
		}
		if (tape.grad(p) or { return 0 }) != 2.0 * x {
			return 0
		}
		if i == 0 {
			first_id = p.tape_id
		}
	}
	return first_id
}

fn test_concurrent_independent_tapes() {
	worker_count := 4
	mut workers := []thread u64{cap: worker_count}
	for i in 0 .. worker_count {
		workers << spawn concurrent_tape_worker(i + 1)
	}
	ids := workers.wait()
	defer {
		unsafe {
			ids.free()
			workers.free()
		}
	}
	assert ids.len == worker_count
	for i, id in ids {
		assert id != 0
		for j in 0 .. i {
			assert id != ids[j]
		}
	}
}

fn test_gradient_check_derivative_and_gradient() ! {
	cfg := strict_gradient_check_config(1e-6, 1e-6, 1e-6)!
	x0 := 1.25
	exact_d := 3.0 * x0 * x0 - 2.0 - math.sin(x0)
	rep_d := check_derivative(scalar_cubic_primal, x0, exact_d, unsafe { nil }, cfg)!
	assert rep_d.passed && rep_d.checked_count == 1 && rep_d.worst_index == 0

	cfg_fwd := GradientCheckConfig{
		method:     .forward
		step:       1e-7
		abs_tol:    1e-4
		rel_tol:    1e-4
		nan_policy: .reject
	}
	rep_fwd := check_derivative(scalar_cubic_primal, x0, exact_d, unsafe { nil }, cfg_fwd)!
	assert rep_fwd.passed

	// Step underflow fails closed with err_invalid_policy.
	if _ := check_derivative(scalar_cubic_primal, 1e30, 0.0, unsafe { nil }, cfg) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}

	// check_gradient pass & perturbed worst_index.
	xv := [1.0, -2.0, 0.5]
	mut grad_exact := []f64{len: 3}
	defer {
		unsafe {
			xv.free()
			grad_exact.free()
		}
	}
	_ = gradient_forward_into(vec_poly_dual, xv, mut grad_exact, unsafe { nil }, .reject)!
	rep_ok := check_gradient(vec_poly_primal, xv, grad_exact, unsafe { nil }, cfg)!
	assert rep_ok.passed && rep_ok.checked_count == 3

	mut grad_bad := [grad_exact[0], grad_exact[1] + 0.5, grad_exact[2]]
	defer {
		unsafe { grad_bad.free() }
	}
	rep_bad := check_gradient(vec_poly_primal, xv, grad_bad, unsafe { nil }, cfg)!
	assert !rep_bad.passed && rep_bad.worst_index == 1 && rep_bad.checked_count == 3

	if _ := check_gradient(failing_primal_cb, xv, grad_exact, unsafe { nil }, cfg) {
		assert false
	} else {
		assert errors.code_of(err) == err_callback_failed
		errors.destroy_error(err)
	}
	if _ := check_gradient(unsafe { nil }, xv, grad_exact, unsafe { nil }, cfg) {
		assert false
	} else {
		assert errors.code_of(err) == err_nil_callback
		errors.destroy_error(err)
	}
	short_g := [1.0]
	defer {
		unsafe { short_g.free() }
	}
	if _ := check_gradient(vec_poly_primal, xv, short_g, unsafe { nil }, cfg) {
		assert false
	} else {
		assert errors.code_of(err) == err_length_mismatch
		errors.destroy_error(err)
	}
}

fn quarter_x_primal(x f64, _ voidptr) !f64 {
	return x / 4.0
}

fn neg_huge_x_primal(x f64, _ voidptr) !f64 {
	return -1.6e308 * x
}

fn zero_vec_primal(_ []f64, _ voidptr) !f64 {
	return 0.0
}

fn test_autodiff_numerical_edge_regressions() ! {
	// 1. GradientCheck rejects central span overflow (step=1e308 at x=0) and Inf<=Inf false pass.
	cfg_span := GradientCheckConfig{
		method:     .central
		step:       1e308
		abs_tol:    1e-12
		rel_tol:    0.0
		nan_policy: .reject
	}
	if _ := check_derivative(quarter_x_primal, 0.0, 0.0, unsafe { nil }, cfg_span) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	cfg_huge := GradientCheckConfig{
		method:     .central
		step:       0.25
		abs_tol:    0.0
		rel_tol:    1.2
		nan_policy: .reject
	}
	rep_huge := check_derivative(neg_huge_x_primal, 0.0, 1.6e308, unsafe { nil }, cfg_huge)!
	assert !rep_huge.passed && approx(rep_huge.max_rel_error, 2.0, 1e-12)

	// Under .propagate, analytic = +Inf never passes via Inf <= Inf.
	cfg_prop := GradientCheckConfig{
		method:     .central
		step:       1e-6
		abs_tol:    1e-6
		rel_tol:    1e-6
		nan_policy: .propagate
	}
	rep_inf := check_derivative(quarter_x_primal, 1.0, math.inf(1), unsafe { nil }, cfg_prop)!
	assert !rep_inf.passed

	// worst_index ranks extreme failures [1e305, 1e308] without ratio overflow -> index 1.
	zx := [0.0, 0.0]
	zg := [1e305, 1e308]
	defer {
		unsafe {
			zx.free()
			zg.free()
		}
	}
	cfg_wi := GradientCheckConfig{
		method:     .central
		step:       1e-6
		abs_tol:    1e-10
		rel_tol:    0.0
		nan_policy: .reject
	}
	rep_wi := check_gradient(zero_vec_primal, zx, zg, unsafe { nil }, cfg_wi)!
	assert !rep_wi.passed && rep_wi.worst_index == 1

	// 2. pow(1e-200, 2), sigmoid'(40), and tanh'(20) avoid underflow/cancellation in both modes.
	d_pow := dual_var(1e-200).pow(dual_const(2.0))!
	assert approx(d_pow.deriv, 2e-200, 1e-212)
	d_sig := dual_var(40.0).sigmoid()
	assert d_sig.deriv > 0.0 && approx(d_sig.deriv, math.exp(-40.0), 1e-28)
	d_th := dual_var(20.0).tanh()
	assert d_th.deriv > 0.0 && approx(d_th.deriv, 4.0 * math.exp(-40.0), 1e-27)

	mut t := new_tape(strict_tape_config(32)!)!
	defer {
		t.destroy()
	}
	vp := t.param(1e-200)!
	ve := t.constant(2.0)!
	vpow := t.pow(vp, ve)!
	t.backward(vpow)!
	assert approx(t.grad(vp) or { 0.0 }, 2e-200, 1e-212)

	t.reset()
	vs := t.param(40.0)!
	ys := t.sigmoid(vs)!
	t.backward(ys)!
	assert approx(t.grad(vs) or { 0.0 }, math.exp(-40.0), 1e-28)

	t.reset()
	vt := t.param(20.0)!
	yt := t.tanh(vt)!
	t.backward(yt)!
	assert approx(t.grad(vt) or { 0.0 }, 4.0 * math.exp(-40.0), 1e-27)

	// 3. Disconnected +Inf node under .propagate does NOT poison reverse sweep of square(x).
	mut tp := new_tape(TapeConfig{
		max_nodes:  16
		nan_policy: .propagate
	})!
	defer {
		tp.destroy()
	}
	px := tp.param(1.0)!
	_ = tp.scale(px, math.inf(1))!
	py := tp.square(px)!
	tp.backward(py)!
	assert approx(tp.grad(px) or { math.nan() }, 2.0, 1e-12)

	// 4. backward_accumulate preserves earlier accumulation across subsequent node appends.
	t.reset()
	w := t.param(3.0)!
	l1 := t.square(w)!
	t.backward_accumulate(l1, 1.0)!
	l2 := t.scale(w, 5.0)!
	assert !t.has_gradients()
	t.backward_accumulate(l2, 1.0)!
	assert approx(t.grad(w) or { 0.0 }, 11.0, 1e-12)
}

fn test_hardening_pow_subnormal_base_zero_and_tiny_exponent() ! {
	// 1. Subnormal base x = 1e-315 with exponent 0.0: v = 1.0, v / x overflows to +Inf,
	//    so d/dx must be exact 0.0 (not 0.0 * +Inf = NaN) and d/dy must be ln(1e-315).
	d_z0 := dual_var(1e-315).pow(dual_const(0.0))!
	assert d_z0.val == 1.0 && d_z0.deriv == 0.0
	d_z1 := dual_const(1e-315).pow(dual_var(0.0))!
	assert d_z1.val == 1.0 && approx(d_z1.deriv, math.log(1e-315), 1e-10)

	// 2. Subnormal base x = 1e-315 with tiny exponent p = 1e-10: v ~ 1.0, v / x = +Inf,
	//    but true derivative (p * v) / x ~ 1e305 is finite in both pow and pow_const.
	d_t0 := dual_var(1e-315).pow(dual_const(1e-10))!
	assert d_t0.is_finite() && d_t0.deriv > 9e304 && d_t0.deriv < 1.1e305
	d_tc := dual_var(1e-315).pow_const(1e-10)!
	assert d_tc.is_finite() && d_tc.deriv > 9e304 && d_tc.deriv < 1.1e305

	// 3. Inactive huge tangent term in Dual.pow(dual_var(1e308), dual_const(1.0)) must not
	//    produce 1 + (+Inf) * 0 = NaN; subnormal v = 2^-1074 must not distort 2 * x;
	//    and representable underflowed derivative at x = 2, p = -1075 must not collapse to 0.
	d_huge1 := dual_var(1e308).pow(dual_const(1.0))!
	assert d_huge1.val == 1e308 && d_huge1.deriv == 1.0

	x_subsq := math.ldexp(0.75, -537)
	d_subsq := dual_var(x_subsq).pow(dual_const(2.0))!
	assert math.abs(d_subsq.deriv - 2.0 * x_subsq) <= 1e-174
	d_subsq_c := dual_var(x_subsq).pow_const(2.0)!
	assert math.abs(d_subsq_c.deriv - 2.0 * x_subsq) <= 1e-174

	d_negp := dual_var(2.0).pow(dual_const(-1075.0))!
	expected_negp := -math.ldexp(1075.0, -1076)
	assert math.is_finite(d_negp.deriv) && math.abs(d_negp.deriv - expected_negp) <= 1e-322
	d_negp_c := dual_var(2.0).pow_const(-1075.0)!
	assert math.is_finite(d_negp_c.deriv) && math.abs(d_negp_c.deriv - expected_negp) <= 1e-322

	// Negative base with |p| >= 2^53 (where p - 1 == p in f64) and subnormal v must preserve exact parity sign;
	// non-zero subnormal pow(x, p-1) must not amplify quantization error; normal v with underflowing v/x must
	// still preserve representable (p*v)/x.
	x_par1 := -(1.0 + math.ldexp(180.0, -52))
	p_par1 := -math.ldexp(1.0, 54)
	d_par1 := dual_var(x_par1).pow_const(p_par1)!
	assert math.is_finite(d_par1.deriv) && d_par1.deriv > 0.0

	x_par2 := -(1.0 - 1.11e-16)
	d_par2 := dual_var(x_par2).pow_const(6.7e18)!
	assert math.is_finite(d_par2.deriv) && d_par2.deriv < 0.0

	d_subq := dual_var(2.0).pow_const(-1073.9)!
	expected_subq := -math.exp(math.log(1073.9) - 1074.9 * math.log(2.0))
	assert math.is_finite(d_subq.deriv) && math.abs(d_subq.deriv - expected_subq) <= 1e-322

	x_normv := math.ldexp(1.4, 358)
	d_normv := dual_var(x_normv).pow_const(-2.0)!
	assert d_normv.deriv == -math.ldexp(1.0, -1074)

	// 4. Reverse-mode Tape.pow and Tape.pow_const under strict .reject match Dual exactly.
	mut t := new_tape(strict_tape_config(32)!)!
	defer {
		t.destroy()
	}
	bx := t.param(1e-315)!
	ey := t.param(0.0)!
	p0 := t.pow(bx, ey)!
	t.backward(p0)!
	assert t.value(p0)! == 1.0
	assert (t.grad(bx) or { math.nan() }) == 0.0
	assert approx(t.grad(ey) or { math.nan() }, math.log(1e-315), 1e-10)

	t.reset()
	bx2 := t.param(1e-315)!
	ey2 := t.constant(1e-10)!
	p1 := t.pow(bx2, ey2)!
	t.backward(p1)!
	g1 := t.grad(bx2) or { math.nan() }
	assert math.is_finite(g1) && g1 > 9e304 && g1 < 1.1e305

	t.reset()
	bx3 := t.param(1e-315)!
	p2 := t.pow_const(bx3, 1e-10)!
	t.backward(p2)!
	g2 := t.grad(bx3) or { math.nan() }
	assert math.is_finite(g2) && g2 > 9e304 && g2 < 1.1e305

	t.reset()
	bx4 := t.param(x_subsq)!
	p4 := t.pow_const(bx4, 2.0)!
	t.backward(p4)!
	g4 := t.grad(bx4) or { math.nan() }
	assert math.abs(g4 - 2.0 * x_subsq) <= 1e-174

	t.reset()
	bx5 := t.param(2.0)!
	p5 := t.pow_const(bx5, -1075.0)!
	t.backward(p5)!
	g5 := t.grad(bx5) or { math.nan() }
	assert math.is_finite(g5) && math.abs(g5 - expected_negp) <= 1e-322

	t.reset()
	bx6 := t.param(x_par1)!
	p6 := t.pow_const(bx6, p_par1)!
	t.backward(p6)!
	g6 := t.grad(bx6) or { math.nan() }
	assert math.is_finite(g6) && g6 > 0.0
}
