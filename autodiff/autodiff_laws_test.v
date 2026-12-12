module autodiff

import base.errors
import math
import tensor

struct Lcg {
mut:
	state u64
}

fn (mut r Lcg) next_f64(lo f64, hi f64) f64 {
	r.state = r.state * 6364136223846793005 + 1442695040888963407
	u := f64((r.state >> 11) & u64(0x1fffffffffffff)) / f64(u64(1) << 53)
	return lo + (hi - lo) * u
}

fn law_composite_dual(xs []Dual, _ voidptr) !Dual {
	// f(x, y) = sin(x*y) + exp(x - 0.5*y) + ln(x^2 + y^2 + 1) / sqrt(x^2 + 2)
	//           + tanh(x + y) - sigmoid(x - y) + (x^2 + 1)^(0.5*y + 1)
	x := xs[0]
	y := xs[1]
	t1 := x.mul(y).sin()
	t2 := x.sub(y.scale(0.5)).exp()
	x2 := x.square()
	y2 := y.square()
	t3_num := x2.add(y2).add_const(1.0).ln()!
	t3_den := x2.add_const(2.0).sqrt()!
	t3 := t3_num.div(t3_den)!
	t4 := x.add(y).tanh()
	t5 := x.sub(y).sigmoid()
	t6 := x2.add_const(1.0).pow(y.scale(0.5).add_const(1.0))!
	return t1.add(t2).add(t3).add(t4).sub(t5).add(t6)
}

fn law_composite_primal(xs []f64, _ voidptr) !f64 {
	x := xs[0]
	y := xs[1]
	t1 := math.sin(x * y)
	t2 := math.exp(x - 0.5 * y)
	t3 := math.log(x * x + y * y + 1.0) / math.sqrt(x * x + 2.0)
	t4 := math.tanh(x + y)
	t5 := 1.0 / (1.0 + math.exp(-(x - y)))
	t6 := math.pow(x * x + 1.0, 0.5 * y + 1.0)
	return t1 + t2 + t3 + t4 - t5 + t6
}

fn record_law_composite(mut t Tape, x Var, y Var) !Var {
	t1 := t.sin(t.mul(x, y)!)!
	t2 := t.exp(t.sub(x, t.scale(y, 0.5)!)!)!
	x2 := t.square(x)!
	y2 := t.square(y)!
	t3_num := t.ln(t.add_const(t.add(x2, y2)!, 1.0)!)!
	t3_den := t.sqrt(t.add_const(x2, 2.0)!)!
	t3 := t.div(t3_num, t3_den)!
	t4 := t.tanh(t.add(x, y)!)!
	t5 := t.sigmoid(t.sub(x, y)!)!
	t6 := t.pow(t.add_const(x2, 1.0)!, t.add_const(t.scale(y, 0.5)!, 1.0)!)!
	s1 := t.add(t1, t2)!
	s2 := t.add(s1, t3)!
	s3 := t.add(s2, t4)!
	s4 := t.sub(s3, t5)!
	return t.add(s4, t6)
}

fn test_law_forward_reverse_and_central_diff_agreement() ! {
	mut rng := Lcg{
		state: 0x0000_0000_07ad_0001
	}
	mut t := new_tape(strict_tape_config(128)!)!
	defer {
		t.destroy()
	}
	check_cfg := strict_gradient_check_config(1e-6, 1e-6, 1e-6)!
	mut pt := [0.0, 0.0]
	mut g_fwd := [0.0, 0.0]
	mut g_rev := [0.0, 0.0]
	mut xv := []Var{len: 2}
	defer {
		unsafe {
			pt.free()
			g_fwd.free()
			g_rev.free()
			xv.free()
		}
	}

	for _ in 0 .. 16 {
		pt[0] = rng.next_f64(-1.8, 1.8)
		pt[1] = rng.next_f64(-1.8, 1.8)
		f_fwd := gradient_forward_into(law_composite_dual, pt, mut g_fwd, unsafe { nil },
			.reject)!

		t.reset()
		_ = t.params_from_slice_into(pt, mut xv)!
		loss := record_law_composite(mut t, xv[0], xv[1])!
		f_rev := t.value(loss)!
		t.backward(loss)!
		_ = t.copy_grads_into(mut g_rev, xv)!

		assert math.abs(f_fwd - f_rev) <= 1e-12 * (1.0 + math.abs(f_fwd))
		for k := 0; k < 2; k++ {
			tol := 1e-11 * (1.0 + math.abs(g_fwd[k]))
			assert math.abs(g_fwd[k] - g_rev[k]) <= tol
		}
		rep := check_gradient(law_composite_primal, pt, g_rev, unsafe { nil }, check_cfg)!
		assert rep.passed && rep.checked_count == 2
	}
}

fn test_law_chain_product_and_accumulation_linearity() ! {
	mut rng := Lcg{
		state: 0x0000_0000_07ad_0002
	}
	mut t := new_tape(strict_tape_config(64)!)!
	defer {
		t.destroy()
	}
	for _ in 0 .. 12 {
		xv := rng.next_f64(0.3, 2.5)
		s1 := rng.next_f64(-3.0, 3.0)
		s2 := rng.next_f64(-3.0, 3.0)

		// u(x) = cos(x) + x^2, v(x) = exp(0.4*x), y(x) = u(x) * v(x)
		t.reset()
		x := t.param(xv)!
		u := t.add(t.cos(x)!, t.square(x)!)!
		v := t.exp(t.scale(x, 0.4)!)!
		y := t.mul(u, v)!
		// Product rule reference: u'*v + u*v'
		u_val := math.cos(xv) + xv * xv
		du := -math.sin(xv) + 2.0 * xv
		v_val := math.exp(0.4 * xv)
		dv := 0.4 * v_val
		exact := du * v_val + u_val * dv

		t.backward_accumulate(y, s1)!
		g1 := t.grad(x) or { return error('missing g1') }
		assert math.abs(g1 - s1 * exact) <= 1e-11 * (1.0 + math.abs(s1 * exact))

		// Second accumulate must add s2*exact without double-counting prior intermediates.
		t.backward_accumulate(y, s2)!
		g2 := t.grad(x) or { return error('missing g2') }
		expected := (s1 + s2) * exact
		assert math.abs(g2 - expected) <= 1e-11 * (1.0 + math.abs(expected))
	}
}

fn test_law_matvec_transpose_adjoint_and_capacity_atomicity() ! {
	mut rng := Lcg{
		state: 0x0000_0000_07ad_0003
	}
	orders := [tensor.MemoryOrder.row_major, tensor.MemoryOrder.col_major]
	defer {
		unsafe { orders.free() }
	}
	rows := 4
	cols := 3
	mut a_data := []f64{len: rows * cols}
	mut x_data := []f64{len: cols}
	mut w_data := []f64{len: rows}
	mut xv := []Var{len: cols}
	mut yv := []Var{len: rows}
	mut wv := []Var{len: rows}
	mut g_out := []f64{len: cols}
	mut txv := []Var{len: cols}
	mut tyv := []Var{len: rows}
	defer {
		unsafe {
			a_data.free()
			x_data.free()
			w_data.free()
			xv.free()
			yv.free()
			wv.free()
			g_out.free()
			txv.free()
			tyv.free()
		}
	}
	a_shape := tensor.shape_2d(rows, cols)!
	mut t := new_tape(strict_tape_config(128)!)!
	defer {
		t.destroy()
	}

	for ord in orders {
		for i := 0; i < a_data.len; i++ {
			a_data[i] = rng.next_f64(-2.0, 2.0)
		}
		for j := 0; j < cols; j++ {
			x_data[j] = rng.next_f64(-2.0, 2.0)
		}
		for r := 0; r < rows; r++ {
			w_data[r] = rng.next_f64(-2.0, 2.0)
			tyv[r] = Var{}
		}
		mut a_ten := tensor.from_slice[f64](a_data, a_shape, ord)!
		t.reset()
		_ = t.params_from_slice_into(x_data, mut xv)!
		_ = t.params_from_slice_into(w_data, mut wv)!
		t.matvec_into(a_ten.as_view()!, xv, mut yv)!
		loss := t.dot(wv, yv)!
		t.backward(loss)!
		_ = t.copy_grads_into(mut g_out, xv)!

		// Independent oracle: grad_x (w^T A x) = A^T w
		for c := 0; c < cols; c++ {
			mut expected := 0.0
			for r := 0; r < rows; r++ {
				expected += a_data[r * cols + c] * w_data[r]
			}
			assert math.abs(g_out[c] - expected) <= 1e-11 * (1.0 + math.abs(expected))
		}

		// Capacity atomicity: tape with exact nodes for x plus 1 less than matvec fails without mutating dst or len.
		per_row := 2 * cols - 1
		tight_cap := cols + rows * per_row - 1
		mut tight := new_tape(strict_tape_config(tight_cap)!)!
		_ = tight.params_from_slice_into(x_data, mut txv) or {
			tight.destroy()
			a_ten.destroy()
			return err
		}
		before_len := tight.len()
		if _ := tight.matvec_into(a_ten.as_view()!, txv, mut tyv) {
			tight.destroy()
			a_ten.destroy()
			assert false
		} else {
			assert errors.code_of(err) == err_limit_exceeded
			errors.destroy_error(err)
		}
		assert tight.len() == before_len
		for r := 0; r < rows; r++ {
			assert !tyv[r].is_valid()
		}
		tight.destroy()
		a_ten.destroy()
	}
}
