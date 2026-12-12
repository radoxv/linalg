module linalg

import base.errors
import base.resources
import math

fn approx_eq(a f64, b f64, tol f64) bool {
	return math.abs(a - b) <= tol
}

fn test_linalg_policies_and_constructors() {
	assert version == '0.1.0'
	strict := strict_factor_config()
	strict.validate() or {
		errors.destroy_error(err)
		assert false
	}
	if _ := (FactorConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := (GemmConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := new_factor_config(.strict, .reject, -1e-3, 0.0) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := strict_gemm_config(0) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}

	mut budget := resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(1024)
			hard: resources.finite_limit(1024)
		}
		max_active_leases: 8
	}) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		budget.destroy()
	}
	mut z := new_matrix_zeros_with_budget(2, 2, .row_major, mut budget) or {
		errors.destroy_error(err)
		assert false
		return
	}
	z.destroy()
	if _ := new_matrix_zeros_with_budget(100, 100, .row_major, mut budget) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	budget.close()
	if _ := new_matrix_zeros_with_budget(0, 0, .row_major, mut budget) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
}

fn test_blas_dot_and_norms() {
	ca := [1e8, 1.0, -1e8]
	cb := [1e8, 1.0, 1e8]
	defer {
		unsafe {
			ca.free()
			cb.free()
		}
	}
	mut ta := new_vector(ca) or {
		errors.destroy_error(err)
		assert false
		return
	}
	mut tb := new_vector(cb) or {
		errors.destroy_error(err)
		ta.destroy()
		assert false
		return
	}
	defer {
		ta.destroy()
		tb.destroy()
	}
	dc := dot_compensated(ta.as_view() or { panic(err) }, tb.as_view() or { panic(err) },
		.reject) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert approx_eq(dc, 1.0, 1e-12)

	v_data := [3.0, -4.0]
	defer {
		unsafe { v_data.free() }
	}
	mut tv := new_vector(v_data) or { panic(err) }
	defer {
		tv.destroy()
	}
	vv := tv.as_view() or { panic(err) }
	assert approx_eq(vector_norm(vv, .l1, .reject) or { panic(err) }, 7.0, 1e-12)
	assert approx_eq(vector_norm(vv, .l2, .reject) or { panic(err) }, 5.0, 1e-12)
	assert approx_eq(vector_norm(vv, .linf, .reject) or { panic(err) }, 4.0, 1e-12)
	if _ := vector_norm(vv, .frobenius, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}

	big_data := [1e200, 1e200]
	defer {
		unsafe { big_data.free() }
	}
	mut tbig := new_vector(big_data) or { panic(err) }
	defer {
		tbig.destroy()
	}
	bn := vector_norm(tbig.as_view() or { panic(err) }, .l2, .reject) or { panic(err) }
	assert math.is_finite(bn)
	assert approx_eq(bn / 1e200, math.sqrt(2.0), 1e-12)

	m_data := [1.0, -2.0, -3.0, 4.0]
	defer {
		unsafe { m_data.free() }
	}
	mut tm := new_matrix(2, 2, m_data, .row_major) or { panic(err) }
	defer {
		tm.destroy()
	}
	mv := tm.as_view() or { panic(err) }
	assert approx_eq(matrix_norm(mv, .l1, .reject) or { panic(err) }, 6.0, 1e-12)
	assert approx_eq(matrix_norm(mv, .linf, .reject) or { panic(err) }, 7.0, 1e-12)
	assert approx_eq(matrix_norm(mv, .frobenius, .reject) or { panic(err) }, math.sqrt(30.0), 1e-12)
	if _ := matrix_norm(mv, .l2, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
}

fn test_blas_gemv_gemm_trsv_and_atomicity() {
	a_data := [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
	x_data := [1.0, -1.0, 2.0]
	y_init := [math.nan(), math.nan()]
	defer {
		unsafe {
			a_data.free()
			x_data.free()
			y_init.free()
		}
	}
	mut ta := new_matrix(2, 3, a_data, .row_major) or { panic(err) }
	mut tx := new_vector(x_data) or { panic(err) }
	mut ty := new_vector(y_init) or { panic(err) }
	defer {
		ta.destroy()
		tx.destroy()
		ty.destroy()
	}
	mut ty_mut := ty.as_mut_view() or { panic(err) }
	// beta == 0.0 must ignore existing NaNs in dst.
	gemv_into(ta.as_view() or { panic(err) }, tx.as_view() or { panic(err) }, mut ty_mut,
		.no_trans, 2.0, 0.0, .strict, .reject) or {
		errors.destroy_error(err)
		assert false
	}
	assert approx_eq(ty.at_1d(0) or { panic(err) }, 10.0, 1e-12)
	assert approx_eq(ty.at_1d(1) or { panic(err) }, 22.0, 1e-12)

	// Overlapping dst must fail with err_overlap_denied.
	mut b_data := [1.0, 2.0, 3.0, 4.0]
	defer {
		unsafe { b_data.free() }
	}
	mut tb := new_matrix(2, 2, b_data, .row_major) or { panic(err) }
	defer {
		tb.destroy()
	}
	mut tb_mut := tb.as_mut_view() or { panic(err) }
	cfg_gemm := strict_gemm_config(2) or { panic(err) }
	if _ := gemm_into(tb.as_view() or { panic(err) }, tb.as_view() or { panic(err) }, mut
		tb_mut, cfg_gemm)
	{
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}

	// NaN rejection must leave dst bit-exact unchanged.
	nan_mat := [1.0, math.nan(), 3.0, 4.0]
	sentinel := [9.0, 9.0, 9.0, 9.0]
	defer {
		unsafe {
			nan_mat.free()
			sentinel.free()
		}
	}
	mut tnan := new_matrix(2, 2, nan_mat, .row_major) or { panic(err) }
	mut tdst := new_matrix(2, 2, sentinel, .row_major) or { panic(err) }
	defer {
		tnan.destroy()
		tdst.destroy()
	}
	mut tdst_mut := tdst.as_mut_view() or { panic(err) }
	if _ := gemm_into(tnan.as_view() or { panic(err) }, tb.as_view() or { panic(err) }, mut
		tdst_mut, cfg_gemm)
	{
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	for i := i64(0); i < 2; i++ {
		for j := i64(0); j < 2; j++ {
			assert math.f64_bits(tdst.at_2d(i, j) or { panic(err) }) == math.f64_bits(9.0)
		}
	}

	// Unit diagonal trsv ignores stored diagonal (even 0.0 or NaN? wait: matrix_norm checks finiteness, so 0.0 on diag is finite and ignored).
	u_data := [0.0, 2.0, 0.0, 0.0]
	rhs_data := [5.0, 3.0]
	dst_trsv := [7.0, 7.0]
	defer {
		unsafe {
			u_data.free()
			rhs_data.free()
			dst_trsv.free()
		}
	}
	mut tu := new_matrix(2, 2, u_data, .row_major) or { panic(err) }
	mut trhs := new_vector(rhs_data) or { panic(err) }
	mut tdtr := new_vector(dst_trsv) or { panic(err) }
	defer {
		tu.destroy()
		trhs.destroy()
		tdtr.destroy()
	}
	mut tdtr_mut := tdtr.as_mut_view() or { panic(err) }
	fcfg := strict_factor_config()
	trsv_into(tu.as_view() or { panic(err) }, trhs.as_view() or { panic(err) }, mut tdtr_mut,
		.upper, .unit, .no_trans, fcfg) or {
		errors.destroy_error(err)
		assert false
	}
	assert approx_eq(tdtr.at_1d(0) or { panic(err) }, -1.0, 1e-12)
	assert approx_eq(tdtr.at_1d(1) or { panic(err) }, 3.0, 1e-12)
}

fn test_factorizations_and_solvers() {
	cfg := strict_factor_config()
	// LU with partial pivoting and multi-RHS solve
	lu_a_data := [0.0, 2.0, 2.0, 1.0]
	lu_b_data := [6.0, 7.0]
	defer {
		unsafe {
			lu_a_data.free()
			lu_b_data.free()
		}
	}
	mut ta := new_matrix(2, 2, lu_a_data, .row_major) or { panic(err) }
	mut tb := new_vector(lu_b_data) or { panic(err) }
	defer {
		ta.destroy()
		tb.destroy()
	}
	mut lf := lu(ta.as_view() or { panic(err) }, cfg) or { panic(err) }
	defer {
		lf.destroy()
	}
	assert lf.is_valid()
	assert lf.dim() == 2
	assert lf.pivot_sign() == -1
	assert approx_eq(lf.determinant() or { panic(err) }, -4.0, 1e-12)
	mut lx := lf.solve(tb.as_view() or { panic(err) }) or { panic(err) }
	defer {
		lx.destroy()
	}
	assert approx_eq(lx.at_1d(0) or { panic(err) }, 2.0, 1e-12)
	assert approx_eq(lx.at_1d(1) or { panic(err) }, 3.0, 1e-12)

	// Error path on LuFactor.solve must not leak
	bad_b := [1.0, 2.0, 3.0]
	defer {
		unsafe { bad_b.free() }
	}
	mut tbad := new_vector(bad_b) or { panic(err) }
	defer {
		tbad.destroy()
	}
	if mut _ := lf.solve(tbad.as_view() or { panic(err) }) {
		assert false
	} else {
		assert errors.code_of(err) == err_shape_mismatch
		errors.destroy_error(err)
	}

	// QR rank deficiency & least squares
	qr_rd := [1.0, 2.0, 2.0, 4.0, 3.0, 6.0]
	qr_b := [1.0, 2.0, 3.0]
	defer {
		unsafe {
			qr_rd.free()
			qr_b.free()
		}
	}
	mut tqr := new_matrix(3, 2, qr_rd, .row_major) or { panic(err) }
	mut tqrb := new_vector(qr_b) or { panic(err) }
	defer {
		tqr.destroy()
		tqrb.destroy()
	}
	mut qf := qr(tqr.as_view() or { panic(err) }, cfg) or { panic(err) }
	defer {
		qf.destroy()
	}
	assert qf.rank() == 1
	assert !qf.is_full_rank()
	if mut _ := qf.solve_least_squares(tqrb.as_view() or { panic(err) }) {
		assert false
	} else {
		assert errors.code_of(err) == err_rank_deficient
		errors.destroy_error(err)
	}

	// Cholesky SPD & solve_into
	spd_data := [4.0, 2.0, 2.0, 5.0]
	spd_b := [8.0, 12.0]
	dst_init := [0.0, 0.0]
	defer {
		unsafe {
			spd_data.free()
			spd_b.free()
			dst_init.free()
		}
	}
	mut tspd := new_matrix(2, 2, spd_data, .row_major) or { panic(err) }
	mut tspdb := new_vector(spd_b) or { panic(err) }
	mut tdst := new_vector(dst_init) or { panic(err) }
	defer {
		tspd.destroy()
		tspdb.destroy()
		tdst.destroy()
	}
	mut tdst_mut := tdst.as_mut_view() or { panic(err) }
	rep := solve_into(tspd.as_view() or { panic(err) }, tspdb.as_view() or { panic(err) }, mut
		tdst_mut, .cholesky, cfg) or { panic(err) }
	assert rep.method == .cholesky
	assert rep.rank == 2
	assert rep.residual_l2 < 1e-12
	assert approx_eq(tdst.at_1d(0) or { panic(err) }, 1.0, 1e-12)
	assert approx_eq(tdst.at_1d(1) or { panic(err) }, 2.0, 1e-12)

	// Zero-value & idempotent destroy checks
	mut z_lu := LuFactor{}
	if _ := z_lu.determinant() {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	z_lu.destroy()
	z_lu.destroy()
}

fn test_numerical_edge_regressions() ! {
	cfg := strict_factor_config()

	// 1. solve_into error atomicity when diagnostic norm overflows (dst stays bit-exact [7, 7]).
	i2_data := [1.0, 0.0, 0.0, 1.0]
	huge_b := [1.5e308, 1.5e308]
	init_dst := [7.0, 7.0]
	defer {
		unsafe {
			i2_data.free()
			huge_b.free()
			init_dst.free()
		}
	}
	mut ti2 := new_matrix(2, 2, i2_data, .row_major)!
	mut thb := new_vector(huge_b)!
	mut tdst := new_vector(init_dst)!
	defer {
		ti2.destroy()
		thb.destroy()
		tdst.destroy()
	}
	mut tdst_mv := tdst.as_mut_view()!
	if _ := solve_into(ti2.as_view()!, thb.as_view()!, mut tdst_mv, .lu, cfg) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert tdst.at_1d(0)! == 7.0 && tdst.at_1d(1)! == 7.0

	// 2. Strict QR on [[1e308]] yields finite orthonormal Q with |Q[0,0]| == 1.
	qr_huge_d := [1e308]
	defer {
		unsafe { qr_huge_d.free() }
	}
	mut tqrh := new_matrix(1, 1, qr_huge_d, .row_major)!
	mut tq_out := new_matrix_zeros(1, 1, .row_major)!
	defer {
		tqrh.destroy()
		tq_out.destroy()
	}
	mut qfh := qr(tqrh.as_view()!, cfg)!
	defer {
		qfh.destroy()
	}
	assert qfh.rank() == 1
	mut tq_mv := tq_out.as_mut_view()!
	qfh.copy_q_into(mut tq_mv)!
	assert math.is_finite(tq_out.at_2d(0, 0)!) && approx_eq(math.abs(tq_out.at_2d(0, 0)!), 1.0, 1e-12)

	// 3. Scaled rcond_l1 on [[1e-310]] == 1.0 (LU and Cholesky); LU det overflow rejected under .reject.
	tiny_d := [1e-310]
	big2_d := [1e200, 0.0, 0.0, 1e200]
	defer {
		unsafe {
			tiny_d.free()
			big2_d.free()
		}
	}
	mut ttiny := new_matrix(1, 1, tiny_d, .row_major)!
	mut tbig2 := new_matrix(2, 2, big2_d, .row_major)!
	defer {
		ttiny.destroy()
		tbig2.destroy()
	}
	mut lf_tiny := lu(ttiny.as_view()!, cfg)!
	mut cf_tiny := cholesky(ttiny.as_view()!, cfg)!
	mut lf_big := lu(tbig2.as_view()!, cfg)!
	defer {
		lf_tiny.destroy()
		cf_tiny.destroy()
		lf_big.destroy()
	}
	assert approx_eq(lf_tiny.rcond_l1()!, 1.0, 1e-12)
	assert approx_eq(cf_tiny.rcond_l1()!, 1.0, 1e-12)
	if _ := lf_big.determinant() {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}

	// 4. Scaled rel_residual when ||A||*||x|| + ||b|| overflows.
	a17_d := [17.0]
	b17_d := [1.0000000000000014e308]
	x17_d := [0.0]
	defer {
		unsafe {
			a17_d.free()
			b17_d.free()
			x17_d.free()
		}
	}
	mut ta17 := new_matrix(1, 1, a17_d, .row_major)!
	mut tb17 := new_vector(b17_d)!
	mut tx17 := new_vector(x17_d)!
	defer {
		ta17.destroy()
		tb17.destroy()
		tx17.destroy()
	}
	mut tx17_mv := tx17.as_mut_view()!
	rep17 := solve_into(ta17.as_view()!, tb17.as_view()!, mut tx17_mv, .lu, cfg)!
	assert rep17.residual_l2 > 0.0 && rep17.rel_residual > 1e-17 && rep17.rel_residual < 1e-14

	// 5. Unit-diagonal TRSV ignores stored NaN diagonal; GEMM avoids premature alpha*A underflow.
	nan_diag := [math.nan()]
	b3 := [3.0]
	d1 := [0.0]
	a_u := [1e-200]
	b_u := [1e200]
	defer {
		unsafe {
			nan_diag.free()
			b3.free()
			d1.free()
			a_u.free()
			b_u.free()
		}
	}
	mut tnd := new_matrix(1, 1, nan_diag, .row_major)!
	mut tb3 := new_vector(b3)!
	mut td1 := new_vector(d1)!
	mut tau := new_matrix(1, 1, a_u, .row_major)!
	mut tbu := new_matrix(1, 1, b_u, .row_major)!
	mut tcu := new_matrix_zeros(1, 1, .row_major)!
	defer {
		tnd.destroy()
		tb3.destroy()
		td1.destroy()
		tau.destroy()
		tbu.destroy()
		tcu.destroy()
	}
	mut td1_mv := td1.as_mut_view()!
	trsv_into(tnd.as_view()!, tb3.as_view()!, mut td1_mv, .lower, .unit, .no_trans, cfg)!
	assert td1.at_1d(0)! == 3.0
	mut tcu_mv := tcu.as_mut_view()!
	gemm_into(tau.as_view()!, tbu.as_view()!, mut tcu_mv, GemmConfig{
		trans_a:    .no_trans
		trans_b:    .no_trans
		alpha:      1e-200
		beta:       0.0
		fp_mode:    .strict
		nan_policy: .reject
		block_size: 1
	})!
	assert approx_eq(tcu.at_2d(0, 0)!, 1e-200, 1e-212)
}
