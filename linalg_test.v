module linalg

import base.errors
import base.resources
import kernels
import math
import tensor

fn approx_eq(a f64, b f64, tol f64) bool {
	return math.abs(a - b) <= tol
}

fn test_linalg_policies_and_constructors() {
	assert version == '0.2.2'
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

fn test_gemm_packed_edge_cases_layouts_and_atomicity() ! {
	// 1. alpha == 0.0 with k > 0 still validates A and B finiteness under .reject and leaves dst atomic.
	a_nan := [1.0, math.nan(), 3.0, 4.0]
	b_ok := [1.0, 2.0, 3.0, 4.0]
	b_nan := [1.0, 2.0, math.inf(1), 4.0]
	c_guard := [9.0, -8.0, 7.0, -6.0]
	defer {
		unsafe {
			a_nan.free()
			b_ok.free()
			b_nan.free()
			c_guard.free()
		}
	}
	mut ta_nan := new_matrix(2, 2, a_nan, .row_major)!
	defer {
		ta_nan.destroy()
	}
	mut tb_ok := new_matrix(2, 2, b_ok, .row_major)!
	defer {
		tb_ok.destroy()
	}
	mut tb_nan := new_matrix(2, 2, b_nan, .row_major)!
	defer {
		tb_nan.destroy()
	}
	mut tc := new_matrix(2, 2, c_guard, .row_major)!
	defer {
		tc.destroy()
	}
	mut tc_mv := tc.as_mut_view()!
	cfg_a0 := GemmConfig{
		trans_a:    .no_trans
		trans_b:    .no_trans
		alpha:      0.0
		beta:       2.0
		fp_mode:    .strict
		nan_policy: .reject
		block_size: 4
	}
	if _ := gemm_into(ta_nan.as_view()!, tb_ok.as_view()!, mut tc_mv, cfg_a0) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert tc.at_2d(0, 0)! == 9.0 && tc.at_2d(1, 1)! == -6.0
	if _ := gemm_into(tb_ok.as_view()!, tb_nan.as_view()!, mut tc_mv, cfg_a0) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert tc.at_2d(0, 0)! == 9.0 && tc.at_2d(1, 1)! == -6.0

	// Valid alpha == 0.0 with beta == 2.0 scales dst cleanly.
	gemm_into(tb_ok.as_view()!, tb_ok.as_view()!, mut tc_mv, cfg_a0)!
	assert tc.at_2d(0, 0)! == 18.0 && tc.at_2d(0, 1)! == -16.0
	assert tc.at_2d(1, 0)! == 14.0 && tc.at_2d(1, 1)! == -12.0

	// 2. beta == -0.0 and beta == +0.0 must never read NaN/Inf from dst.
	c_nans := [math.nan(), math.inf(1), math.inf(-1), math.nan()]
	defer {
		unsafe { c_nans.free() }
	}
	mut tc_n := new_matrix(2, 2, c_nans, .col_major)!
	defer {
		tc_n.destroy()
	}
	mut tc_n_mv := tc_n.as_mut_view()!
	cfg_neg0 := GemmConfig{
		trans_a:    .no_trans
		trans_b:    .no_trans
		alpha:      1.0
		beta:       -0.0
		fp_mode:    .strict
		nan_policy: .reject
		block_size: 4
	}
	gemm_into(tb_ok.as_view()!, tb_ok.as_view()!, mut tc_n_mv, cfg_neg0)!
	assert tc_n.at_2d(0, 0)! == 7.0 && tc_n.at_2d(0, 1)! == 10.0
	assert tc_n.at_2d(1, 0)! == 15.0 && tc_n.at_2d(1, 1)! == 22.0

	// 3. NanPolicy.propagate with Inf on non-multiple 5x5 shape must not trigger 0*Inf=NaN from panel padding.
	mut a5_d := []f64{len: 25, init: 1.0}
	mut b5_d := []f64{len: 25, init: 1.0}
	defer {
		unsafe {
			a5_d.free()
			b5_d.free()
		}
	}
	a5_d[24] = math.inf(1)
	mut ta5 := new_matrix(5, 5, a5_d, .row_major)!
	defer {
		ta5.destroy()
	}
	mut tb5 := new_matrix(5, 5, b5_d, .row_major)!
	defer {
		tb5.destroy()
	}
	mut tc5 := new_matrix_zeros(5, 5, .row_major)!
	defer {
		tc5.destroy()
	}
	mut tc5_mv := tc5.as_mut_view()!
	fp_modes := [kernels.FpMode.strict, .approx]
	defer {
		unsafe { fp_modes.free() }
	}
	for fp in fp_modes {
		gemm_into(ta5.as_view()!, tb5.as_view()!, mut tc5_mv, GemmConfig{
			trans_a:    .no_trans
			trans_b:    .no_trans
			alpha:      1.0
			beta:       0.0
			fp_mode:    fp
			nan_policy: .propagate
			block_size: 4
		})!
		for i := 0; i < 4; i++ {
			for j := 0; j < 5; j++ {
				assert tc5.at_2d(i64(i), i64(j))! == 5.0
			}
		}
		for j := 0; j < 5; j++ {
			assert math.is_inf(tc5.at_2d(4, i64(j))!, 1)
		}
	}

	// 4. Non-contiguous strided views (step=2) with .trans and beta != 0 on non-C-contiguous dst.
	mut big_a := []f64{len: 100}
	defer {
		unsafe { big_a.free() }
	}
	mut big_b := []f64{len: 100}
	defer {
		unsafe { big_b.free() }
	}
	for idx := 0; idx < 100; idx++ {
		big_a[idx] = f64(idx % 11) - 5.0
		big_b[idx] = f64((idx * 3) % 13) - 6.0
	}
	mut tba := new_matrix(10, 10, big_a, .row_major)!
	defer {
		tba.destroy()
	}
	mut tbb := new_matrix(10, 10, big_b, .row_major)!
	defer {
		tbb.destroy()
	}
	mut tbc := new_matrix(10, 10, big_a, .row_major)!
	defer {
		tbc.destroy()
	}
	sa := tba.as_view()!.slice_axis(0, 0, 10, 2)!.slice_axis(1, 0, 10, 2)!
	sb := tbb.as_view()!.slice_axis(0, 0, 10, 2)!.slice_axis(1, 0, 10, 2)!
	mut sc0 := tbc.as_mut_view()!
	mut sc1 := sc0.slice_axis_mut(0, 0, 10, 2)!
	mut sc := sc1.slice_axis_mut(1, 0, 10, 2)!
	mut dense_a := sa.clone(.row_major)!
	defer {
		dense_a.destroy()
	}
	mut dense_b := sb.clone(.row_major)!
	defer {
		dense_b.destroy()
	}
	mut dense_c := sc.as_view()!.clone(.row_major)!
	defer {
		dense_c.destroy()
	}
	mut dense_c_mv := dense_c.as_mut_view()!
	cfg_str := GemmConfig{
		trans_a:    .trans
		trans_b:    .no_trans
		alpha:      1.5
		beta:       -0.25
		fp_mode:    .strict
		nan_policy: .reject
		block_size: 4
	}
	gemm_into(sa, sb, mut sc, cfg_str)!
	gemm_into(dense_a.as_view()!, dense_b.as_view()!, mut dense_c_mv, cfg_str)!
	for i := i64(0); i < 5; i++ {
		for j := i64(0); j < 5; j++ {
			assert math.f64_bits(sc.at_2d(i, j)!) == math.f64_bits(dense_c.at_2d(i, j)!)
		}
	}

	// 4b. Zero-dim GEMM (0x5x4, 4x0x5, 4x5x0) and broadcast view GEMM.
	mut z_05 := new_matrix_zeros(0, 5, .row_major)!
	defer {
		z_05.destroy()
	}
	mut z_54 := new_matrix_zeros(5, 4, .row_major)!
	defer {
		z_54.destroy()
	}
	mut z_04 := new_matrix_zeros(0, 4, .row_major)!
	defer {
		z_04.destroy()
	}
	mut z_04_mv := z_04.as_mut_view()!
	gemm_into(z_05.as_view()!, z_54.as_view()!, mut z_04_mv, strict_gemm_config(4)!)!
	mut z_40 := new_matrix_zeros(4, 0, .row_major)!
	defer {
		z_40.destroy()
	}
	mut z_45 := new_matrix_zeros(4, 5, .row_major)!
	defer {
		z_45.destroy()
	}
	mut z_45_mv := z_45.as_mut_view()!
	gemm_into(z_40.as_view()!, z_05.as_view()!, mut z_45_mv, strict_gemm_config(4)!)!
	assert z_45.at_2d(0, 0)! == 0.0
	bcast_src := [2.0]
	defer {
		unsafe { bcast_src.free() }
	}
	mut t_one := new_matrix(1, 1, bcast_src, .row_major)!
	defer {
		t_one.destroy()
	}
	bv_a := t_one.as_view()!.broadcast_to(tensor.shape_2d(3, 5)!)!
	bv_b := t_one.as_view()!.broadcast_to(tensor.shape_2d(5, 2)!)!
	mut bc_out := new_matrix_zeros(3, 2, .row_major)!
	defer {
		bc_out.destroy()
	}
	mut bc_mv := bc_out.as_mut_view()!
	gemm_into(bv_a, bv_b, mut bc_mv, strict_gemm_config(4)!)!
	for i := i64(0); i < 3; i++ {
		for j := i64(0); j < 2; j++ {
			assert bc_out.at_2d(i, j)! == 20.0
		}
	}

	// 4c. Frobenius matrix_norm is storage-order invariant (row_major vs col_major near max_f64).
	max_v := math.max_f64
	small_v := max_v * 1e-8
	frob_vals := [0.0, 0.0, 0.0, 0.0, max_v, small_v, small_v, small_v, small_v, 0.0]
	defer {
		unsafe { frob_vals.free() }
	}
	mut tf_r := new_matrix(2, 5, frob_vals, .row_major)!
	defer {
		tf_r.destroy()
	}
	mut tf_c := new_matrix(2, 5, frob_vals, .col_major)!
	defer {
		tf_c.destroy()
	}
	nr := matrix_norm(tf_r.as_view()!, .frobenius, .reject)!
	nc := matrix_norm(tf_c.as_view()!, .frobenius, .reject)!
	assert math.f64_bits(nr) == math.f64_bits(nc)

	// 5. Output overflow under .reject leaves dst untouched (error atomicity).
	huge_v := [1e200, 1e200, 1e200, 1e200]
	defer {
		unsafe { huge_v.free() }
	}
	mut th := new_matrix(2, 2, huge_v, .row_major)!
	defer {
		th.destroy()
	}
	mut tc_ov := new_matrix(2, 2, c_guard, .row_major)!
	defer {
		tc_ov.destroy()
	}
	mut tc_ov_mv := tc_ov.as_mut_view()!
	if _ := gemm_into(th.as_view()!, th.as_view()!, mut tc_ov_mv, strict_gemm_config(4)!) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert tc_ov.at_2d(0, 0)! == 9.0 && tc_ov.at_2d(1, 1)! == -6.0
}

fn test_cholesky_blocked_boundaries_symmetry_and_non_spd() ! {
	// Test blocked Cholesky (n = 40 > chol_block_size = 32):
	// 1. Symmetry averaging within symmetry_tol matches symmetrized 0.5*(A+A^T) and rejects above tol.
	n := 40
	mut a_data := []f64{len: n * n, init: 0.0}
	defer {
		unsafe { a_data.free() }
	}
	mut a_sym := []f64{len: n * n, init: 0.0}
	defer {
		unsafe { a_sym.free() }
	}
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			v := if i == j {
				f64(n) + 4.0
			} else {
				0.1 / f64(1 + if i > j { i - j } else { j - i })
			}
			a_data[i * n + j] = v
			a_sym[i * n + j] = v
		}
	}
	// Asymmetric perturbation whose average is shifted by +0.5e-8 (not cancelling!) within 1e-6 tol.
	a_data[35 * n + 3] += 2e-8
	a_data[3 * n + 35] -= 1e-8
	a_sym[35 * n + 3] = 0.5 * (a_data[35 * n + 3] + a_data[3 * n + 35])
	a_sym[3 * n + 35] = a_sym[35 * n + 3]
	mut ta := new_matrix(i64(n), i64(n), a_data, .row_major)!
	defer {
		ta.destroy()
	}
	mut ta_sym := new_matrix(i64(n), i64(n), a_sym, .row_major)!
	defer {
		ta_sym.destroy()
	}
	cfg_sym := new_factor_config(.strict, .reject, 1e-12, 1e-6)!
	mut cf := cholesky(ta.as_view()!, cfg_sym)!
	defer {
		cf.destroy()
	}
	mut cf_sym := cholesky(ta_sym.as_view()!, cfg_sym)!
	defer {
		cf_sym.destroy()
	}
	assert cf.is_valid() && cf.dim() == n
	mut tl1 := new_matrix_zeros(i64(n), i64(n), .row_major)!
	defer {
		tl1.destroy()
	}
	mut tl2 := new_matrix_zeros(i64(n), i64(n), .row_major)!
	defer {
		tl2.destroy()
	}
	mut tl1_mv := tl1.as_mut_view()!
	mut tl2_mv := tl2.as_mut_view()!
	cf.copy_l_into(mut tl1_mv)!
	cf_sym.copy_l_into(mut tl2_mv)!
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			assert math.f64_bits(tl1.at_2d(i64(i), i64(j))!) == math.f64_bits(tl2.at_2d(i64(i),
				i64(j))!)
		}
	}

	// Tighter symmetry_tol must reject the same matrix.
	cfg_tight := new_factor_config(.strict, .reject, 1e-12, 1e-12)!
	if _ := cholesky(ta.as_view()!, cfg_tight) {
		assert false
	} else {
		assert errors.code_of(err) == err_not_positive_definite
		errors.destroy_error(err)
	}

	// 2. Indefinite matrix whose leading 32x32 block is SPD but fails on pivot 35 (panel 2).
	a_data[35 * n + 3] = a_data[3 * n + 35]
	a_data[35 * n + 35] = -1.0
	mut ta_indef := new_matrix(i64(n), i64(n), a_data, .row_major)!
	defer {
		ta_indef.destroy()
	}
	if _ := cholesky(ta_indef.as_view()!, strict_factor_config()) {
		assert false
	} else {
		assert errors.code_of(err) == err_not_positive_definite
		errors.destroy_error(err)
	}

	// 2b. Borderline indefinite I_34 regression spanning panel boundary (exact Schur ~ -1.11e-18):
	//     exact sequential strict-FMA pivot recheck must reject under pivot_tol == 0.0.
	n34 := 34
	mut b34 := []f64{len: n34 * n34, init: 0.0}
	defer {
		unsafe { b34.free() }
	}
	for i := 0; i < n34; i++ {
		b34[i * n34 + i] = 1.0
	}
	b34[33 * n34 + 0] = 1.1
	b34[0 * n34 + 33] = 1.1
	b34[33 * n34 + 32] = 0.1
	b34[32 * n34 + 33] = 0.1
	b34[33 * n34 + 33] = 1.2200000000000002
	mut tb34 := new_matrix(i64(n34), i64(n34), b34, .row_major)!
	defer {
		tb34.destroy()
	}
	cfg_zero_piv := new_factor_config(.strict, .reject, 0.0, 1e-12)!
	if _ := cholesky(tb34.as_view()!, cfg_zero_piv) {
		assert false
	} else {
		assert errors.code_of(err) == err_not_positive_definite
		errors.destroy_error(err)
	}

	// 3. Exact piv_thresh equality boundary on panel 2 (diagonal matrix of size 40):
	//    ||A||_inf = 1.0, pivot_tol = 1e-6 -> piv_thresh = 1e-6.
	mut d_data := []f64{len: n * n, init: 0.0}
	defer {
		unsafe { d_data.free() }
	}
	for i := 0; i < n; i++ {
		d_data[i * n + i] = 1.0
	}
	cfg_piv := new_factor_config(.strict, .reject, 1e-6, 1e-12)!
	// Pivot strictly above piv_thresh succeeds.
	d_data[(n - 1) * n + (n - 1)] = 1.0001e-6
	mut td_ok := new_matrix(i64(n), i64(n), d_data, .row_major)!
	defer {
		td_ok.destroy()
	}
	mut cf_ok := cholesky(td_ok.as_view()!, cfg_piv)!
	cf_ok.destroy()
	// Pivot strictly EQUAL to piv_thresh fails closed (d <= piv_thresh).
	d_data[(n - 1) * n + (n - 1)] = 1e-6
	mut td_eq := new_matrix(i64(n), i64(n), d_data, .row_major)!
	defer {
		td_eq.destroy()
	}
	if _ := cholesky(td_eq.as_view()!, cfg_piv) {
		assert false
	} else {
		assert errors.code_of(err) == err_not_positive_definite
		errors.destroy_error(err)
	}

	// 4. Non-finite entry in trailing block fails closed under both .reject and .propagate.
	d_data[38 * n + 38] = math.nan()
	mut td_nan := new_matrix(i64(n), i64(n), d_data, .row_major)!
	defer {
		td_nan.destroy()
	}
	if _ := cholesky(td_nan.as_view()!, cfg_piv) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	cfg_prop := new_factor_config(.strict, .propagate, 1e-6, 1e-12)!
	if _ := cholesky(td_nan.as_view()!, cfg_prop) {
		assert false
	} else {
		assert errors.code_of(err) == err_not_positive_definite
		errors.destroy_error(err)
	}
	d_data[38 * n + 38] = math.inf(1)
	mut td_inf := new_matrix(i64(n), i64(n), d_data, .row_major)!
	defer {
		td_inf.destroy()
	}
	if _ := cholesky(td_inf.as_view()!, cfg_prop) {
		assert false
	} else {
		assert errors.code_of(err) == err_not_positive_definite
		errors.destroy_error(err)
	}
}

fn test_hardening_propagate_zero_tol_inf_norm_and_empty_gemm_nan() ! {
	cfg_zero_prop := new_factor_config(.strict, .propagate, 0.0, 0.0)!

	// 1. LU must reject singular all-finite matrix whose ||A||_inf overflows to +Inf when pivot_tol == 0.0.
	lu_sing_data := [1e308, 1e308, 0.0, 0.0]
	defer {
		unsafe { lu_sing_data.free() }
	}
	mut lu_sing := new_matrix(2, 2, lu_sing_data, .row_major)!
	defer {
		lu_sing.destroy()
	}
	if mut f_lu := lu(lu_sing.as_view()!, cfg_zero_prop) {
		f_lu.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_singular_matrix
		errors.destroy_error(err)
	}

	// 2. Cholesky must reject indefinite and asymmetric all-finite matrices when ||A||_inf == +Inf and tol == 0.0.
	chol_indef_data := [1e308, 0.5e308, 0.5e308, 0.5e308, 1e308, 0.5e308, 0.5e308, 0.5e308, -1.0]
	defer {
		unsafe { chol_indef_data.free() }
	}
	mut chol_indef := new_matrix(3, 3, chol_indef_data, .row_major)!
	defer {
		chol_indef.destroy()
	}
	if mut f_ci := cholesky(chol_indef.as_view()!, cfg_zero_prop) {
		f_ci.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_not_positive_definite
		errors.destroy_error(err)
	}

	chol_asym_data := [1e308, 1e308, 0.0, 1e308]
	defer {
		unsafe { chol_asym_data.free() }
	}
	mut chol_asym := new_matrix(2, 2, chol_asym_data, .row_major)!
	defer {
		chol_asym.destroy()
	}
	if mut f_ca := cholesky(chol_asym.as_view()!, cfg_zero_prop) {
		f_ca.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_not_positive_definite
		errors.destroy_error(err)
	}
	// Positive symmetry_tol under .propagate with norm_inf == +Inf must still reject asymmetric matrices,
	// accept exact huge SPD matrices even when sym_tol * norm_inf overflows, and reject asymmetric
	// matrices whose finite norm_inf yields overflowing sym_tol * norm_inf and |aij - aji|.
	cfg_pos_sym_prop := new_factor_config(.strict, .propagate, 0.0, 1e-12)!
	if mut f_ca2 := cholesky(chol_asym.as_view()!, cfg_pos_sym_prop) {
		f_ca2.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_not_positive_definite
		errors.destroy_error(err)
	}
	chol_huge_spd_data := [1.5e308, 5e307, 5e307, 1.5e308]
	defer {
		unsafe { chol_huge_spd_data.free() }
	}
	mut chol_huge_spd := new_matrix(2, 2, chol_huge_spd_data, .row_major)!
	defer {
		chol_huge_spd.destroy()
	}
	cfg_large_sym_prop := new_factor_config(.strict, .propagate, 0.0, 0.9)!
	mut f_hspd := cholesky(chol_huge_spd.as_view()!, cfg_large_sym_prop)!
	f_hspd.destroy()

	chol_ovf_asym_data := [1e307, 1.5e308, -1.5e308, 1e307]
	defer {
		unsafe { chol_ovf_asym_data.free() }
	}
	mut chol_ovf_asym := new_matrix(2, 2, chol_ovf_asym_data, .row_major)!
	defer {
		chol_ovf_asym.destroy()
	}
	cfg_sym_12 := new_factor_config(.strict, .reject, 1e-12, 1.2)!
	if mut f_oa := cholesky(chol_ovf_asym.as_view()!, cfg_sym_12) {
		f_oa.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_not_positive_definite
		errors.destroy_error(err)
	}
	// Tiny relative asymmetry at 1.5e308 scale must not be concealed by dividing operands before subtracting.
	chol_tight_asym_data := [1.5e308, 8.000000000000001e307, 8.000000000000002e307, 1.5e308]
	defer {
		unsafe { chol_tight_asym_data.free() }
	}
	mut chol_tight_asym := new_matrix(2, 2, chol_tight_asym_data, .row_major)!
	defer {
		chol_tight_asym.destroy()
	}
	cfg_tight_sym := new_factor_config(.strict, .propagate, 0.0, 1e-18)!
	if mut f_ta := cholesky(chol_tight_asym.as_view()!, cfg_tight_sym) {
		f_ta.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_not_positive_definite
		errors.destroy_error(err)
	}
	// Singular subnormal matrix [[2^-1074, 2^-1074], [2^-1074, 2^-1074]] must stay singular (never halved to 0).
	sub_min := math.ldexp(1.0, -1074)
	sub_sing_data := [sub_min, sub_min, sub_min, sub_min]
	defer {
		unsafe { sub_sing_data.free() }
	}
	mut sub_sing := new_matrix(2, 2, sub_sing_data, .row_major)!
	defer {
		sub_sing.destroy()
	}
	if mut f_sub := cholesky(sub_sing.as_view()!, strict_factor_config()) {
		f_sub.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_not_positive_definite
		errors.destroy_error(err)
	}

	// 3. TRSV must reject singular zero diagonal when ||T||_inf overflows to +Inf and pivot_tol == 0.0,
	//    and must retain finite row-norm lower bound when another row contains NaN under .propagate.
	b_data := [1.0, 1.0]
	dst_data := [7.0, 7.0]
	defer {
		unsafe {
			b_data.free()
			dst_data.free()
		}
	}
	mut bv := new_vector(b_data)!
	defer {
		bv.destroy()
	}
	mut dv := new_vector(dst_data)!
	defer {
		dv.destroy()
	}
	mut dv_mv := dv.as_mut_view()!
	if _ := trsv_into(lu_sing.as_view()!, bv.as_view()!, mut dv_mv, .upper, .non_unit,
		.no_trans, cfg_zero_prop)
	{
		assert false
	} else {
		assert errors.code_of(err) == err_singular_matrix
		errors.destroy_error(err)
	}
	assert dv.at_1d(0)! == 7.0 && dv.at_1d(1)! == 7.0

	trsv_nan_data := [1e-300, math.nan(), 0.0, 1.0]
	defer {
		unsafe { trsv_nan_data.free() }
	}
	mut trsv_nan := new_matrix(2, 2, trsv_nan_data, .row_major)!
	defer {
		trsv_nan.destroy()
	}
	cfg_piv_prop := new_factor_config(.strict, .propagate, 1e-12, 1e-12)!
	if _ := trsv_into(trsv_nan.as_view()!, bv.as_view()!, mut dv_mv, .upper, .non_unit,
		.no_trans, cfg_piv_prop)
	{
		assert false
	} else {
		assert errors.code_of(err) == err_singular_matrix
		errors.destroy_error(err)
	}
	assert dv.at_1d(0)! == 7.0 && dv.at_1d(1)! == 7.0

	// 4. QR must preserve finite full rank when ||A||_inf overflows to +Inf under .propagate with pivot_tol == 0.0,
	//    but must NOT count non-finite (+Inf) R diagonals toward rank or permit least-squares solve.
	qr_full_data := [1e308, 1e308, 1e308, -1e308]
	defer {
		unsafe { qr_full_data.free() }
	}
	mut qr_full := new_matrix(2, 2, qr_full_data, .row_major)!
	defer {
		qr_full.destroy()
	}
	mut qf := qr(qr_full.as_view()!, cfg_zero_prop)!
	defer {
		qf.destroy()
	}
	assert qf.rank() == 2

	qr_inf_col_data := [1e308, 1e308, 1e308, 1e308]
	defer {
		unsafe { qr_inf_col_data.free() }
	}
	mut qr_inf_col := new_matrix(4, 1, qr_inf_col_data, .row_major)!
	defer {
		qr_inf_col.destroy()
	}
	mut qf_inf := qr(qr_inf_col.as_view()!, cfg_zero_prop)!
	defer {
		qf_inf.destroy()
	}
	assert qf_inf.rank() == 0 && !qf_inf.is_full_rank()
	mut b4 := new_vector(qr_inf_col_data)!
	defer {
		b4.destroy()
	}
	if mut x_bad := qf_inf.solve_least_squares(b4.as_view()!) {
		x_bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_rank_deficient
		errors.destroy_error(err)
	}

	// 5. gemm_into under .reject must still validate non-empty A or B when m == 0 or n == 0.
	nan_mat_data := [1.0, math.nan(), 3.0, 4.0]
	defer {
		unsafe { nan_mat_data.free() }
	}
	mut nan_mat := new_matrix(2, 2, nan_mat_data, .row_major)!
	defer {
		nan_mat.destroy()
	}
	mut a02 := new_matrix_zeros(0, 2, .row_major)!
	defer {
		a02.destroy()
	}
	mut dst02 := new_matrix_zeros(0, 2, .row_major)!
	defer {
		dst02.destroy()
	}
	mut dst02_mv := dst02.as_mut_view()!
	gcfg := strict_gemm_config(4)!
	if _ := gemm_into(a02.as_view()!, nan_mat.as_view()!, mut dst02_mv, gcfg) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	mut b20 := new_matrix_zeros(2, 0, .row_major)!
	defer {
		b20.destroy()
	}
	mut dst20 := new_matrix_zeros(2, 0, .row_major)!
	defer {
		dst20.destroy()
	}
	mut dst20_mv := dst20.as_mut_view()!
	if _ := gemm_into(nan_mat.as_view()!, b20.as_view()!, mut dst20_mv, gcfg) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
}
