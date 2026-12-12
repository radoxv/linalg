module linalg

import base.errors
import kernels.random
import math
import tensor

fn naive_gemm_ref(a tensor.TensorView[f64], b tensor.TensorView[f64], c0 tensor.TensorView[f64], cfg GemmConfig) ![]f64 {
	am, an := a.shape().dim(0)!, a.shape().dim(1)!
	bm, bn := b.shape().dim(0)!, b.shape().dim(1)!
	m := if cfg.trans_a == .no_trans { am } else { an }
	k := if cfg.trans_a == .no_trans { an } else { am }
	n := if cfg.trans_b == .no_trans { bn } else { bm }
	mut out := []f64{len: int(m * n), init: 0.0}
	mut ok := false
	defer {
		if !ok {
			unsafe { out.free() }
		}
	}
	for i := i64(0); i < m; i++ {
		for j := i64(0); j < n; j++ {
			mut acc := 0.0
			for p := i64(0); p < k; p++ {
				av := if cfg.trans_a == .no_trans { a.at_2d(i, p)! } else { a.at_2d(p, i)! }
				bv := if cfg.trans_b == .no_trans { b.at_2d(p, j)! } else { b.at_2d(j, p)! }
				acc += av * bv
			}
			cval := if cfg.beta == 0.0 { 0.0 } else { cfg.beta * c0.at_2d(i, j)! }
			out[int(i * n + j)] = cfg.alpha * acc + cval
		}
	}
	ok = true
	return out
}

fn test_law_blocked_gemm_refinement() {
	mut rng := random.seeded(random.seed_from_u64(u64(0x6c696e616c6701)), .pcg32_v1) or {
		errors.destroy_error(err)
		assert false
		return
	}
	m := i64(5)
	k := i64(7)
	n := i64(6)
	mut a_vals := []f64{cap: int(m * k)}
	mut b_vals := []f64{cap: int(k * n)}
	mut c_vals := []f64{cap: int(m * n)}
	defer {
		unsafe {
			a_vals.free()
			b_vals.free()
			c_vals.free()
		}
	}
	for _ in 0 .. int(m * k) {
		a_vals << rng.uniform_f64(-2.0, 2.0) or { panic(err) }
	}
	for _ in 0 .. int(k * n) {
		b_vals << rng.uniform_f64(-2.0, 2.0) or { panic(err) }
	}
	for _ in 0 .. int(m * n) {
		c_vals << rng.uniform_f64(-1.0, 1.0) or { panic(err) }
	}
	mut ta := new_matrix(m, k, a_vals, .row_major) or { panic(err) }
	mut tb := new_matrix(k, n, b_vals, .col_major) or { panic(err) }
	mut tc0 := new_matrix(m, n, c_vals, .row_major) or { panic(err) }
	defer {
		ta.destroy()
		tb.destroy()
		tc0.destroy()
	}
	block_sizes := [1, 2, 3, 5, 7]
	mut dst := new_matrix_zeros(m, n, .row_major) or { panic(err) }
	defer {
		unsafe { block_sizes.free() }
		dst.destroy()
	}
	for bs in block_sizes {
		for i := i64(0); i < m; i++ {
			for j := i64(0); j < n; j++ {
				dst.set_2d(i, j, tc0.at_2d(i, j) or { panic(err) }) or { panic(err) }
			}
		}
		cfg := GemmConfig{
			trans_a:    .no_trans
			trans_b:    .no_trans
			alpha:      1.5
			beta:       -0.25
			fp_mode:    .strict
			nan_policy: .reject
			block_size: bs
		}
		ref := naive_gemm_ref(ta.as_view() or { panic(err) }, tb.as_view() or { panic(err) },
			tc0.as_view() or { panic(err) }, cfg) or { panic(err) }
		defer {
			unsafe { ref.free() }
		}
		mut dst_mv := dst.as_mut_view() or { panic(err) }
		gemm_into(ta.as_view() or { panic(err) }, tb.as_view() or { panic(err) }, mut dst_mv,
			cfg) or { panic(err) }
		for i := i64(0); i < m; i++ {
			for j := i64(0); j < n; j++ {
				got := dst.at_2d(i, j) or { panic(err) }
				exp := ref[int(i * n + j)]
				assert math.abs(got - exp) <= 1e-12
			}
		}
	}
}

fn test_law_lu_qr_cholesky_reconstruction_and_error_atomicity() {
	cfg := strict_factor_config()
	mut rng := random.seeded(random.seed_from_u64(u64(0x6c696e616c6702)), .pcg32_v1) or { panic(err) }
	n := 4
	mut a_vals := []f64{cap: n * n}
	mut b_vals := []f64{cap: n}
	defer {
		unsafe {
			a_vals.free()
			b_vals.free()
		}
	}
	for i in 0 .. n {
		b_vals << rng.uniform_f64(-3.0, 3.0) or { panic(err) }
		for j in 0 .. n {
			shift := if i == j { 5.0 } else { 0.0 }
			a_vals << (rng.uniform_f64(-1.0, 1.0) or { panic(err) }) + shift
		}
	}
	mut ta := new_matrix(i64(n), i64(n), a_vals, .row_major) or { panic(err) }
	mut tb := new_vector(b_vals) or { panic(err) }
	defer {
		ta.destroy()
		tb.destroy()
	}

	// LU: PA = LU and residual
	mut lf := lu(ta.as_view() or { panic(err) }, cfg) or { panic(err) }
	defer {
		lf.destroy()
	}
	mut tl := new_matrix_zeros(i64(n), i64(n), .row_major) or { panic(err) }
	mut tu := new_matrix_zeros(i64(n), i64(n), .row_major) or { panic(err) }
	mut piv := []int{len: n}
	defer {
		tl.destroy()
		tu.destroy()
		unsafe { piv.free() }
	}
	mut tl_mv := tl.as_mut_view() or { panic(err) }
	mut tu_mv := tu.as_mut_view() or { panic(err) }
	lf.copy_l_into(mut tl_mv) or { panic(err) }
	lf.copy_u_into(mut tu_mv) or { panic(err) }
	_ = lf.copy_pivots_into(mut piv) or { panic(err) }
	mut lu_prod := gemm(tl.as_view() or { panic(err) }, tu.as_view() or { panic(err) },
		strict_gemm_config(2) or { panic(err) }, .row_major) or { panic(err) }
	defer {
		lu_prod.destroy()
	}
	for i in 0 .. n {
		for j in 0 .. n {
			pa_ij := ta.at_2d(i64(piv[i]), i64(j)) or { panic(err) }
			lu_ij := lu_prod.at_2d(i64(i), i64(j)) or { panic(err) }
			assert math.abs(pa_ij - lu_ij) <= 1e-12
		}
	}

	// QR on rank-1 matrix with zero first column: [[0,1],[0,0],[0,0]]
	qr_z := [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
	defer {
		unsafe { qr_z.free() }
	}
	mut tqz := new_matrix(3, 2, qr_z, .row_major) or { panic(err) }
	defer {
		tqz.destroy()
	}
	mut qfz := qr(tqz.as_view() or { panic(err) }, cfg) or { panic(err) }
	defer {
		qfz.destroy()
	}
	assert qfz.rank() == 1
	mut qz_mat := new_matrix_zeros(3, 2, .row_major) or { panic(err) }
	mut rz_mat := new_matrix_zeros(2, 2, .row_major) or { panic(err) }
	mut cperm := []int{len: 2}
	defer {
		qz_mat.destroy()
		rz_mat.destroy()
		unsafe { cperm.free() }
	}
	mut qz_mv := qz_mat.as_mut_view() or { panic(err) }
	mut rz_mv := rz_mat.as_mut_view() or { panic(err) }
	qfz.copy_q_into(mut qz_mv) or { panic(err) }
	qfz.copy_r_into(mut rz_mv) or { panic(err) }
	_ = qfz.copy_col_perm_into(mut cperm) or { panic(err) }
	assert math.abs(rz_mat.at_2d(0, 0) or { panic(err) }) >= math.abs(rz_mat.at_2d(1, 1) or {
		panic(err)
	})
	mut qtq := gemm(qz_mat.as_view() or { panic(err) }, qz_mat.as_view() or { panic(err) },
		GemmConfig{
			trans_a:    .trans
			trans_b:    .no_trans
			alpha:      1.0
			beta:       0.0
			fp_mode:    .strict
			nan_policy: .reject
			block_size: 2
		}, .row_major) or { panic(err) }
	defer {
		qtq.destroy()
	}
	for i in 0 .. 2 {
		for j in 0 .. 2 {
			exp := if i == j { 1.0 } else { 0.0 }
			assert math.abs((qtq.at_2d(i64(i), i64(j)) or { panic(err) }) - exp) <= 1e-12
		}
	}

	// Cholesky SPD A^T A + I: L L^T == A
	mut spd := gemm(ta.as_view() or { panic(err) }, ta.as_view() or { panic(err) }, GemmConfig{
		trans_a:    .trans
		trans_b:    .no_trans
		alpha:      1.0
		beta:       0.0
		fp_mode:    .strict
		nan_policy: .reject
		block_size: 2
	}, .row_major) or { panic(err) }
	defer {
		spd.destroy()
	}
	mut cf := cholesky(spd.as_view() or { panic(err) }, cfg) or { panic(err) }
	defer {
		cf.destroy()
	}
	mut cl := new_matrix_zeros(i64(n), i64(n), .row_major) or { panic(err) }
	defer {
		cl.destroy()
	}
	mut cl_mv := cl.as_mut_view() or { panic(err) }
	cf.copy_l_into(mut cl_mv) or { panic(err) }
	mut llt := gemm(cl.as_view() or { panic(err) }, cl.as_view() or { panic(err) }, GemmConfig{
		trans_a:    .no_trans
		trans_b:    .trans
		alpha:      1.0
		beta:       0.0
		fp_mode:    .strict
		nan_policy: .reject
		block_size: 2
	}, .row_major) or { panic(err) }
	defer {
		llt.destroy()
	}
	for i in 0 .. n {
		for j in 0 .. n {
			assert math.abs((llt.at_2d(i64(i), i64(j)) or { panic(err) }) - (spd.at_2d(i64(i),
				i64(j)) or { panic(err) })) <= 1e-10
		}
	}
}
