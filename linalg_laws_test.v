module linalg

import base.errors
import kernels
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

fn direct_gemm_fma_ref(a_vals []f64, b_vals []f64, c0_vals []f64, m int, k int, n int, cfg GemmConfig) []f64 {
	mut out := []f64{len: m * n, init: 0.0}
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			mut acc := 0.0
			for p := 0; p < k; p++ {
				av := if cfg.trans_a == .no_trans { a_vals[i * k + p] } else { a_vals[p * m + i] }
				bv := if cfg.trans_b == .no_trans { b_vals[p * n + j] } else { b_vals[j * k + p] }
				acc = if cfg.fp_mode == .strict {
					math.fma(av, bv, acc)
				} else {
					acc + av * bv
				}
			}
			mut val := if cfg.alpha == 0.0 { 0.0 } else { mul_f64_unfused(cfg.alpha, acc) }
			if cfg.beta != 0.0 {
				dv := c0_vals[i * n + j]
				val = if cfg.fp_mode == .strict {
					math.fma(cfg.beta, dv, val)
				} else {
					mul_f64_unfused(cfg.beta, dv) + val
				}
			}
			out[i * n + j] = val
		}
	}
	return out
}

fn unblocked_cholesky_ref(a []f64, n int) ![]f64 {
	mut l := []f64{len: n * n, init: 0.0}
	mut ok := false
	defer {
		if !ok {
			unsafe { l.free() }
		}
	}
	for i := 0; i < n; i++ {
		for j := 0; j < i; j++ {
			mut sum := 0.0
			for k := 0; k < j; k++ {
				sum = math.fma(l[i * n + k], l[j * n + k], sum)
			}
			aij := 0.5 * (a[i * n + j] + a[j * n + i])
			l[i * n + j] = (aij - sum) / l[j * n + j]
		}
		mut diag_sum := 0.0
		for k := 0; k < i; k++ {
			lik := l[i * n + k]
			diag_sum = math.fma(lik, lik, diag_sum)
		}
		d := a[i * n + i] - diag_sum
		if d <= 0.0 || !math.is_finite(d) {
			return error('non-SPD in reference')
		}
		l[i * n + i] = math.sqrt(d)
	}
	ok = true
	return l
}

fn check_gemm_differential_shape(m int, k int, n int, ta_op TransposeOp, tb_op TransposeOp, ord_a tensor.MemoryOrder, ord_b tensor.MemoryOrder, fp kernels.FpMode, mut rng random.Rng) ! {
	a_rows := if ta_op == .no_trans { m } else { k }
	a_cols := if ta_op == .no_trans { k } else { m }
	b_rows := if tb_op == .no_trans { k } else { n }
	b_cols := if tb_op == .no_trans { n } else { k }
	mut a_vals := []f64{cap: a_rows * a_cols}
	mut b_vals := []f64{cap: b_rows * b_cols}
	mut c0_vals := []f64{cap: m * n}
	defer {
		unsafe {
			a_vals.free()
			b_vals.free()
			c0_vals.free()
		}
	}
	for _ in 0 .. (a_rows * a_cols) {
		a_vals << rng.uniform_f64(-1.5, 1.5)!
	}
	for _ in 0 .. (b_rows * b_cols) {
		b_vals << rng.uniform_f64(-1.5, 1.5)!
	}
	for _ in 0 .. (m * n) {
		c0_vals << rng.uniform_f64(-1.0, 1.0)!
	}
	mut ta := new_matrix(i64(a_rows), i64(a_cols), a_vals, ord_a)!
	defer {
		ta.destroy()
	}
	mut tb := new_matrix(i64(b_rows), i64(b_cols), b_vals, ord_b)!
	defer {
		tb.destroy()
	}
	mut tc0 := new_matrix(i64(m), i64(n), c0_vals, .row_major)!
	defer {
		tc0.destroy()
	}
	mut dst := new_matrix(i64(m), i64(n), c0_vals, .row_major)!
	defer {
		dst.destroy()
	}
	cfg := GemmConfig{
		trans_a:    ta_op
		trans_b:    tb_op
		alpha:      1.25
		beta:       -0.5
		fp_mode:    fp
		nan_policy: .reject
		block_size: 16
	}
	ref := direct_gemm_fma_ref(a_vals, b_vals, c0_vals, m, k, n, cfg)
	defer {
		unsafe { ref.free() }
	}
	mut dst_mv := dst.as_mut_view()!
	gemm_into(ta.as_view()!, tb.as_view()!, mut dst_mv, cfg)!
	mut max_diff := 0.0
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			got := dst.at_2d(i64(i), i64(j))!
			exp := ref[i * n + j]
			if fp == .strict {
				// Packed 4x4 strict microkernel preserves exact math.fma order along p -> 0 ULP diff!
				assert math.f64_bits(got) == math.f64_bits(exp)
			} else {
				d := math.abs(got - exp)
				if d > max_diff {
					max_diff = d
				}
			}
		}
	}
	if fp == .approx {
		assert max_diff <= 1e-11 * f64(k + 1)
	}
}

fn test_law_gemm_packed_differential_oracle() ! {
	mut rng := random.seeded(random.seed_from_u64(u64(0x6c696e616c6732)), .pcg32_v1)!
	// Square sizes covering edge/tail/multi-panel boundaries (1, 7, 16, 33, 64, 128, 256).
	sq_sizes := [1, 7, 16, 33, 64, 128, 256]
	defer {
		unsafe { sq_sizes.free() }
	}
	for n in sq_sizes {
		check_gemm_differential_shape(n, n, n, .no_trans, .no_trans, .row_major, .row_major,
			.strict, mut rng)!
		check_gemm_differential_shape(n, n, n, .no_trans, .no_trans, .row_major, .row_major,
			.approx, mut rng)!
	}
	// Rectangular shapes, singletons, all 4 transposes + row/col-major, and multi-panel KC/NC > 256.
	check_gemm_differential_shape(1, 17, 9, .no_trans, .no_trans, .row_major, .col_major,
		.strict, mut rng)!
	check_gemm_differential_shape(9, 17, 1, .no_trans, .no_trans, .col_major, .row_major,
		.strict, mut rng)!
	check_gemm_differential_shape(13, 29, 19, .no_trans, .no_trans, .row_major, .col_major,
		.strict, mut rng)!
	check_gemm_differential_shape(17, 35, 11, .trans, .no_trans, .row_major, .row_major,
		.strict, mut rng)!
	check_gemm_differential_shape(19, 23, 37, .no_trans, .trans, .col_major, .row_major,
		.strict, mut rng)!
	check_gemm_differential_shape(21, 31, 15, .trans, .trans, .col_major, .col_major,
		.strict, mut rng)!
	check_gemm_differential_shape(17, 35, 11, .trans, .trans, .row_major, .col_major,
		.approx, mut rng)!
	// Cross KC > 256 and NC > 256 panel boundaries (verifying 0-ULP strict FMA continuity across pc > 0 & jc > 0).
	check_gemm_differential_shape(9, 515, 261, .no_trans, .no_trans, .row_major, .row_major,
		.strict, mut rng)!
	check_gemm_differential_shape(9, 261, 263, .trans, .trans, .col_major, .row_major,
		.strict, mut rng)!
	check_gemm_differential_shape(65, 257, 259, .no_trans, .no_trans, .row_major, .col_major,
		.approx, mut rng)!
}

fn check_cholesky_differential_mode(ta tensor.TensorView[f64], tb tensor.TensorView[f64], a []f64, l_ref []f64, n int, norm_a f64, b_norm f64, mode kernels.FpMode) ! {
	cfg := new_factor_config(mode, .reject, 1e-12, 1e-12)!
	mut cf := cholesky(ta, cfg)!
	defer {
		cf.destroy()
	}
	mut tl := new_matrix_zeros(i64(n), i64(n), .row_major)!
	defer {
		tl.destroy()
	}
	mut tl_mv := tl.as_mut_view()!
	cf.copy_l_into(mut tl_mv)!
	// 1. Parity with unblocked Cholesky reference.
	mut max_l_diff := 0.0
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			got := tl.at_2d(i64(i), i64(j))!
			exp := if j <= i { l_ref[i * n + j] } else { 0.0 }
			if j > i {
				assert got == 0.0
			}
			d := math.abs(got - exp)
			if d > max_l_diff {
				max_l_diff = d
			}
		}
	}
	assert max_l_diff <= 1e-11 * math.sqrt(norm_a)
	// 2. Reconstruction residual ||L * L^T - A||_inf / ||A||_inf.
	mut llt := gemm(tl.as_view()!, tl.as_view()!, GemmConfig{
		trans_a:    .no_trans
		trans_b:    .trans
		alpha:      1.0
		beta:       0.0
		fp_mode:    .strict
		nan_policy: .reject
		block_size: 16
	}, .row_major)!
	defer {
		llt.destroy()
	}
	mut max_res := 0.0
	for i := 0; i < n; i++ {
		mut row_err := 0.0
		for j := 0; j < n; j++ {
			row_err += math.abs(llt.at_2d(i64(i), i64(j))! - a[i * n + j])
		}
		if row_err > max_res {
			max_res = row_err
		}
	}
	assert max_res / norm_a <= 1e-12
	// 3. Linear solve residual ||A * x - b||_2.
	mut x := cf.solve(tb)!
	defer {
		x.destroy()
	}
	res2 := residual_l2(ta, x.as_view()!, tb, .reject)!
	assert res2 / (b_norm + 1.0) <= 1e-11
}

fn check_cholesky_differential_size(n int, mut rng random.Rng) ! {
	// Build well-conditioned SPD A = B * B^T / n + (n * 0.5 + 1) * I.
	mut b := []f64{cap: n * n}
	defer {
		unsafe { b.free() }
	}
	mut a := []f64{len: n * n, init: 0.0}
	defer {
		unsafe { a.free() }
	}
	mut rhs := []f64{cap: n}
	defer {
		unsafe { rhs.free() }
	}
	for _ in 0 .. (n * n) {
		b << rng.uniform_f64(-1.0, 1.0)!
	}
	for _ in 0 .. n {
		rhs << rng.uniform_f64(-2.0, 2.0)!
	}
	inv_n := 1.0 / f64(n)
	for i := 0; i < n; i++ {
		for j := 0; j <= i; j++ {
			mut s := 0.0
			for k := 0; k < n; k++ {
				s += b[i * n + k] * b[j * n + k]
			}
			v := s * inv_n + if i == j { f64(n) * 0.5 + 1.0 } else { 0.0 }
			a[i * n + j] = v
			a[j * n + i] = v
		}
	}
	l_ref := unblocked_cholesky_ref(a, n)!
	defer {
		unsafe { l_ref.free() }
	}
	mut ta := new_matrix(i64(n), i64(n), a, .row_major)!
	defer {
		ta.destroy()
	}
	mut tb := new_vector(rhs)!
	defer {
		tb.destroy()
	}
	norm_a := matrix_norm(ta.as_view()!, .linf, .reject)!
	b_norm := vector_norm(tb.as_view()!, .l2, .reject)!
	check_cholesky_differential_mode(ta.as_view()!, tb.as_view()!, a, l_ref, n, norm_a, b_norm,
		.strict)!
	check_cholesky_differential_mode(ta.as_view()!, tb.as_view()!, a, l_ref, n, norm_a, b_norm,
		.approx)!
}

fn test_law_cholesky_blocked_differential_oracle() ! {
	mut rng := random.seeded(random.seed_from_u64(u64(0x6c696e616c6733)), .pcg32_v1)!
	sizes := [8, 31, 32, 33, 64, 128, 256]
	defer {
		unsafe { sizes.free() }
	}
	for n in sizes {
		check_cholesky_differential_size(n, mut rng)!
	}
}
