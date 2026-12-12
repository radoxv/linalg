module main

import base.errors
import drift_v
import linalg
import math
import tensor
import x.json2

fn decode_f64_list_factor(any_val json2.Any) ![]f64 {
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

fn decode_f64_when_factor(ctx &drift_v.DriftContext, case_id string, key string) !f64 {
	val := ctx.when_any(case_id, key)!
	return match val {
		f64 { val }
		i64 { f64(val) }
		int { f64(val) }
		else { error('when."${key}" is not numeric') }
	}
}

fn bits_fp_1d(t &tensor.Tensor[f64]) !string {
	n := int(t.numel())
	mut parts := []string{cap: n}
	defer {
		unsafe { parts.free() }
	}
	for i := 0; i < n; i++ {
		v := t.at_1d(i64(i))!
		parts << '0x${math.f64_bits(v):016x}'
	}
	return parts.join(',')
}

fn bits_fp_2d(t &tensor.Tensor[f64], rows i64, cols i64) !string {
	mut parts := []string{cap: int(rows * cols)}
	defer {
		unsafe { parts.free() }
	}
	for i := i64(0); i < rows; i++ {
		for j := i64(0); j < cols; j++ {
			v := t.at_2d(i, j)!
			parts << '0x${math.f64_bits(v):016x}'
		}
	}
	return parts.join(',')
}

fn run_factor_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	cfg := linalg.strict_factor_config()
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut int_sec := i64(0)
	mut float_out := 0.0
	mut bool_out := false
	mut text_out := ''
	mut items := []f64{}
	mut observed_writes := []string{}
	mut frame_before := 'empty'
	mut frame_after := 'empty'
	defer {
		unsafe {
			if items.cap > 0 {
				items.free()
			}
			if ctx.in_mutation && observed_writes.cap > 0 {
				observed_writes.free()
			}
			if frame_before != 'empty' {
				frame_before.free()
			}
			if frame_after != 'empty' {
				frame_after.free()
			}
		}
	}

	match op {
		'lu_pivoting_det' {
			sa := decode_f64_list_factor(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_factor(ctx.when_any(case_id, 'samples_b')!)!
			tol := decode_f64_when_factor(ctx, case_id, 'float_tol')!
			dst_init := [0.0, 0.0]
			defer {
				unsafe {
					sa.free()
					sb.free()
					dst_init.free()
				}
			}
			mut ta := linalg.new_matrix(2, 2, sa, .row_major)!
			mut tb := linalg.new_vector(sb)!
			mut tdst := linalg.new_vector(dst_init)!
			defer {
				ta.destroy()
				tb.destroy()
				tdst.destroy()
			}
			frame_before = bits_fp_1d(&tdst)!
			mut lf := linalg.lu(ta.as_view()!, cfg)!
			defer {
				lf.destroy()
			}
			mut tdst_mv := tdst.as_mut_view()!
			lf.solve_into(tb.as_view()!, mut tdst_mv)!
			frame_after = bits_fp_1d(&tdst)!
			float_out = lf.determinant()!
			int_out = i64(lf.pivot_sign())
			mut tl := linalg.new_matrix_zeros(2, 2, .row_major)!
			mut tu := linalg.new_matrix_zeros(2, 2, .row_major)!
			mut piv := []int{len: 2}
			defer {
				tl.destroy()
				tu.destroy()
				unsafe { piv.free() }
			}
			mut tl_mv := tl.as_mut_view()!
			mut tu_mv := tu.as_mut_view()!
			lf.copy_l_into(mut tl_mv)!
			lf.copy_u_into(mut tu_mv)!
			_ = lf.copy_pivots_into(mut piv)!
			mut prod := linalg.gemm(tl.as_view()!, tu.as_view()!, linalg.strict_gemm_config(2)!,
				.row_major)!
			defer {
				prod.destroy()
			}
			mut recon_ok := true
			for i in 0 .. 2 {
				for j in 0 .. 2 {
					if math.abs(ta.at_2d(i64(piv[i]), i64(j))! - prod.at_2d(i64(i), i64(j))!) > tol {
						recon_ok = false
					}
				}
			}
			bool_out = recon_ok
			items = []f64{cap: 2}
			items << tdst.at_1d(0)!
			items << tdst.at_1d(1)!
			observed_writes = ['dst']
		}
		'lu_multi_rhs_rcond' {
			sa := decode_f64_list_factor(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_factor(ctx.when_any(case_id, 'samples_b')!)!
			tol := decode_f64_when_factor(ctx, case_id, 'float_tol')!
			defer {
				unsafe {
					sa.free()
					sb.free()
				}
			}
			mut ta := linalg.new_matrix(2, 2, sa, .row_major)!
			mut tb := linalg.new_matrix(2, 2, sb, .row_major)!
			mut tdst := linalg.new_matrix_zeros(2, 2, .row_major)!
			defer {
				ta.destroy()
				tb.destroy()
				tdst.destroy()
			}
			frame_before = bits_fp_2d(&tdst, 2, 2)!
			mut lf := linalg.lu(ta.as_view()!, cfg)!
			defer {
				lf.destroy()
			}
			mut tdst_mv := tdst.as_mut_view()!
			lf.solve_into(tb.as_view()!, mut tdst_mv)!
			frame_after = bits_fp_2d(&tdst, 2, 2)!
			float_out = lf.rcond_l1()!
			res := linalg.residual_l2(ta.as_view()!, tdst.as_view()!, tb.as_view()!, .reject)!
			bool_out = res <= tol
			items = []f64{cap: 4}
			items << tdst.at_2d(0, 0)!
			items << tdst.at_2d(0, 1)!
			items << tdst.at_2d(1, 0)!
			items << tdst.at_2d(1, 1)!
			observed_writes = ['dst']
		}
		'lu_singular' {
			sa := decode_f64_list_factor(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { sa.free() }
			}
			mut ta := linalg.new_matrix(2, 2, sa, .row_major)!
			defer {
				ta.destroy()
			}
			if mut _ := linalg.lu(ta.as_view()!, cfg) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'qr_orthonormal' {
			sa := decode_f64_list_factor(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_factor(ctx.when_any(case_id, 'samples_b')!)!
			tol := decode_f64_when_factor(ctx, case_id, 'float_tol')!
			defer {
				unsafe {
					sa.free()
					sb.free()
				}
			}
			mut ta := linalg.new_matrix(3, 2, sa, .row_major)!
			mut tb := linalg.new_matrix(3, 2, sb, .row_major)!
			mut tq := linalg.new_matrix_zeros(3, 2, .row_major)!
			mut tr := linalg.new_matrix_zeros(2, 2, .row_major)!
			mut tqb := linalg.new_matrix_zeros(3, 2, .row_major)!
			mut trb := linalg.new_matrix_zeros(2, 2, .row_major)!
			mut cperm := []int{len: 2}
			defer {
				ta.destroy()
				tb.destroy()
				tq.destroy()
				tr.destroy()
				tqb.destroy()
				trb.destroy()
				unsafe { cperm.free() }
			}
			frame_before = bits_fp_2d(&tq, 3, 2)!
			mut qfa := linalg.qr(ta.as_view()!, cfg)!
			mut qfb := linalg.qr(tb.as_view()!, cfg)!
			defer {
				qfa.destroy()
				qfb.destroy()
			}
			mut tq_mv := tq.as_mut_view()!
			mut tr_mv := tr.as_mut_view()!
			qfa.copy_q_into(mut tq_mv)!
			qfa.copy_r_into(mut tr_mv)!
			_ = qfa.copy_col_perm_into(mut cperm)!
			frame_after = bits_fp_2d(&tq, 3, 2)!
			int_out = i64(qfa.rank())
			int_sec = i64(qfb.rank())
			mut qtq := linalg.gemm(tq.as_view()!, tq.as_view()!, linalg.GemmConfig{
				trans_a:    .trans
				trans_b:    .no_trans
				alpha:      1.0
				beta:       0.0
				fp_mode:    .strict
				nan_policy: .reject
				block_size: 2
			}, .row_major)!
			mut qr_prod := linalg.gemm(tq.as_view()!, tr.as_view()!, linalg.strict_gemm_config(2)!,
				.row_major)!
			defer {
				qtq.destroy()
				qr_prod.destroy()
			}
			mut check_ok := math.abs(tr.at_2d(0, 0)!) >= math.abs(tr.at_2d(1, 1)!)
			for i in 0 .. 2 {
				for j in 0 .. 2 {
					exp := if i == j { 1.0 } else { 0.0 }
					if math.abs(qtq.at_2d(i64(i), i64(j))! - exp) > tol {
						check_ok = false
					}
				}
			}
			for i in 0 .. 3 {
				for j in 0 .. 2 {
					if math.abs(qr_prod.at_2d(i64(i), i64(j))! - ta.at_2d(i64(i), i64(cperm[j]))!) > tol {
						check_ok = false
					}
				}
			}
			bool_out = check_ok
			observed_writes = ['dst']
		}
		'qr_least_squares' {
			sa := decode_f64_list_factor(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_factor(ctx.when_any(case_id, 'samples_b')!)!
			tol := decode_f64_when_factor(ctx, case_id, 'float_tol')!
			dst_init := [0.0, 0.0]
			defer {
				unsafe {
					sa.free()
					sb.free()
					dst_init.free()
				}
			}
			mut ta := linalg.new_matrix(3, 2, sa, .row_major)!
			mut tb := linalg.new_vector(sb)!
			mut tdst := linalg.new_vector(dst_init)!
			defer {
				ta.destroy()
				tb.destroy()
				tdst.destroy()
			}
			frame_before = bits_fp_1d(&tdst)!
			mut qf := linalg.qr(ta.as_view()!, cfg)!
			defer {
				qf.destroy()
			}
			mut tdst_mv := tdst.as_mut_view()!
			qf.solve_least_squares_into(tb.as_view()!, mut tdst_mv)!
			frame_after = bits_fp_1d(&tdst)!
			ax_b := [0.0, 0.0, 0.0]
			at_r := [0.0, 0.0]
			defer {
				unsafe {
					ax_b.free()
					at_r.free()
				}
			}
			mut tr := tb.clone(.row_major)!
			mut tat_r := linalg.new_vector(at_r)!
			defer {
				tr.destroy()
				tat_r.destroy()
			}
			mut tr_mv := tr.as_mut_view()!
			linalg.gemv_into(ta.as_view()!, tdst.as_view()!, mut tr_mv, .no_trans, 1.0,
				-1.0, .strict, .reject)!
			mut tat_r_mv := tat_r.as_mut_view()!
			linalg.gemv_into(ta.as_view()!, tr.as_view()!, mut tat_r_mv, .trans, 1.0,
				0.0, .strict, .reject)!
			norm_eq := linalg.vector_norm(tat_r.as_view()!, .l2, .reject)!
			bool_out = norm_eq <= tol
			items = []f64{cap: 2}
			for idx := i64(0); idx < 2; idx++ {
				v := tdst.at_1d(idx)!
				r := math.round(v)
				items << if math.abs(v - r) <= tol { r } else { v }
			}
			observed_writes = ['dst']
		}
		'qr_rank_deficient' {
			sa := decode_f64_list_factor(ctx.when_any(case_id, 'samples')!)!
			s_init := decode_f64_list_factor(ctx.when_any(case_id, 'samples_b')!)!
			b_vals := [1.0, 2.0, 3.0]
			defer {
				unsafe {
					sa.free()
					s_init.free()
					b_vals.free()
				}
			}
			mut ta := linalg.new_matrix(3, 2, sa, .row_major)!
			mut tb := linalg.new_vector(b_vals)!
			mut tdst := linalg.new_vector(s_init)!
			defer {
				ta.destroy()
				tb.destroy()
				tdst.destroy()
			}
			frame_before = bits_fp_1d(&tdst)!
			mut qf := linalg.qr(ta.as_view()!, cfg)!
			defer {
				qf.destroy()
			}
			int_out = i64(qf.rank())
			mut tdst_mv := tdst.as_mut_view()!
			if _ := qf.solve_least_squares_into(tb.as_view()!, mut tdst_mv) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			frame_after = bits_fp_1d(&tdst)!
			bool_out = frame_before == frame_after
		}
		'cholesky_spd' {
			sa := decode_f64_list_factor(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_factor(ctx.when_any(case_id, 'samples_b')!)!
			tol := decode_f64_when_factor(ctx, case_id, 'float_tol')!
			dst_init := [0.0, 0.0]
			defer {
				unsafe {
					sa.free()
					sb.free()
					dst_init.free()
				}
			}
			mut ta := linalg.new_matrix(2, 2, sa, .row_major)!
			mut tb := linalg.new_vector(sb)!
			mut tdst := linalg.new_vector(dst_init)!
			defer {
				ta.destroy()
				tb.destroy()
				tdst.destroy()
			}
			frame_before = bits_fp_1d(&tdst)!
			mut cf := linalg.cholesky(ta.as_view()!, cfg)!
			defer {
				cf.destroy()
			}
			mut tdst_mv := tdst.as_mut_view()!
			cf.solve_into(tb.as_view()!, mut tdst_mv)!
			frame_after = bits_fp_1d(&tdst)!
			mut lf := linalg.lu(ta.as_view()!, cfg)!
			defer {
				lf.destroy()
			}
			log_det := cf.log_determinant()!
			det_lu := lf.determinant()!
			bool_out = math.abs(log_det - math.log(det_lu)) <= tol
			items = []f64{cap: 2}
			items << tdst.at_1d(0)!
			items << tdst.at_1d(1)!
			observed_writes = ['dst']
		}
		'cholesky_asymmetric', 'cholesky_indefinite' {
			sa := decode_f64_list_factor(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { sa.free() }
			}
			mut ta := linalg.new_matrix(2, 2, sa, .row_major)!
			defer {
				ta.destroy()
			}
			if mut _ := linalg.cholesky(ta.as_view()!, cfg) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'solve_all_methods' {
			sa := decode_f64_list_factor(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_factor(ctx.when_any(case_id, 'samples_b')!)!
			tol := decode_f64_when_factor(ctx, case_id, 'float_tol')!
			dst_init := [0.0, 0.0]
			defer {
				unsafe {
					sa.free()
					sb.free()
					dst_init.free()
				}
			}
			mut ta := linalg.new_matrix(2, 2, sa, .row_major)!
			mut tb := linalg.new_vector(sb)!
			mut td_lu := linalg.new_vector(dst_init)!
			mut td_chol := linalg.new_vector(dst_init)!
			mut td_qr := linalg.new_vector(dst_init)!
			defer {
				ta.destroy()
				tb.destroy()
				td_lu.destroy()
				td_chol.destroy()
				td_qr.destroy()
			}
			frame_before = bits_fp_1d(&td_lu)!
			mut mv_lu := td_lu.as_mut_view()!
			mut mv_chol := td_chol.as_mut_view()!
			mut mv_qr := td_qr.as_mut_view()!
			rep_lu := linalg.solve_into(ta.as_view()!, tb.as_view()!, mut mv_lu, .lu,
				cfg)!
			rep_chol := linalg.solve_into(ta.as_view()!, tb.as_view()!, mut mv_chol,
				.cholesky, cfg)!
			rep_qr := linalg.solve_into(ta.as_view()!, tb.as_view()!, mut mv_qr, .qr,
				cfg)!
			frame_after = bits_fp_1d(&td_lu)!
			lu0 := td_lu.at_1d(0)!
			lu1 := td_lu.at_1d(1)!
			ch0 := td_chol.at_1d(0)!
			ch1 := td_chol.at_1d(1)!
			qr0 := td_qr.at_1d(0)!
			qr1 := td_qr.at_1d(1)!
			methods_agree := math.abs(ch0 - lu0) <= tol && math.abs(ch1 - lu1) <= tol
				&& math.abs(qr0 - lu0) <= tol && math.abs(qr1 - lu1) <= tol
			bool_out = methods_agree && rep_lu.residual_l2 <= tol && rep_chol.residual_l2 <= tol
				&& rep_qr.residual_l2 <= tol && rep_lu.rank == 2 && rep_chol.rank == 2
				&& rep_qr.rank == 2
			items = []f64{cap: 2}
			items << lu0
			items << lu1
			observed_writes = ['dst']
		}
		'solve_singular_atomic' {
			sa := decode_f64_list_factor(ctx.when_any(case_id, 'samples')!)!
			s_init := decode_f64_list_factor(ctx.when_any(case_id, 'samples_b')!)!
			b_vals := [1.0, 2.0]
			defer {
				unsafe {
					sa.free()
					s_init.free()
					b_vals.free()
				}
			}
			mut ta := linalg.new_matrix(2, 2, sa, .row_major)!
			mut tb := linalg.new_vector(b_vals)!
			mut tdst := linalg.new_vector(s_init)!
			defer {
				ta.destroy()
				tb.destroy()
				tdst.destroy()
			}
			frame_before = bits_fp_1d(&tdst)!
			mut tdst_mv := tdst.as_mut_view()!
			if _ := linalg.solve_into(ta.as_view()!, tb.as_view()!, mut tdst_mv, .lu,
				cfg)
			{
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			frame_after = bits_fp_1d(&tdst)!
			bool_out = frame_before == frame_after
		}
		'factor_zero_destroyed' {
			z_lu := linalg.LuFactor{}
			z_qr := linalg.QrFactor{}
			z_chol := linalg.CholeskyFactor{}
			mut lu_code := ''
			if _ := z_lu.determinant() {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				lu_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut qr_code := ''
			if _ := z_qr.r_diag_min() {
			} else {
				qr_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut chol_code := ''
			if _ := z_chol.log_determinant() {
			} else {
				chol_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			id_data := [1.0, 0.0, 0.0, 1.0]
			defer {
				unsafe { id_data.free() }
			}
			mut tid := linalg.new_matrix(2, 2, id_data, .row_major)!
			defer {
				tid.destroy()
			}
			mut live_lu := linalg.lu(tid.as_view()!, cfg)!
			live_lu.destroy()
			live_lu.destroy()
			mut after_code := ''
			if _ := live_lu.rcond_l1() {
			} else {
				after_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'lu=${lu_code}|qr=${qr_code}|chol=${chol_code}|after_destroy=${after_code}'
			unsafe {
				lu_code.free()
				qr_code.free()
				chol_code.free()
				after_code.free()
			}
		}
		else {
			return error('unsupported linalg-factor operation: ${op}')
		}
	}

	mut dst_frame := map[string]json2.Any{}
	dst_frame['before'] = json2.Any(frame_before)
	dst_frame['after'] = json2.Any(frame_after)
	mut frame_map := map[string]json2.Any{}
	frame_map['dst'] = json2.Any(dst_frame)
	frame_json := json2.Any(frame_map).json_str()
	defer {
		unsafe { frame_json.free() }
	}
	ctx.check_frame(case_id, frame_json)!

	mut items_json := []json2.Any{cap: items.len}
	for v in items {
		items_json << json2.Any(v)
	}
	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['int_output'] = json2.Any(int_out)
	obs_map['int_secondary'] = json2.Any(int_sec)
	obs_map['float_output'] = json2.Any(float_out)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['text_output'] = json2.Any(text_out)
	obs_map['items'] = json2.Any(items_json)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			obs.free()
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

fn test_linalg_factor_contract() ! {
	cases := [
		'lu-partial-pivoting-and-determinant',
		'lu-multi-rhs-and-exact-rcond-l1',
		'lu-singular-matrix-rejected',
		'qr-column-pivoted-orthonormal-and-rank',
		'qr-least-squares-overdetermined',
		'qr-rank-deficient-solve-rejected-atomic',
		'cholesky-spd-solve-and-log-det',
		'cholesky-asymmetric-rejected',
		'cholesky-indefinite-rejected',
		'solve-into-all-methods-and-residual',
		'solve-into-singular-error-atomic',
		'factor-zero-value-and-destroyed-fail-closed',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'linalg-factor'
		test:     'tools.drift.tests.linalg_factor_drift_test#test_linalg_factor_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_factor_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
