module main

import base.errors
import drift_v
import kernels
import linalg
import math
import tensor
import x.json2

fn decode_f64_list_blas(any_val json2.Any) ![]f64 {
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

fn decode_f64_when_blas(ctx &drift_v.DriftContext, case_id string, key string) !f64 {
	val := ctx.when_any(case_id, key)!
	return match val {
		f64 { val }
		i64 { f64(val) }
		int { f64(val) }
		else { error('when."${key}" is not numeric') }
	}
}

fn bits_fingerprint_1d(t &tensor.Tensor[f64]) !string {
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

fn bits_fingerprint_2d(t &tensor.Tensor[f64], rows i64, cols i64) !string {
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

fn run_blas_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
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
		'dot_compensated' {
			sa := decode_f64_list_blas(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_blas(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					sa.free()
					sb.free()
				}
			}
			mut ta := linalg.new_vector(sa)!
			mut tb := linalg.new_vector(sb)!
			defer {
				ta.destroy()
				tb.destroy()
			}
			float_out = linalg.dot_compensated(ta.as_view()!, tb.as_view()!, .reject)!
		}
		'norms_valid_and_invalid' {
			sv := decode_f64_list_blas(ctx.when_any(case_id, 'samples')!)!
			sm := decode_f64_list_blas(ctx.when_any(case_id, 'samples_b')!)!
			big := decode_f64_when_blas(ctx, case_id, 'float_input')!
			big_pair := [big, big]
			defer {
				unsafe {
					sv.free()
					sm.free()
					big_pair.free()
				}
			}
			mut tv := linalg.new_vector(sv)!
			mut tm := linalg.new_matrix(2, 2, sm, .row_major)!
			mut tb := linalg.new_vector(big_pair)!
			defer {
				tv.destroy()
				tm.destroy()
				tb.destroy()
			}
			vv := tv.as_view()!
			mv := tm.as_view()!
			v1 := linalg.vector_norm(vv, .l1, .reject)!
			v2 := linalg.vector_norm(vv, .l2, .reject)!
			vi := linalg.vector_norm(vv, .linf, .reject)!
			m1 := linalg.matrix_norm(mv, .l1, .reject)!
			mi := linalg.matrix_norm(mv, .linf, .reject)!
			items = []f64{cap: 5}
			items << v1
			items << v2
			items << vi
			items << m1
			items << mi
			l2_big := linalg.vector_norm(tb.as_view()!, .l2, .reject)!
			bool_out = math.is_finite(l2_big) && math.abs(l2_big / big - math.sqrt(2.0)) < 1e-12
			mut bad_vec_code := ''
			if _ := linalg.vector_norm(vv, .frobenius, .reject) {
			} else {
				bad_vec_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut bad_mat_code := ''
			if _ := linalg.matrix_norm(mv, .l2, .reject) {
			} else {
				bad_mat_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'bad_vec=${bad_vec_code}|bad_mat=${bad_mat_code}'
			unsafe {
				bad_vec_code.free()
				bad_mat_code.free()
			}
		}
		'gemv_ops' {
			sa := decode_f64_list_blas(ctx.when_any(case_id, 'samples')!)!
			sx := decode_f64_list_blas(ctx.when_any(case_id, 'samples_b')!)!
			alpha := decode_f64_when_blas(ctx, case_id, 'float_input')!
			beta := decode_f64_when_blas(ctx, case_id, 'float_arg')!
			y1_init := [2.0, 2.0]
			x2_vals := [1.0, 1.0]
			y2_init := [2.0, 6.0, 10.0]
			defer {
				unsafe {
					sa.free()
					sx.free()
					y1_init.free()
					x2_vals.free()
					y2_init.free()
				}
			}
			mut ta := linalg.new_matrix(2, 3, sa, .row_major)!
			mut tx := linalg.new_vector(sx)!
			mut ty1 := linalg.new_vector(y1_init)!
			mut tx2 := linalg.new_vector(x2_vals)!
			mut ty2 := linalg.new_vector(y2_init)!
			defer {
				ta.destroy()
				tx.destroy()
				ty1.destroy()
				tx2.destroy()
				ty2.destroy()
			}
			frame_before = bits_fingerprint_1d(&ty1)!
			mut ty1_mv := ty1.as_mut_view()!
			linalg.gemv_into(ta.as_view()!, tx.as_view()!, mut ty1_mv, .no_trans, alpha,
				beta, .strict, .reject)!
			mut ty2_mv := ty2.as_mut_view()!
			linalg.gemv_into(ta.as_view()!, tx2.as_view()!, mut ty2_mv, .trans, alpha,
				beta, .strict, .reject)!
			frame_after = bits_fingerprint_1d(&ty1)!
			items = []f64{cap: 5}
			items << ty1.at_1d(0)!
			items << ty1.at_1d(1)!
			items << ty2.at_1d(0)!
			items << ty2.at_1d(1)!
			items << ty2.at_1d(2)!
			observed_writes = ['dst']
		}
		'gemm_blocked' {
			bs := int(ctx.when_int(case_id, 'int_arg')!)
			sa := decode_f64_list_blas(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_blas(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					sa.free()
					sb.free()
				}
			}
			mut ta := linalg.new_matrix(2, 3, sa, .row_major)!
			mut tb := linalg.new_matrix(3, 2, sb, .col_major)!
			mut tc := linalg.new_matrix_zeros(2, 2, .row_major)!
			defer {
				ta.destroy()
				tb.destroy()
				tc.destroy()
			}
			frame_before = bits_fingerprint_2d(&tc, 2, 2)!
			cfg := linalg.strict_gemm_config(bs)!
			mut tc_mv := tc.as_mut_view()!
			linalg.gemm_into(ta.as_view()!, tb.as_view()!, mut tc_mv, cfg)!
			frame_after = bits_fingerprint_2d(&tc, 2, 2)!
			items = []f64{cap: 4}
			items << tc.at_2d(0, 0)!
			items << tc.at_2d(0, 1)!
			items << tc.at_2d(1, 0)!
			items << tc.at_2d(1, 1)!
			observed_writes = ['dst']
		}
		'gemm_trans_scale' {
			sa := decode_f64_list_blas(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_blas(ctx.when_any(case_id, 'samples_b')!)!
			alpha := decode_f64_when_blas(ctx, case_id, 'float_input')!
			beta := decode_f64_when_blas(ctx, case_id, 'float_arg')!
			c_init := [2.0, 0.0, 0.0, 2.0]
			defer {
				unsafe {
					sa.free()
					sb.free()
					c_init.free()
				}
			}
			mut ta := linalg.new_matrix(2, 2, sa, .row_major)!
			mut tb := linalg.new_matrix(2, 2, sb, .row_major)!
			mut tc := linalg.new_matrix(2, 2, c_init, .row_major)!
			defer {
				ta.destroy()
				tb.destroy()
				tc.destroy()
			}
			frame_before = bits_fingerprint_2d(&tc, 2, 2)!
			cfg := linalg.GemmConfig{
				trans_a:    .trans
				trans_b:    .no_trans
				alpha:      alpha
				beta:       beta
				fp_mode:    .strict
				nan_policy: .reject
				block_size: 2
			}
			mut tc_mv := tc.as_mut_view()!
			linalg.gemm_into(ta.as_view()!, tb.as_view()!, mut tc_mv, cfg)!
			frame_after = bits_fingerprint_2d(&tc, 2, 2)!
			items = []f64{cap: 4}
			items << tc.at_2d(0, 0)!
			items << tc.at_2d(0, 1)!
			items << tc.at_2d(1, 0)!
			items << tc.at_2d(1, 1)!
			observed_writes = ['dst']
		}
		'gemm_overlap' {
			sa := decode_f64_list_blas(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { sa.free() }
			}
			mut ta := linalg.new_matrix(2, 2, sa, .row_major)!
			defer {
				ta.destroy()
			}
			frame_before = bits_fingerprint_2d(&ta, 2, 2)!
			cfg := linalg.strict_gemm_config(2)!
			mut ta_mv := ta.as_mut_view()!
			if _ := linalg.gemm_into(ta.as_view()!, ta.as_view()!, mut ta_mv, cfg) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			frame_after = bits_fingerprint_2d(&ta, 2, 2)!
			bool_out = frame_before == frame_after
		}
		'gemm_nan_atomic' {
			s_init := decode_f64_list_blas(ctx.when_any(case_id, 'samples')!)!
			a_nan := [1.0, math.nan(), 3.0, 4.0]
			b_ok := [1.0, 0.0, 0.0, 1.0]
			defer {
				unsafe {
					s_init.free()
					a_nan.free()
					b_ok.free()
				}
			}
			mut ta := linalg.new_matrix(2, 2, a_nan, .row_major)!
			mut tb := linalg.new_matrix(2, 2, b_ok, .row_major)!
			mut tc := linalg.new_matrix(2, 2, s_init, .row_major)!
			defer {
				ta.destroy()
				tb.destroy()
				tc.destroy()
			}
			frame_before = bits_fingerprint_2d(&tc, 2, 2)!
			cfg := linalg.strict_gemm_config(2)!
			mut tc_mv := tc.as_mut_view()!
			if _ := linalg.gemm_into(ta.as_view()!, tb.as_view()!, mut tc_mv, cfg) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			frame_after = bits_fingerprint_2d(&tc, 2, 2)!
			bool_out = frame_before == frame_after
		}
		'trsv_valid' {
			sa := decode_f64_list_blas(ctx.when_any(case_id, 'samples')!)!
			sb := decode_f64_list_blas(ctx.when_any(case_id, 'samples_b')!)!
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
			mut td1 := linalg.new_vector(dst_init)!
			mut td2 := linalg.new_vector(dst_init)!
			defer {
				ta.destroy()
				tb.destroy()
				td1.destroy()
				td2.destroy()
			}
			frame_before = bits_fingerprint_1d(&td1)!
			fcfg := linalg.strict_factor_config()
			mut td1_mv := td1.as_mut_view()!
			linalg.trsv_into(ta.as_view()!, tb.as_view()!, mut td1_mv, .lower, .non_unit,
				.no_trans, fcfg)!
			mut td2_mv := td2.as_mut_view()!
			linalg.trsv_into(ta.as_view()!, td1.as_view()!, mut td2_mv, .lower, .unit,
				.no_trans, fcfg)!
			// Also exercise .upper triangular solve on L^T * z = [7, 4] => z = [2, 1].
			ub_vals := [7.0, 4.0]
			mut tub := linalg.new_vector(ub_vals)!
			mut td_u := linalg.new_vector(dst_init)!
			defer {
				tub.destroy()
				td_u.destroy()
				unsafe { ub_vals.free() }
			}
			mut tdu_mv := td_u.as_mut_view()!
			linalg.trsv_into(ta.as_view()!.transpose_2d()!, tub.as_view()!, mut tdu_mv,
				.upper, .non_unit, .no_trans, fcfg)!
			if math.abs(td_u.at_1d(0)! - 2.0) > 1e-12 || math.abs(td_u.at_1d(1)! - 1.0) > 1e-12 {
				return error('upper trsv_into mismatch')
			}
			frame_after = bits_fingerprint_1d(&td1)!
			items = []f64{cap: 4}
			items << td1.at_1d(0)!
			items << td1.at_1d(1)!
			items << td2.at_1d(0)!
			items << td2.at_1d(1)!
			observed_writes = ['dst']
		}
		'trsv_singular' {
			sa := decode_f64_list_blas(ctx.when_any(case_id, 'samples')!)!
			s_init := decode_f64_list_blas(ctx.when_any(case_id, 'samples_b')!)!
			b_vals := [4.0, 10.0]
			defer {
				unsafe {
					sa.free()
					s_init.free()
					b_vals.free()
				}
			}
			mut ta := linalg.new_matrix(2, 2, sa, .row_major)!
			mut tb := linalg.new_vector(b_vals)!
			mut td := linalg.new_vector(s_init)!
			defer {
				ta.destroy()
				tb.destroy()
				td.destroy()
			}
			frame_before = bits_fingerprint_1d(&td)!
			fcfg := linalg.strict_factor_config()
			mut td_mv := td.as_mut_view()!
			if _ := linalg.trsv_into(ta.as_view()!, tb.as_view()!, mut td_mv, .lower,
				.non_unit, .no_trans, fcfg)
			{
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			frame_after = bits_fingerprint_1d(&td)!
			bool_out = frame_before == frame_after
		}
		'blas_zero_and_unset' {
			mut cfg_code := ''
			if _ := (linalg.FactorConfig{}).validate() {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				cfg_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut blk0_code := ''
			if _ := linalg.strict_gemm_config(0) {
			} else {
				blk0_code = '${errors.code_of(err)}'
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
			mut beta_code := ''
			bad_gcfg := linalg.GemmConfig{
				trans_a:    .no_trans
				trans_b:    .no_trans
				alpha:      1.0
				beta:       1.0
				fp_mode:    .strict
				nan_policy: .reject
				block_size: 2
			}
			if mut _ := linalg.gemm(tid.as_view()!, tid.as_view()!, bad_gcfg, .row_major) {
			} else {
				beta_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut uninit_code := ''
			z_view := tensor.TensorView[f64]{}
			if _ := linalg.vector_norm(z_view, .l2, kernels.NanPolicy.reject) {
			} else {
				uninit_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'cfg=${cfg_code}|blk0=${blk0_code}|gemm_beta=${beta_code}|uninit=${uninit_code}'
			unsafe {
				cfg_code.free()
				blk0_code.free()
				beta_code.free()
				uninit_code.free()
			}
		}
		else {
			return error('unsupported linalg-blas operation: ${op}')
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

fn test_linalg_blas_contract() ! {
	cases := [
		'dot-and-compensated-cancellation',
		'vector-and-matrix-norms-and-overflow-safe-l2',
		'gemv-no-trans-and-trans-alpha-beta',
		'gemm-blocked-matches-reference',
		'gemm-transposed-alpha-beta-scaling',
		'gemm-overlap-denied-error-atomic',
		'gemm-nan-reject-error-atomic',
		'trsv-lower-upper-and-unit-diagonal',
		'trsv-singular-rejected-error-atomic',
		'unset-policy-and-zero-value-fail-closed',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'linalg-blas'
		test:     'tools.drift.tests.linalg_blas_drift_test#test_linalg_blas_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_blas_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
