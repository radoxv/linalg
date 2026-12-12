module main

import base.errors
import linalg
import math

fn run() ! {
	assert linalg.version == '0.1.0'
	cfg := linalg.strict_factor_config()
	cfg.validate()!

	a_data := [4.0, 1.0, 1.0, 3.0]
	b_data := [5.0, 4.0]
	dst_data := [0.0, 0.0]
	defer {
		unsafe {
			a_data.free()
			b_data.free()
			dst_data.free()
		}
	}
	mut a := linalg.new_matrix(2, 2, a_data, .row_major)!
	defer {
		a.destroy()
	}
	mut b := linalg.new_vector(b_data)!
	defer {
		b.destroy()
	}
	mut dst := linalg.new_vector(dst_data)!
	defer {
		dst.destroy()
	}
	mut dst_mv := dst.as_mut_view()!
	rep := linalg.solve_into(a.as_view()!, b.as_view()!, mut dst_mv, .cholesky, cfg)!
	assert rep.rank == 2
	assert rep.residual_l2 < 1e-12
	assert math.abs(dst.at_1d(0)! - 1.0) < 1e-12
	assert math.abs(dst.at_1d(1)! - 1.0) < 1e-12

	// Blocked GEMM example
	gcfg := linalg.strict_gemm_config(2)!
	mut prod := linalg.gemm(a.as_view()!, a.as_view()!, gcfg, .row_major)!
	defer {
		prod.destroy()
	}
	assert math.abs(prod.at_2d(0, 0)! - 17.0) < 1e-12
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('basic example failed')
		exit(1)
	}
}
