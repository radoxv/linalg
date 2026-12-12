module main

import base.errors
import linalg.autodiff
import linalg.optimize

fn run() ! {
	lp_cfg := optimize.strict_lp_config(64)!
	solver := optimize.new_solver(lp_cfg)!
	assert solver.is_valid()
	d := autodiff.dual_var(3.0).square()
	assert d.val == 9.0 && d.deriv == 6.0
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('optimize example failed')
		exit(1)
	}
}
