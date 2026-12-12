module main

import base.errors
import linalg

fn run() ! {
	assert linalg.version == '0.1.0'
	cfg := linalg.strict_factor_config()
	cfg.validate()!
	mut a := linalg.new_matrix_identity(2, .row_major)!
	defer {
		a.destroy()
	}
	assert a.numel() == 4
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('basic example failed')
		exit(1)
	}
}
