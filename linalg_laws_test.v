module linalg

import base.errors

fn test_phase3_linalg_laws_shell() {
	mut id := new_matrix_identity(2, .row_major) or {
		errors.destroy_error(err)
		assert false
		return
	}
	defer {
		id.destroy()
	}
	assert id.numel() == 4
}
