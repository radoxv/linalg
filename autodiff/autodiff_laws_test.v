module autodiff

fn test_phase3_autodiff_laws_shell() {
	d := dual_var(2.0).square()
	assert d.val == 4.0 && d.deriv == 4.0
}
