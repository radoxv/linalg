module autodiff

import base.errors
import math

fn test_phase3_autodiff_interface_contracts() {
	if _ := (TapeConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := (GradientCheckConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	// Dual.abs preserves NaN instead of collapsing to (0, 0).
	nan_abs := dual(math.nan(), 1.0).abs()
	assert math.is_nan(nan_abs.val) && math.is_nan(nan_abs.deriv)
	// Dual.pow_const preserves parity sign for large exact-integer powers.
	p_big := math.ldexp(1.0, 54)
	r := dual_var(-1.0).pow_const(p_big) or {
		errors.destroy_error(err)
		assert false
		return
	}
	assert r.val == 1.0 && r.deriv == -p_big
}
