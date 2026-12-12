module linalg

import base.errors

fn test_phase3_linalg_interface_contracts() {
	assert version == '0.1.0'
	strict := strict_factor_config()
	strict.validate() or {
		errors.destroy_error(err)
		assert false
	}
	if _ := (FactorConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := (GemmConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
}
