module optimize

import base.errors

fn test_phase3_optimize_interface_contracts() {
	if _ := (ProblemLimits{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_limit
		errors.destroy_error(err)
	}
	if _ := (LpSolverConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_limit
		errors.destroy_error(err)
	}
	if _ := (ContinuousConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
}
