module signal

import base.errors

fn test_phase3_signal_interface_contracts() {
	if _ := (FftConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := (FirConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := (IirConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := (ResamplerConfig{}).validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	// Verify Schur-Cohn stability enforcement directly inside IirConfig.validate().
	b := [1.0]
	defer {
		unsafe { b.free() }
	}
	a_stable := [1.0, -0.5]
	defer {
		unsafe { a_stable.free() }
	}
	(IirConfig{
		sample_rate_hz:   1000.0
		b:                b
		a:                a_stable
		stability_margin: 0.25
		nan_policy:       .reject
	}).validate() or {
		errors.destroy_error(err)
		assert false
	}
	a_unstable := [1.0, -1.0]
	defer {
		unsafe { a_unstable.free() }
	}
	if _ := (IirConfig{
		sample_rate_hz:   1000.0
		b:                b
		a:                a_unstable
		stability_margin: 0.25
		nan_policy:       .reject
	}).validate()
	{
		assert false
	} else {
		assert errors.code_of(err) == err_unstable_filter
		errors.destroy_error(err)
	}
}
