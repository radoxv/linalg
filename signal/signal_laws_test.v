module signal

fn test_phase3_signal_laws_shell() {
	c := complex(3.0, 4.0)
	assert c.abs() == 5.0
	assert c.conj().im == -4.0
}
