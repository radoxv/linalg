module main

import base.errors
import linalg.signal

fn run() ! {
	cfg := signal.FftConfig{
		len:            8
		sample_rate_hz: 1000.0
		direction:      .forward
		normalization:  .ortho
		nan_policy:     .reject
	}
	cfg.validate()!
	c := signal.complex(3.0, 4.0)
	assert c.abs() == 5.0
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('signal example failed')
		exit(1)
	}
}
