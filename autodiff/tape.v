module autodiff

import base.errors
import base.resources
import kernels
import memory
import tensor

// Var is an opaque stack handle referencing a recorded node on a specific Tape generation.
// Zero value Var{} is invalid (is_valid() == false). On a live Tape, stale handles after
// reset() or handles from a different Tape fail closed with err_invalid_handle; operating
// on a destroyed or zero-value Tape returns err_uninitialized (and grad() returns none).
pub struct Var {
	tape_id    u64
	generation u64
	idx        int
	valid      bool
}

// is_valid reports whether v was validly issued by a Tape.
pub fn (v Var) is_valid() bool {
	return v.valid
}

// index returns the 0-based node index (-1 if invalid).
pub fn (v Var) index() int {
	return if v.valid { v.idx } else { -1 }
}

// TapeConfig configures fixed node capacity and NaN handling for a reverse-mode Tape.
// Zero value TapeConfig{} fails closed.
pub struct TapeConfig {
pub:
	max_nodes  int
	nan_policy kernels.NanPolicy
}

// validate verifies max_nodes > 0, explicit nan_policy, and representable backing buffer capacity.
pub fn (c TapeConfig) validate() ! {
	if c.nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy in TapeConfig')
	}
	if c.max_nodes <= 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'max_nodes must be positive')
	}
	if !memory.check_array_metadata_cap(c.max_nodes, u64(sizeof(TapeNode))) {
		return errors.new_literal(err_overflow, .invalid_input, 'max_nodes overflows representable tape buffer')
	}
}

// strict_tape_config returns a validated TapeConfig with NanPolicy.reject.
pub fn strict_tape_config(max_nodes int) !TapeConfig {
	cfg := TapeConfig{
		max_nodes:  max_nodes
		nan_policy: .reject
	}
	cfg.validate()!
	return cfg
}

struct TapeNode {
	val   f64
	lhs   int
	rhs   int
	dlhs  f64
	drhs  f64
	arity u8
}

// Tape is a bounded, single-owner reverse-mode Wengert tape backed by memory.Buffer.
// Pre-allocates max_nodes upfront (0 reallocations during recording); call destroy()
// idempotently under -gc none. Calling reset() increments generation and invalidates
// all previously issued Var handles without reallocating.
pub struct Tape {
mut:
	id        u64
	gen       u64
	cfg       TapeConfig
	count     int
	nodes     memory.Buffer[TapeNode]
	adjoints  memory.Buffer[f64]
	has_grads bool
	valid     bool
}

// new_tape allocates a bounded reverse-mode Tape for cfg.
pub fn new_tape(cfg TapeConfig) !Tape {
	cfg.validate()!
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// new_tape_with_budget allocates a bounded reverse-mode Tape charging its buffers to budget.
pub fn new_tape_with_budget(cfg TapeConfig, mut budget resources.Budget) !Tape {
	_ = budget
	cfg.validate()!
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// is_valid reports whether t holds a live reverse-mode Tape.
pub fn (t &Tape) is_valid() bool {
	return t.valid
}

// len returns the number of recorded nodes (0 if uninitialized).
pub fn (t &Tape) len() int {
	return if t.valid { t.count } else { 0 }
}

// cap returns the fixed node capacity max_nodes (0 if uninitialized).
pub fn (t &Tape) cap() int {
	return if t.valid { t.cfg.max_nodes } else { 0 }
}

// generation returns the current handle generation counter (0 if uninitialized).
pub fn (t &Tape) generation() u64 {
	return if t.valid { t.gen } else { 0 }
}

// has_gradients reports whether a backward pass has populated adjoints since creation/reset/zero_grad.
pub fn (t &Tape) has_gradients() bool {
	return t.valid && t.has_grads
}

// param records a leaf parameter node on t.
pub fn (mut t Tape) param(value f64) !Var {
	_ = value
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// constant records a constant leaf node on t.
pub fn (mut t Tape) constant(value f64) !Var {
	_ = value
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// params_from_slice_into records values as leaf parameters into dst, returning values.len (error-atomic).
pub fn (mut t Tape) params_from_slice_into(values []f64, mut dst []Var) !int {
	_ = values
	_ = dst
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// params_from_tensor_into records a 1D CPU tensor.TensorView[f64] as leaf parameters into dst (error-atomic).
pub fn (mut t Tape) params_from_tensor_into(v tensor.TensorView[f64], mut dst []Var) !int {
	_ = v
	_ = dst
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// value returns the primal value stored at handle v.
pub fn (t &Tape) value(v Var) !f64 {
	_ = v
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// add records a + b on t.
pub fn (mut t Tape) add(a Var, b Var) !Var {
	_ = a
	_ = b
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// sub records a - b on t.
pub fn (mut t Tape) sub(a Var, b Var) !Var {
	_ = a
	_ = b
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// mul records a * b on t.
pub fn (mut t Tape) mul(a Var, b Var) !Var {
	_ = a
	_ = b
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// div records a / b on t, failing closed with err_domain_error if b == 0.
pub fn (mut t Tape) div(a Var, b Var) !Var {
	_ = a
	_ = b
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// pow records a^b on t, failing closed with err_domain_error if a <= 0.
pub fn (mut t Tape) pow(a Var, b Var) !Var {
	_ = a
	_ = b
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// neg records -a on t.
pub fn (mut t Tape) neg(a Var) !Var {
	_ = a
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// abs records |a| on t (documented subgradient 0.0 at 0.0).
pub fn (mut t Tape) abs(a Var) !Var {
	_ = a
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// square records a^2 on t.
pub fn (mut t Tape) square(a Var) !Var {
	_ = a
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// sqrt records sqrt(a) on t, failing closed with err_domain_error if a <= 0.
pub fn (mut t Tape) sqrt(a Var) !Var {
	_ = a
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// exp records exp(a) on t.
pub fn (mut t Tape) exp(a Var) !Var {
	_ = a
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// ln records ln(a) on t, failing closed with err_domain_error if a <= 0.
pub fn (mut t Tape) ln(a Var) !Var {
	_ = a
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// pow_const records a^p on t with explicit domain validation.
pub fn (mut t Tape) pow_const(a Var, p f64) !Var {
	_ = a
	_ = p
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// sin records sin(a) on t.
pub fn (mut t Tape) sin(a Var) !Var {
	_ = a
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// cos records cos(a) on t.
pub fn (mut t Tape) cos(a Var) !Var {
	_ = a
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// tanh records tanh(a) on t.
pub fn (mut t Tape) tanh(a Var) !Var {
	_ = a
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// sigmoid records 1 / (1 + exp(-a)) on t.
pub fn (mut t Tape) sigmoid(a Var) !Var {
	_ = a
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// scale records c * a on t.
pub fn (mut t Tape) scale(a Var, c f64) !Var {
	_ = a
	_ = c
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// add_const records a + c on t.
pub fn (mut t Tape) add_const(a Var, c f64) !Var {
	_ = a
	_ = c
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// sum records sum_i vars[i] on t (error-atomic on handle/capacity error).
pub fn (mut t Tape) sum(vars []Var) !Var {
	_ = vars
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// dot records sum_i a[i] * b[i] on t (error-atomic on length/handle/capacity error).
pub fn (mut t Tape) dot(a []Var, b []Var) !Var {
	_ = a
	_ = b
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// squared_norm records sum_i a[i]^2 on t (error-atomic).
pub fn (mut t Tape) squared_norm(a []Var) !Var {
	_ = a
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// matvec_into records dst = a * x for constant 2D CPU tensor.TensorView[f64] a and
// differentiable Var vector x (error-atomic: checks capacity before mutating t or dst).
pub fn (mut t Tape) matvec_into(a tensor.TensorView[f64], x []Var, mut dst []Var) ! {
	_ = a
	_ = x
	_ = dst
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// zero_grad clears all accumulated adjoints while keeping recorded nodes and generation.
pub fn (mut t Tape) zero_grad() ! {
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	t.adjoints.fill(0.0) or { return translate_memory_error(err) }
	t.has_grads = false
}

// backward resets adjoints and executes a reverse-mode sweep seeded with 1.0 at loss.
// Error-atomic: if non-finite adjoints occur under .reject, previous adjoints and
// has_gradients() state remain unchanged.
pub fn (mut t Tape) backward(loss Var) ! {
	_ = loss
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// backward_accumulate computes a fresh local reverse-mode sweep seeded with seed at loss,
// validates finiteness under nan_policy, and only on success adds the sweep contribution
// onto existing adjoints (never double-counting previously accumulated intermediate adjoints).
pub fn (mut t Tape) backward_accumulate(loss Var, seed f64) ! {
	_ = loss
	_ = seed
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// grad returns the accumulated adjoint d(loss)/d(v), or none if t is uninitialized/destroyed,
// v is invalid/stale/cross-tape, or no backward pass has completed since creation, reset,
// node append, or zero_grad.
pub fn (t &Tape) grad(v Var) ?f64 {
	if !t.valid || !t.has_grads || !v.valid {
		return none
	}
	if v.tape_id != t.id || v.generation != t.gen || v.idx < 0 || v.idx >= t.count {
		return none
	}
	g := t.adjoints.at(v.idx) or {
		errors.destroy_error(err)
		return none
	}
	return g
}

// copy_grads_into copies gradients for vars into dst (canonical receiver + mut dst ordering).
// Fails closed with err_no_gradients if !has_gradients(). Error-atomic.
pub fn (t &Tape) copy_grads_into(mut dst []f64, vars []Var) !int {
	_ = dst
	_ = vars
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// copy_grads_tensor_into copies gradients for vars into 1D CPU TensorMutView[f64] dst
// (canonical receiver + mut dst ordering and terminal _into suffix). Error-atomic.
pub fn (t &Tape) copy_grads_tensor_into(mut dst tensor.TensorMutView[f64], vars []Var) !int {
	_ = dst
	_ = vars
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// reset clears recorded nodes and adjoints and increments generation, invalidating
// all previously issued Var handles without reallocating backing buffers.
pub fn (mut t Tape) reset() {
	if !t.valid {
		return
	}
	t.count = 0
	t.gen++
	t.has_grads = false
	t.adjoints.fill(0.0) or { errors.destroy_error(err) }
}

// destroy releases owned tape storage idempotently (safe on zero or partially initialized values).
pub fn (mut t Tape) destroy() {
	t.nodes.destroy()
	t.adjoints.destroy()
	t = Tape{}
}
