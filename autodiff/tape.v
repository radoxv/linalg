module autodiff

import base.errors
import base.resources
import kernels
import math
import memory
import sync.stdatomic
import tensor

struct TapeIdCounter {
mut:
	next u64 = 1
}

const tape_id_counter = TapeIdCounter{}

fn next_tape_id() !u64 {
	ptr := unsafe { &u64(&tape_id_counter.next) }
	for {
		cur := stdatomic.load_u64(ptr)
		if cur == max_u64 {
			return errors.new_literal(err_overflow, .invalid_input, 'Tape id overflow')
		}
		if stdatomic.compare_and_swap_u64(ptr, cur, cur + 1) {
			return cur
		}
	}
	return 0
}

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
	has_accum bool
	valid     bool
}

// new_tape allocates a bounded reverse-mode Tape for cfg.
pub fn new_tape(cfg TapeConfig) !Tape {
	cfg.validate()!
	tid := next_tape_id()!
	mut t := Tape{
		id:  tid
		gen: 1
		cfg: cfg
	}
	mut ok := false
	defer {
		if !ok {
			t.destroy()
		}
	}
	t.nodes = memory.buffer[TapeNode](cfg.max_nodes) or { return translate_memory_error(err) }
	t.adjoints = memory.buffer[f64](cfg.max_nodes) or { return translate_memory_error(err) }
	t.valid = true
	ok = true
	return t
}

// new_tape_with_budget allocates a bounded reverse-mode Tape charging its buffers to budget.
pub fn new_tape_with_budget(cfg TapeConfig, mut budget resources.Budget) !Tape {
	cfg.validate()!
	if budget.is_closed() {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'budget is closed')
	}
	tid := next_tape_id()!
	mut t := Tape{
		id:  tid
		gen: 1
		cfg: cfg
	}
	mut ok := false
	defer {
		if !ok {
			t.destroy()
		}
	}
	t.nodes = memory.buffer_with_budget[TapeNode](cfg.max_nodes, mut budget) or {
		return translate_memory_error(err)
	}
	t.adjoints = memory.buffer_with_budget[f64](cfg.max_nodes, mut budget) or {
		return translate_memory_error(err)
	}
	t.valid = true
	ok = true
	return t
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

fn (t &Tape) validate_var(v Var) !TapeNode {
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	if !v.valid || v.tape_id != t.id || v.generation != t.gen || v.idx < 0 || v.idx >= t.count {
		return errors.new_literal(err_invalid_handle, .invalid_input, 'invalid, stale, or cross-tape Var handle')
	}
	return t.nodes.at(v.idx) or { return translate_memory_error(err) }
}

fn (mut t Tape) push_node(node TapeNode) !Var {
	if t.cfg.nan_policy == .reject {
		if !math.is_finite(node.val) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite node value under reject policy')
		}
		if node.arity >= 1 && !math.is_finite(node.dlhs) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite local derivative under reject policy')
		}
		if node.arity == 2 && !math.is_finite(node.drhs) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite local derivative under reject policy')
		}
	}
	if t.count >= t.cfg.max_nodes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'tape max_nodes capacity exceeded')
	}
	idx := t.count
	t.nodes.set(idx, node) or { return translate_memory_error(err) }
	t.adjoints.set(idx, 0.0) or { return translate_memory_error(err) }
	t.count = idx + 1
	t.has_grads = false
	return Var{
		tape_id:    t.id
		generation: t.gen
		idx:        idx
		valid:      true
	}
}

// param records a leaf parameter node on t.
pub fn (mut t Tape) param(value f64) !Var {
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return t.push_node(TapeNode{
		val:   value
		lhs:   -1
		rhs:   -1
		dlhs:  0.0
		drhs:  0.0
		arity: 0
	})
}

// constant records a constant leaf node on t.
pub fn (mut t Tape) constant(value f64) !Var {
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	return t.push_node(TapeNode{
		val:   value
		lhs:   -1
		rhs:   -1
		dlhs:  0.0
		drhs:  0.0
		arity: 0
	})
}

// params_from_slice_into records values as leaf parameters into dst, returning values.len (error-atomic).
pub fn (mut t Tape) params_from_slice_into(values []f64, mut dst []Var) !int {
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	if values.len != dst.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'values and dst length mismatch')
	}
	if values.len == 0 {
		return 0
	}
	if t.cfg.nan_policy == .reject {
		for v in values {
			if !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite parameter value under reject policy')
			}
		}
	}
	if t.cfg.max_nodes - t.count < values.len {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'tape max_nodes capacity exceeded')
	}
	for i := 0; i < values.len; i++ {
		dst[i] = t.push_node(TapeNode{
			val:   values[i]
			lhs:   -1
			rhs:   -1
			dlhs:  0.0
			drhs:  0.0
			arity: 0
		})!
	}
	return values.len
}

// params_from_tensor_into records a 1D CPU tensor.TensorView[f64] as leaf parameters into dst (error-atomic).
pub fn (mut t Tape) params_from_tensor_into(v tensor.TensorView[f64], mut dst []Var) !int {
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized tensor view')
	}
	if !v.device().is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU tensor view unsupported')
	}
	if v.rank() != 1 {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'params_from_tensor_into expects 1D tensor view')
	}
	n64 := v.shape().dim(0) or { return translate_tensor_error(err) }
	if n64 != i64(dst.len) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'tensor dimension does not match dst length')
	}
	if n64 == 0 {
		return 0
	}
	n := int(n64)
	if t.cfg.nan_policy == .reject {
		for i := 0; i < n; i++ {
			val := v.at_1d(i64(i)) or { return translate_tensor_error(err) }
			if !math.is_finite(val) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite tensor parameter under reject policy')
			}
		}
	}
	if t.cfg.max_nodes - t.count < n {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'tape max_nodes capacity exceeded')
	}
	for i := 0; i < n; i++ {
		val := v.at_1d(i64(i)) or { return translate_tensor_error(err) }
		dst[i] = t.push_node(TapeNode{
			val:   val
			lhs:   -1
			rhs:   -1
			dlhs:  0.0
			drhs:  0.0
			arity: 0
		})!
	}
	return n
}

// value returns the primal value stored at handle v.
pub fn (t &Tape) value(v Var) !f64 {
	node := t.validate_var(v)!
	return node.val
}

// add records a + b on t.
pub fn (mut t Tape) add(a Var, b Var) !Var {
	na := t.validate_var(a)!
	nb := t.validate_var(b)!
	return t.push_node(TapeNode{
		val:   na.val + nb.val
		lhs:   a.idx
		rhs:   b.idx
		dlhs:  1.0
		drhs:  1.0
		arity: 2
	})
}

// sub records a - b on t.
pub fn (mut t Tape) sub(a Var, b Var) !Var {
	na := t.validate_var(a)!
	nb := t.validate_var(b)!
	return t.push_node(TapeNode{
		val:   na.val - nb.val
		lhs:   a.idx
		rhs:   b.idx
		dlhs:  1.0
		drhs:  -1.0
		arity: 2
	})
}

// mul records a * b on t.
pub fn (mut t Tape) mul(a Var, b Var) !Var {
	na := t.validate_var(a)!
	nb := t.validate_var(b)!
	return t.push_node(TapeNode{
		val:   na.val * nb.val
		lhs:   a.idx
		rhs:   b.idx
		dlhs:  nb.val
		drhs:  na.val
		arity: 2
	})
}

// div records a / b on t, failing closed with err_domain_error if b == 0.
pub fn (mut t Tape) div(a Var, b Var) !Var {
	na := t.validate_var(a)!
	nb := t.validate_var(b)!
	if nb.val == 0.0 {
		return errors.new_literal(err_domain_error, .invalid_input, 'division by zero in Tape.div')
	}
	q := na.val / nb.val
	return t.push_node(TapeNode{
		val:   q
		lhs:   a.idx
		rhs:   b.idx
		dlhs:  1.0 / nb.val
		drhs:  -q / nb.val
		arity: 2
	})
}

// pow records a^b on t, failing closed with err_domain_error if a <= 0.
pub fn (mut t Tape) pow(a Var, b Var) !Var {
	na := t.validate_var(a)!
	nb := t.validate_var(b)!
	if na.val <= 0.0 {
		return errors.new_literal(err_domain_error, .invalid_input, 'Tape.pow requires base > 0')
	}
	v := math.pow(na.val, nb.val)
	ln_a := math.log(na.val)
	dlhs := if math.is_finite(v) && v != 0.0 {
		nb.val * (v / na.val)
	} else {
		nb.val * math.pow(na.val, nb.val - 1.0)
	}
	return t.push_node(TapeNode{
		val:   v
		lhs:   a.idx
		rhs:   b.idx
		dlhs:  dlhs
		drhs:  v * ln_a
		arity: 2
	})
}

// neg records -a on t.
pub fn (mut t Tape) neg(a Var) !Var {
	na := t.validate_var(a)!
	return t.push_node(TapeNode{
		val:   -na.val
		lhs:   a.idx
		rhs:   -1
		dlhs:  -1.0
		drhs:  0.0
		arity: 1
	})
}

// abs records |a| on t (documented subgradient 0.0 at 0.0).
pub fn (mut t Tape) abs(a Var) !Var {
	na := t.validate_var(a)!
	if math.is_nan(na.val) {
		return t.push_node(TapeNode{
			val:   na.val
			lhs:   a.idx
			rhs:   -1
			dlhs:  math.nan()
			drhs:  0.0
			arity: 1
		})
	}
	val := if na.val > 0.0 {
		na.val
	} else if na.val < 0.0 {
		-na.val
	} else {
		0.0
	}
	dlhs := if na.val > 0.0 {
		1.0
	} else if na.val < 0.0 {
		-1.0
	} else {
		0.0
	}
	return t.push_node(TapeNode{
		val:   val
		lhs:   a.idx
		rhs:   -1
		dlhs:  dlhs
		drhs:  0.0
		arity: 1
	})
}

// square records a^2 on t.
pub fn (mut t Tape) square(a Var) !Var {
	na := t.validate_var(a)!
	return t.push_node(TapeNode{
		val:   na.val * na.val
		lhs:   a.idx
		rhs:   -1
		dlhs:  2.0 * na.val
		drhs:  0.0
		arity: 1
	})
}

// sqrt records sqrt(a) on t, failing closed with err_domain_error if a <= 0.
pub fn (mut t Tape) sqrt(a Var) !Var {
	na := t.validate_var(a)!
	if na.val <= 0.0 {
		return errors.new_literal(err_domain_error, .invalid_input, 'Tape.sqrt requires val > 0 for finite derivative')
	}
	s := math.sqrt(na.val)
	return t.push_node(TapeNode{
		val:   s
		lhs:   a.idx
		rhs:   -1
		dlhs:  1.0 / (2.0 * s)
		drhs:  0.0
		arity: 1
	})
}

// exp records exp(a) on t.
pub fn (mut t Tape) exp(a Var) !Var {
	na := t.validate_var(a)!
	e := math.exp(na.val)
	return t.push_node(TapeNode{
		val:   e
		lhs:   a.idx
		rhs:   -1
		dlhs:  e
		drhs:  0.0
		arity: 1
	})
}

// ln records ln(a) on t, failing closed with err_domain_error if a <= 0.
pub fn (mut t Tape) ln(a Var) !Var {
	na := t.validate_var(a)!
	if na.val <= 0.0 {
		return errors.new_literal(err_domain_error, .invalid_input, 'Tape.ln requires val > 0')
	}
	return t.push_node(TapeNode{
		val:   math.log(na.val)
		lhs:   a.idx
		rhs:   -1
		dlhs:  1.0 / na.val
		drhs:  0.0
		arity: 1
	})
}

// pow_const records a^p on t with explicit domain validation.
pub fn (mut t Tape) pow_const(a Var, p f64) !Var {
	na := t.validate_var(a)!
	if !math.is_finite(p) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'exponent must be finite')
	}
	if na.val < 0.0 && p != math.trunc(p) {
		return errors.new_literal(err_domain_error, .invalid_input, 'negative base with non-integer exponent')
	}
	if na.val == 0.0 && p < 1.0 && p != 0.0 {
		return errors.new_literal(err_domain_error, .invalid_input, 'singular derivative for 0^p with p < 1')
	}
	if p == 0.0 {
		return t.push_node(TapeNode{
			val:   1.0
			lhs:   a.idx
			rhs:   -1
			dlhs:  0.0
			drhs:  0.0
			arity: 1
		})
	}
	if p == 1.0 {
		return t.push_node(TapeNode{
			val:   na.val
			lhs:   a.idx
			rhs:   -1
			dlhs:  1.0
			drhs:  0.0
			arity: 1
		})
	}
	v := math.pow(na.val, p)
	mut dv := 0.0
	if na.val != 0.0 {
		if math.is_finite(v) && v != 0.0 {
			dv = p * (v / na.val)
		} else {
			dv = p * math.pow(na.val, p - 1.0)
		}
	}
	return t.push_node(TapeNode{
		val:   v
		lhs:   a.idx
		rhs:   -1
		dlhs:  dv
		drhs:  0.0
		arity: 1
	})
}

// sin records sin(a) on t.
pub fn (mut t Tape) sin(a Var) !Var {
	na := t.validate_var(a)!
	return t.push_node(TapeNode{
		val:   math.sin(na.val)
		lhs:   a.idx
		rhs:   -1
		dlhs:  math.cos(na.val)
		drhs:  0.0
		arity: 1
	})
}

// cos records cos(a) on t.
pub fn (mut t Tape) cos(a Var) !Var {
	na := t.validate_var(a)!
	return t.push_node(TapeNode{
		val:   math.cos(na.val)
		lhs:   a.idx
		rhs:   -1
		dlhs:  -math.sin(na.val)
		drhs:  0.0
		arity: 1
	})
}

// tanh records tanh(a) on t with cancellation-free local derivative for large |a|.
pub fn (mut t Tape) tanh(a Var) !Var {
	na := t.validate_var(a)!
	th := math.tanh(na.val)
	dt := if math.abs(na.val) <= 1.0 {
		1.0 - th * th
	} else {
		e2 := math.exp(-2.0 * math.abs(na.val))
		denom := 1.0 + e2
		4.0 * e2 / (denom * denom)
	}
	return t.push_node(TapeNode{
		val:   th
		lhs:   a.idx
		rhs:   -1
		dlhs:  dt
		drhs:  0.0
		arity: 1
	})
}

// sigmoid records 1 / (1 + exp(-a)) on t with cancellation-free local derivative.
pub fn (mut t Tape) sigmoid(a Var) !Var {
	na := t.validate_var(a)!
	e_neg := math.exp(-math.abs(na.val))
	denom := 1.0 + e_neg
	s := if na.val >= 0.0 {
		1.0 / denom
	} else {
		e_neg / denom
	}
	ds := e_neg / (denom * denom)
	return t.push_node(TapeNode{
		val:   s
		lhs:   a.idx
		rhs:   -1
		dlhs:  ds
		drhs:  0.0
		arity: 1
	})
}

// scale records c * a on t.
pub fn (mut t Tape) scale(a Var, c f64) !Var {
	na := t.validate_var(a)!
	if t.cfg.nan_policy == .reject && !math.is_finite(c) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite scale factor under reject policy')
	}
	return t.push_node(TapeNode{
		val:   na.val * c
		lhs:   a.idx
		rhs:   -1
		dlhs:  c
		drhs:  0.0
		arity: 1
	})
}

// add_const records a + c on t.
pub fn (mut t Tape) add_const(a Var, c f64) !Var {
	na := t.validate_var(a)!
	if t.cfg.nan_policy == .reject && !math.is_finite(c) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite constant offset under reject policy')
	}
	return t.push_node(TapeNode{
		val:   na.val + c
		lhs:   a.idx
		rhs:   -1
		dlhs:  1.0
		drhs:  0.0
		arity: 1
	})
}

// sum records sum_i vars[i] on t (error-atomic on handle/capacity error).
pub fn (mut t Tape) sum(vars []Var) !Var {
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	if vars.len == 0 {
		return t.constant(0.0)
	}
	for v in vars {
		_ = t.validate_var(v)!
	}
	if vars.len == 1 {
		return vars[0]
	}
	if t.cfg.max_nodes - t.count < vars.len - 1 {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'tape max_nodes capacity exceeded')
	}
	orig_count := t.count
	orig_has_grads := t.has_grads
	mut acc := vars[0]
	for i := 1; i < vars.len; i++ {
		acc = t.add(acc, vars[i]) or {
			t.count = orig_count
			t.has_grads = orig_has_grads
			return err
		}
	}
	return acc
}

// dot records sum_i a[i] * b[i] on t (error-atomic on length/handle/capacity error).
pub fn (mut t Tape) dot(a []Var, b []Var) !Var {
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	if a.len != b.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'dot input slice length mismatch')
	}
	if a.len == 0 {
		return t.constant(0.0)
	}
	for i := 0; i < a.len; i++ {
		_ = t.validate_var(a[i])!
		_ = t.validate_var(b[i])!
	}
	needed := memory.checked_mul_u64(u64(a.len), 2) or { return translate_memory_error(err) } - 1
	if needed > u64(t.cfg.max_nodes - t.count) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'tape max_nodes capacity exceeded')
	}
	orig_count := t.count
	orig_has_grads := t.has_grads
	mut acc := t.mul(a[0], b[0]) or {
		t.count = orig_count
		t.has_grads = orig_has_grads
		return err
	}
	for i := 1; i < a.len; i++ {
		prod := t.mul(a[i], b[i]) or {
			t.count = orig_count
			t.has_grads = orig_has_grads
			return err
		}
		acc = t.add(acc, prod) or {
			t.count = orig_count
			t.has_grads = orig_has_grads
			return err
		}
	}
	return acc
}

// squared_norm records sum_i a[i]^2 on t (error-atomic).
pub fn (mut t Tape) squared_norm(a []Var) !Var {
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	if a.len == 0 {
		return t.constant(0.0)
	}
	for v in a {
		_ = t.validate_var(v)!
	}
	needed := memory.checked_mul_u64(u64(a.len), 2) or { return translate_memory_error(err) } - 1
	if needed > u64(t.cfg.max_nodes - t.count) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'tape max_nodes capacity exceeded')
	}
	orig_count := t.count
	orig_has_grads := t.has_grads
	mut acc := t.square(a[0]) or {
		t.count = orig_count
		t.has_grads = orig_has_grads
		return err
	}
	for i := 1; i < a.len; i++ {
		sq := t.square(a[i]) or {
			t.count = orig_count
			t.has_grads = orig_has_grads
			return err
		}
		acc = t.add(acc, sq) or {
			t.count = orig_count
			t.has_grads = orig_has_grads
			return err
		}
	}
	return acc
}

// matvec_into records dst = a * x for constant 2D CPU tensor.TensorView[f64] a and
// differentiable Var vector x (error-atomic: checks capacity before mutating t or dst).
pub fn (mut t Tape) matvec_into(a tensor.TensorView[f64], x []Var, mut dst []Var) ! {
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	if !a.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized matrix view')
	}
	if !a.device().is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU matrix view unsupported')
	}
	if a.rank() != 2 {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'matvec_into expects 2D matrix view')
	}
	rows64 := a.shape().dim(0) or { return translate_tensor_error(err) }
	cols64 := a.shape().dim(1) or { return translate_tensor_error(err) }
	if i64(x.len) != cols64 || i64(dst.len) != rows64 {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'matvec_into matrix and vector shape mismatch')
	}
	for v in x {
		_ = t.validate_var(v)!
	}
	rows := int(rows64)
	cols := int(cols64)
	if t.cfg.nan_policy == .reject {
		for r := 0; r < rows; r++ {
			for c := 0; c < cols; c++ {
				val := a.at_2d(i64(r), i64(c)) or { return translate_tensor_error(err) }
				if !math.is_finite(val) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite matrix entry under reject policy')
				}
			}
		}
	}
	if rows == 0 {
		return
	}
	per_row := if cols == 0 {
		u64(1)
	} else {
		memory.checked_mul_u64(u64(cols), 2) or { return translate_memory_error(err) } - 1
	}
	required := memory.checked_mul_u64(u64(rows), per_row) or { return translate_memory_error(err) }
	if required > u64(t.cfg.max_nodes - t.count) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'tape max_nodes capacity exceeded')
	}
	mut staged := []Var{len: rows}
	defer {
		unsafe { staged.free() }
	}
	orig_count := t.count
	orig_has_grads := t.has_grads
	for r := 0; r < rows; r++ {
		if cols == 0 {
			staged[r] = t.constant(0.0) or {
				t.count = orig_count
				t.has_grads = orig_has_grads
				return err
			}
			continue
		}
		a0 := a.at_2d(i64(r), 0) or {
			t.count = orig_count
			t.has_grads = orig_has_grads
			return translate_tensor_error(err)
		}
		mut acc := t.scale(x[0], a0) or {
			t.count = orig_count
			t.has_grads = orig_has_grads
			return err
		}
		for c := 1; c < cols; c++ {
			ac := a.at_2d(i64(r), i64(c)) or {
				t.count = orig_count
				t.has_grads = orig_has_grads
				return translate_tensor_error(err)
			}
			term := t.scale(x[c], ac) or {
				t.count = orig_count
				t.has_grads = orig_has_grads
				return err
			}
			acc = t.add(acc, term) or {
				t.count = orig_count
				t.has_grads = orig_has_grads
				return err
			}
		}
		staged[r] = acc
	}
	for r := 0; r < rows; r++ {
		dst[r] = staged[r]
	}
}

// zero_grad clears all accumulated adjoints while keeping recorded nodes and generation.
pub fn (mut t Tape) zero_grad() ! {
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	t.adjoints.fill(0.0) or { return translate_memory_error(err) }
	t.has_grads = false
	t.has_accum = false
}

fn (t &Tape) compute_sweep_into(loss Var, seed f64, mut sweep []f64) ! {
	// Track structural reachability from loss so disconnected nodes (e.g. discarded
	// scale(x, +Inf) under .propagate) never inject 0 * Inf = NaN into shared parents.
	mut active := []bool{len: loss.idx + 1}
	defer {
		unsafe { active.free() }
	}
	sweep[loss.idx] = seed
	active[loss.idx] = true
	for i := loss.idx; i >= 0; i-- {
		if !active[i] {
			continue
		}
		adj := sweep[i]
		if t.cfg.nan_policy == .reject {
			if !math.is_finite(adj) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite adjoint under reject policy')
			}
			if adj == 0.0 {
				continue
			}
		}
		node := t.nodes.at(i) or { return translate_memory_error(err) }
		if node.arity == 1 {
			active[node.lhs] = true
			contrib := adj * node.dlhs
			next := sweep[node.lhs] + contrib
			if t.cfg.nan_policy == .reject && (!math.is_finite(contrib) || !math.is_finite(next)) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite adjoint accumulation under reject policy')
			}
			sweep[node.lhs] = next
		} else if node.arity == 2 {
			active[node.lhs] = true
			active[node.rhs] = true
			c1 := adj * node.dlhs
			n1 := sweep[node.lhs] + c1
			if t.cfg.nan_policy == .reject && (!math.is_finite(c1) || !math.is_finite(n1)) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite adjoint accumulation under reject policy')
			}
			sweep[node.lhs] = n1
			c2 := adj * node.drhs
			n2 := sweep[node.rhs] + c2
			if t.cfg.nan_policy == .reject && (!math.is_finite(c2) || !math.is_finite(n2)) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite adjoint accumulation under reject policy')
			}
			sweep[node.rhs] = n2
		}
	}
}

// backward resets adjoints and executes a reverse-mode sweep seeded with 1.0 at loss.
// Error-atomic: if non-finite adjoints occur under .reject, previous adjoints and
// has_gradients() state remain unchanged.
pub fn (mut t Tape) backward(loss Var) ! {
	_ = t.validate_var(loss)!
	mut sweep := []f64{len: loss.idx + 1}
	defer {
		unsafe { sweep.free() }
	}
	t.compute_sweep_into(loss, 1.0, mut sweep)!
	for i := 0; i < sweep.len; i++ {
		t.adjoints.set(i, sweep[i]) or { return translate_memory_error(err) }
	}
	for i := sweep.len; i < t.count; i++ {
		t.adjoints.set(i, 0.0) or { return translate_memory_error(err) }
	}
	t.has_grads = true
	t.has_accum = true
}

// backward_accumulate computes a fresh local reverse-mode sweep seeded with seed at loss,
// validates finiteness under nan_policy, and only on success adds the sweep contribution
// onto existing adjoints (never double-counting previously accumulated intermediate adjoints).
pub fn (mut t Tape) backward_accumulate(loss Var, seed f64) ! {
	_ = t.validate_var(loss)!
	if t.cfg.nan_policy == .reject && !math.is_finite(seed) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite seed under reject policy')
	}
	mut sweep := []f64{len: loss.idx + 1}
	defer {
		unsafe { sweep.free() }
	}
	t.compute_sweep_into(loss, seed, mut sweep)!
	if t.has_accum {
		mut merged := []f64{len: sweep.len}
		defer {
			unsafe { merged.free() }
		}
		for i := 0; i < sweep.len; i++ {
			prev := t.adjoints.at(i) or { return translate_memory_error(err) }
			sum_val := prev + sweep[i]
			if t.cfg.nan_policy == .reject && !math.is_finite(sum_val) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite accumulated adjoint under reject policy')
			}
			merged[i] = sum_val
		}
		for i := 0; i < merged.len; i++ {
			t.adjoints.set(i, merged[i]) or { return translate_memory_error(err) }
		}
		t.has_grads = true
	} else {
		for i := 0; i < sweep.len; i++ {
			t.adjoints.set(i, sweep[i]) or { return translate_memory_error(err) }
		}
		for i := sweep.len; i < t.count; i++ {
			t.adjoints.set(i, 0.0) or { return translate_memory_error(err) }
		}
		t.has_grads = true
		t.has_accum = true
	}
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
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	if !t.has_grads {
		return errors.new_literal(err_no_gradients, .invalid_input, 'no gradients computed on Tape')
	}
	if dst.len != vars.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'dst and vars length mismatch')
	}
	for v in vars {
		_ = t.validate_var(v)!
	}
	for i := 0; i < vars.len; i++ {
		dst[i] = t.adjoints.at(vars[i].idx) or { return translate_memory_error(err) }
	}
	return vars.len
}

// copy_grads_tensor_into copies gradients for vars into 1D CPU TensorMutView[f64] dst
// (canonical receiver + mut dst ordering and terminal _into suffix). Error-atomic.
pub fn (t &Tape) copy_grads_tensor_into(mut dst tensor.TensorMutView[f64], vars []Var) !int {
	if !t.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Tape')
	}
	if !dst.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized destination tensor view')
	}
	if !dst.device().is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU destination tensor view unsupported')
	}
	if dst.rank() != 1 {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'copy_grads_tensor_into expects 1D tensor view')
	}
	n64 := dst.shape().dim(0) or { return translate_tensor_error(err) }
	if n64 != i64(vars.len) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'destination tensor dimension does not match vars length')
	}
	if !t.has_grads {
		return errors.new_literal(err_no_gradients, .invalid_input, 'no gradients computed on Tape')
	}
	for v in vars {
		_ = t.validate_var(v)!
	}
	for i := 0; i < vars.len; i++ {
		g := t.adjoints.at(vars[i].idx) or { return translate_memory_error(err) }
		dst.set_1d(i64(i), g) or { return translate_tensor_error(err) }
	}
	return vars.len
}

// reset clears recorded nodes and adjoints and increments generation, invalidating
// all previously issued Var handles without reallocating backing buffers.
pub fn (mut t Tape) reset() {
	if !t.valid {
		return
	}
	t.count = 0
	t.gen++
	if t.gen == 0 {
		t.gen = 1
	}
	t.has_grads = false
	t.has_accum = false
	t.adjoints.fill(0.0) or { errors.destroy_error(err) }
}

// destroy releases owned tape storage idempotently (safe on zero or partially initialized values).
pub fn (mut t Tape) destroy() {
	t.nodes.destroy()
	t.adjoints.destroy()
	t = Tape{}
}
