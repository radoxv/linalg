module autodiff

import base.errors
import kernels
import math

// Dual represents a forward-mode dual number val + deriv * eps (eps^2 = 0).
pub struct Dual {
pub:
	val   f64
	deriv f64
}

// dual constructs a Dual value with explicit primal val and tangent deriv.
pub fn dual(val f64, deriv f64) Dual {
	return Dual{
		val:   val
		deriv: deriv
	}
}

// dual_const constructs a constant Dual (deriv == 0.0).
pub fn dual_const(val f64) Dual {
	return Dual{
		val:   val
		deriv: 0.0
	}
}

// dual_var constructs an independent variable Dual (deriv == 1.0).
pub fn dual_var(val f64) Dual {
	return Dual{
		val:   val
		deriv: 1.0
	}
}

// is_finite reports whether both val and deriv are finite IEEE-754 numbers.
pub fn (d Dual) is_finite() bool {
	return math.is_finite(d.val) && math.is_finite(d.deriv)
}

// add returns d + other.
pub fn (d Dual) add(other Dual) Dual {
	return Dual{
		val:   d.val + other.val
		deriv: d.deriv + other.deriv
	}
}

// sub returns d - other.
pub fn (d Dual) sub(other Dual) Dual {
	return Dual{
		val:   d.val - other.val
		deriv: d.deriv - other.deriv
	}
}

// mul returns d * other.
pub fn (d Dual) mul(other Dual) Dual {
	return Dual{
		val:   d.val * other.val
		deriv: d.deriv * other.val + d.val * other.deriv
	}
}

// neg returns -d.
pub fn (d Dual) neg() Dual {
	return Dual{
		val:   -d.val
		deriv: -d.deriv
	}
}

// scale multiplies d by constant factor.
pub fn (d Dual) scale(factor f64) Dual {
	return Dual{
		val:   d.val * factor
		deriv: d.deriv * factor
	}
}

// add_const adds a constant offset to d.
pub fn (d Dual) add_const(c f64) Dual {
	return Dual{
		val:   d.val + c
		deriv: d.deriv
	}
}

// square returns d^2.
pub fn (d Dual) square() Dual {
	return Dual{
		val:   d.val * d.val
		deriv: 2.0 * d.val * d.deriv
	}
}

// abs returns |d| with documented subgradient 0.0 at val == 0.0.
// Preserves NaN rather than collapsing NaN to (0.0, 0.0).
pub fn (d Dual) abs() Dual {
	if math.is_nan(d.val) {
		return Dual{
			val:   d.val
			deriv: math.nan()
		}
	}
	if d.val > 0.0 {
		return Dual{
			val:   d.val
			deriv: d.deriv
		}
	}
	if d.val < 0.0 {
		return Dual{
			val:   -d.val
			deriv: -d.deriv
		}
	}
	return Dual{
		val:   0.0
		deriv: 0.0
	}
}

// exp returns e^d.
pub fn (d Dual) exp() Dual {
	e := math.exp(d.val)
	return Dual{
		val:   e
		deriv: e * d.deriv
	}
}

// sin returns sin(d).
pub fn (d Dual) sin() Dual {
	return Dual{
		val:   math.sin(d.val)
		deriv: math.cos(d.val) * d.deriv
	}
}

// cos returns cos(d).
pub fn (d Dual) cos() Dual {
	return Dual{
		val:   math.cos(d.val)
		deriv: -math.sin(d.val) * d.deriv
	}
}

// tanh returns tanh(d) with cancellation-free derivative for large |val|.
pub fn (d Dual) tanh() Dual {
	t := math.tanh(d.val)
	dt := if math.abs(d.val) <= 1.0 {
		1.0 - t * t
	} else {
		e2 := math.exp(-2.0 * math.abs(d.val))
		denom := 1.0 + e2
		4.0 * e2 / (denom * denom)
	}
	return Dual{
		val:   t
		deriv: dt * d.deriv
	}
}

// sigmoid returns 1 / (1 + exp(-d)) evaluated stably for positive and negative val
// with cancellation-free derivative exp(-|val|) / (1 + exp(-|val|))^2.
pub fn (d Dual) sigmoid() Dual {
	e_neg := math.exp(-math.abs(d.val))
	denom := 1.0 + e_neg
	s := if d.val >= 0.0 {
		1.0 / denom
	} else {
		e_neg / denom
	}
	ds := e_neg / (denom * denom)
	return Dual{
		val:   s
		deriv: ds * d.deriv
	}
}

// div returns d / other, failing closed with err_domain_error if other.val == 0.0.
pub fn (d Dual) div(other Dual) !Dual {
	if other.val == 0.0 {
		return errors.new_literal(err_domain_error, .invalid_input, 'division by zero in Dual.div')
	}
	q := d.val / other.val
	return Dual{
		val:   q
		deriv: (d.deriv - q * other.deriv) / other.val
	}
}

// sqrt returns sqrt(d), failing closed with err_domain_error if d.val <= 0.0.
pub fn (d Dual) sqrt() !Dual {
	if d.val <= 0.0 {
		return errors.new_literal(err_domain_error, .invalid_input, 'Dual.sqrt requires val > 0 for finite derivative')
	}
	s := math.sqrt(d.val)
	return Dual{
		val:   s
		deriv: d.deriv / (2.0 * s)
	}
}

// ln returns ln(d), failing closed with err_domain_error if d.val <= 0.0.
pub fn (d Dual) ln() !Dual {
	if d.val <= 0.0 {
		return errors.new_literal(err_domain_error, .invalid_input, 'Dual.ln requires val > 0')
	}
	return Dual{
		val:   math.log(d.val)
		deriv: d.deriv / d.val
	}
}

const smallest_normal_f64 = 2.2250738585072014e-308
const two_pow_53_f64 = 9007199254740992.0
const max_exp_arg_f64 = 709.782712893384

fn pow_base_deriv(x f64, p f64, v f64) f64 {
	if p == 0.0 {
		return 0.0
	}
	if math.is_nan(x) || math.is_nan(p) {
		return math.nan()
	}
	// Only use the v / x shortcut when both v and v / x are normal floats (full 53-bit
	// precision); otherwise route through (p * v) / x or parity-safe magnitude + log-space.
	if math.is_finite(v) && math.abs(v) >= smallest_normal_f64 {
		q := v / x
		if math.is_finite(q) && math.abs(q) >= smallest_normal_f64 {
			return p * q
		}
		scaled := (p * v) / x
		if math.is_finite(scaled) && scaled != 0.0 {
			return scaled
		}
	}
	// Determine exact derivative sign from integer exponent parity independently of p - 1.0
	// rounding (when |p| >= 2^53, p is even and p - 1 is mathematically odd).
	mut sign := if p < 0.0 { -1.0 } else { 1.0 }
	if x < 0.0 && math.fmod(math.abs(p), 2.0) == 0.0 {
		sign = -sign
	}
	ax := math.abs(x)
	ap := math.abs(p)
	if math.is_finite(ax) && ax > 0.0 && math.is_finite(ap) {
		pm1 := math.pow(ax, p - 1.0)
		if math.is_finite(pm1) && pm1 >= smallest_normal_f64 {
			if ap >= two_pow_53_f64 {
				q := pm1 / ax
				mag := if math.is_finite(q) && q >= smallest_normal_f64 {
					ap * q
				} else {
					(ap * pm1) / ax
				}
				return sign * mag
			}
			return sign * (ap * pm1)
		}
		// Avoid subnormal quantization distortion and underflow collapse when |x|^(p - 1)
		// falls below smallest_normal_f64 by evaluating ln(|p|) + (p - 1) * ln(|x|) directly.
		if pm1 < smallest_normal_f64 {
			ln_ax := math.log(ax)
			log_pow := if ap >= two_pow_53_f64 {
				p * ln_ax - ln_ax
			} else {
				(p - 1.0) * ln_ax
			}
			log_mag := math.log(ap) + log_pow
			if math.is_finite(log_mag) {
				if log_mag < max_exp_arg_f64 {
					return sign * math.exp(log_mag)
				}
				return sign * math.inf(1)
			}
		}
	}
	return sign * (ap * math.pow(ax, p - 1.0))
}

// pow returns d^exp, failing closed with err_domain_error if d.val <= 0.0.
pub fn (d Dual) pow(exp Dual) !Dual {
	if d.val <= 0.0 {
		return errors.new_literal(err_domain_error, .invalid_input, 'Dual.pow requires base val > 0')
	}
	v := math.pow(d.val, exp.val)
	ln_b := math.log(d.val)
	finite_inputs := math.is_finite(d.val) && math.is_finite(exp.val)
	term_b := if d.deriv == 0.0 && finite_inputs {
		0.0
	} else {
		pow_base_deriv(d.val, exp.val, v) * d.deriv
	}
	term_e := if exp.deriv == 0.0 && finite_inputs {
		0.0
	} else {
		vl := v * ln_b
		if math.is_finite(vl) {
			vl * exp.deriv
		} else {
			v * (ln_b * exp.deriv)
		}
	}
	return Dual{
		val:   v
		deriv: term_b + term_e
	}
}

// pow_const returns d^p, failing closed on singular derivative at d.val == 0 (p < 1)
// or non-integer exponent with d.val < 0. Uses parity-safe derivative p * (v / x)
// when v = x^p is a finite normal float so large exact-integer powers preserve sign.
pub fn (d Dual) pow_const(p f64) !Dual {
	if !math.is_finite(p) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'exponent must be finite')
	}
	if d.val < 0.0 && p != math.trunc(p) {
		return errors.new_literal(err_domain_error, .invalid_input, 'negative base with non-integer exponent')
	}
	if d.val == 0.0 && p < 1.0 && p != 0.0 {
		return errors.new_literal(err_domain_error, .invalid_input, 'singular derivative for 0^p with p < 1')
	}
	if p == 0.0 {
		return Dual{
			val:   1.0
			deriv: 0.0
		}
	}
	if p == 1.0 {
		return d
	}
	v := math.pow(d.val, p)
	mut dv := 0.0
	if d.val != 0.0 && !(d.deriv == 0.0 && math.is_finite(d.val)) {
		dv = pow_base_deriv(d.val, p, v) * d.deriv
	}
	return Dual{
		val:   v
		deriv: dv
	}
}

// tan returns tan(d), failing closed with err_domain_error when cos(d.val) == 0.0.
pub fn (d Dual) tan() !Dual {
	c := math.cos(d.val)
	if c == 0.0 {
		return errors.new_literal(err_domain_error, .invalid_input, 'singular point in Dual.tan')
	}
	return Dual{
		val:   math.tan(d.val)
		deriv: d.deriv / (c * c)
	}
}

// ScalarDualFn evaluates a differentiable scalar function on a forward-mode Dual.
pub type ScalarDualFn = fn (Dual, voidptr) !Dual

// VectorDualFn evaluates a differentiable scalar function of a Dual vector.
pub type VectorDualFn = fn ([]Dual, voidptr) !Dual

// derivative evaluates f(x) and f'(x) in one forward pass under explicit nan_policy.
pub fn derivative(f ScalarDualFn, x f64, user_data voidptr, nan_policy kernels.NanPolicy) !Dual {
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy')
	}
	if f == unsafe { nil } {
		return errors.new_literal(err_nil_callback, .invalid_input, 'nil callback in derivative')
	}
	if nan_policy == .reject && !math.is_finite(x) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite x under reject policy')
	}
	res := f(dual_var(x), user_data) or { return translate_callback_error(err) }
	if nan_policy == .reject && !res.is_finite() {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite dual result under reject policy')
	}
	return res
}

// directional_derivative computes f(x) and nabla f(x) . direction in one forward pass.
pub fn directional_derivative(f VectorDualFn, x []f64, direction []f64, user_data voidptr, nan_policy kernels.NanPolicy) !Dual {
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy')
	}
	if f == unsafe { nil } {
		return errors.new_literal(err_nil_callback, .invalid_input, 'nil callback in directional_derivative')
	}
	if x.len == 0 || x.len != direction.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'empty or mismatched x and direction lengths')
	}
	if nan_policy == .reject {
		for i := 0; i < x.len; i++ {
			if !math.is_finite(x[i]) || !math.is_finite(direction[i]) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite x or direction under reject policy')
			}
		}
	}
	mut args := []Dual{len: x.len}
	defer {
		unsafe { args.free() }
	}
	for i := 0; i < x.len; i++ {
		args[i] = dual(x[i], direction[i])
	}
	res := f(args, user_data) or { return translate_callback_error(err) }
	if nan_policy == .reject && !res.is_finite() {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite directional derivative under reject policy')
	}
	return res
}

// gradient_forward_into computes nabla f(x) via n forward passes into dst, returning f(x) (error-atomic).
pub fn gradient_forward_into(f VectorDualFn, x []f64, mut dst []f64, user_data voidptr, nan_policy kernels.NanPolicy) !f64 {
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy')
	}
	if f == unsafe { nil } {
		return errors.new_literal(err_nil_callback, .invalid_input, 'nil callback in gradient_forward_into')
	}
	if x.len == 0 || x.len != dst.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'empty or mismatched x and dst lengths')
	}
	if nan_policy == .reject {
		for v in x {
			if !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite x under reject policy')
			}
		}
	}
	if x.len <= 32 {
		mut args_storage := [32]Dual{}
		mut grad_storage := [32]f64{}
		// Cast the fixed arrays directly; V can heap-promote addresses of their elements.
		mut args := unsafe {
			[]Dual(array{
				data:         voidptr(args_storage)
				len:          x.len
				cap:          x.len
				element_size: int(sizeof(Dual))
				flags:        .nofree | .nogrow
			})
		}
		mut grad_tmp := unsafe {
			[]f64(array{
				data:         voidptr(grad_storage)
				len:          x.len
				cap:          x.len
				element_size: int(sizeof(f64))
				flags:        .nofree | .nogrow
			})
		}
		return gradient_forward_staged(f, x, mut dst, user_data, nan_policy, mut args, mut
			grad_tmp)
	}
	mut args := []Dual{len: x.len} // vlint:allow(mem-into-direct-alloc): the callback requires a full-width Dual vector at every seed
	mut grad_tmp := []f64{len: x.len} // vlint:allow(mem-into-direct-alloc): all seeds must succeed before publishing to a possibly aliased dst
	defer {
		unsafe {
			args.free()
			grad_tmp.free()
		}
	}
	return gradient_forward_staged(f, x, mut dst, user_data, nan_policy, mut args, mut grad_tmp)
}

fn gradient_forward_staged(f VectorDualFn, x []f64, mut dst []f64, user_data voidptr, nan_policy kernels.NanPolicy, mut args []Dual, mut grad_tmp []f64) !f64 {
	for j := 0; j < x.len; j++ {
		args[j] = dual_const(x[j])
	}
	mut f_val := 0.0
	for i := 0; i < x.len; i++ {
		args[i] = dual_var(x[i])
		res := f(args, user_data) or { return translate_callback_error(err) }
		args[i] = dual_const(x[i])
		if nan_policy == .reject && !res.is_finite() {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite forward gradient under reject policy')
		}
		if i == 0 {
			f_val = res.val
		}
		grad_tmp[i] = res.deriv
	}
	for i := 0; i < x.len; i++ {
		dst[i] = grad_tmp[i]
	}
	return f_val
}
