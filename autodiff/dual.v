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

// tanh returns tanh(d).
pub fn (d Dual) tanh() Dual {
	t := math.tanh(d.val)
	return Dual{
		val:   t
		deriv: (1.0 - t * t) * d.deriv
	}
}

// sigmoid returns 1 / (1 + exp(-d)) evaluated stably for positive and negative val.
pub fn (d Dual) sigmoid() Dual {
	s := if d.val >= 0.0 {
		1.0 / (1.0 + math.exp(-d.val))
	} else {
		e := math.exp(d.val)
		e / (1.0 + e)
	}
	return Dual{
		val:   s
		deriv: s * (1.0 - s) * d.deriv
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

// pow returns d^exp, failing closed with err_domain_error if d.val <= 0.0.
pub fn (d Dual) pow(exp Dual) !Dual {
	if d.val <= 0.0 {
		return errors.new_literal(err_domain_error, .invalid_input, 'Dual.pow requires base val > 0')
	}
	v := math.pow(d.val, exp.val)
	ln_b := math.log(d.val)
	return Dual{
		val:   v
		deriv: v * (exp.deriv * ln_b + exp.val * d.deriv / d.val)
	}
}

// pow_const returns d^p, failing closed on singular derivative at d.val == 0 (p < 1)
// or non-integer exponent with d.val < 0. Uses parity-safe derivative p * (v / x)
// when v = x^p is finite and non-zero so large exact-integer powers preserve sign.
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
	if d.val != 0.0 {
		if math.is_finite(v) && v != 0.0 {
			dv = p * (v / d.val) * d.deriv
		} else {
			dv = p * math.pow(d.val, p - 1.0) * d.deriv
		}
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
	_ = f
	_ = x
	_ = user_data
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// directional_derivative computes f(x) and nabla f(x) . direction in one forward pass.
pub fn directional_derivative(f VectorDualFn, x []f64, direction []f64, user_data voidptr, nan_policy kernels.NanPolicy) !Dual {
	_ = f
	_ = x
	_ = direction
	_ = user_data
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}

// gradient_forward_into computes nabla f(x) via n forward passes into dst, returning f(x) (error-atomic).
pub fn gradient_forward_into(f VectorDualFn, x []f64, mut dst []f64, user_data voidptr, nan_policy kernels.NanPolicy) !f64 {
	_ = f
	_ = x
	_ = dst
	_ = user_data
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy')
	}
	return errors.new_literal(err_phase3_unimplemented, .unsupported, 'unimplemented in phase-3 interface')
}
