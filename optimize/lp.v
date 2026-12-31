module optimize

import base.context as bctx
import base.errors
import math
import memory
import sync.stdatomic

struct ProblemIdCounter {
mut:
	next u64 = 1
}

const problem_id_counter = ProblemIdCounter{}

fn next_problem_id() !u64 {
	ptr := unsafe { &u64(&problem_id_counter.next) }
	for {
		cur := stdatomic.load_u64(ptr)
		if cur == max_u64 {
			return errors.new_literal(err_overflow, .invalid_input, 'LP problem id overflow')
		}
		if stdatomic.compare_and_swap_u64(ptr, cur, cur + 1) {
			return cur
		}
	}
	return 0
}

// ProblemLimits configures explicit upper bounds on variables and constraints in an LP Problem.
// Zero value ProblemLimits{} fails closed.
pub struct ProblemLimits {
pub:
	max_vars        int
	max_constraints int
}

// validate verifies both max_vars and max_constraints are strictly positive
// and their dense coefficient storage max_vars * max_constraints fits in memory.Buffer[f64].
pub fn (l ProblemLimits) validate() ! {
	if l.max_vars <= 0 || l.max_constraints <= 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'ProblemLimits must be strictly positive')
	}
	cells := memory.checked_mul_u64(u64(l.max_vars), u64(l.max_constraints)) or {
		return translate_memory_error(err)
	}
	if cells > u64(max_int) || !memory.check_array_metadata_cap(int(cells), u64(sizeof(f64))) {
		return errors.new_literal(err_overflow, .invalid_input, 'ProblemLimits dense constraint matrix overflows representable buffer')
	}
}

// Problem owns a bounded linear programming model (variables, bounds, linear constraints).
// Single owner backed by memory.Buffer; call destroy() idempotently under -gc none.
pub struct Problem {
mut:
	id            u64
	sense_val     Sense
	limits        ProblemLimits
	n_vars        int
	n_constraints int
	costs         memory.Buffer[f64]
	lowers        memory.Buffer[f64]
	uppers        memory.Buffer[f64]
	a_coeffs      memory.Buffer[f64]
	c_kinds       memory.Buffer[int]
	c_rhs         memory.Buffer[f64]
	valid         bool
}

// new_problem allocates a bounded empty LP Problem for sense and limits.
pub fn new_problem(sense Sense, limits ProblemLimits) !Problem {
	if sense == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset LP sense')
	}
	limits.validate()!
	pid := next_problem_id()!
	mut p := Problem{
		id:        pid
		sense_val: sense
		limits:    limits
	}
	mut ok := false
	defer {
		if !ok {
			p.destroy()
		}
	}
	p.costs = memory.buffer[f64](limits.max_vars) or { return translate_memory_error(err) }
	p.lowers = memory.buffer[f64](limits.max_vars) or { return translate_memory_error(err) }
	p.uppers = memory.buffer[f64](limits.max_vars) or { return translate_memory_error(err) }
	p.a_coeffs = memory.buffer[f64](limits.max_vars * limits.max_constraints) or {
		return translate_memory_error(err)
	}
	p.c_kinds = memory.buffer[int](limits.max_constraints) or { return translate_memory_error(err) }
	p.c_rhs = memory.buffer[f64](limits.max_constraints) or { return translate_memory_error(err) }
	p.valid = true
	ok = true
	return p
}

// is_valid reports whether p holds a live LP Problem.
pub fn (p &Problem) is_valid() bool {
	return p.valid
}

// sense returns the optimization Sense (.unset if uninitialized).
pub fn (p &Problem) sense() Sense {
	return if p.valid { p.sense_val } else { .unset }
}

// var_count returns the number of registered decision variables (0 if uninitialized).
pub fn (p &Problem) var_count() int {
	return if p.valid { p.n_vars } else { 0 }
}

// constraint_count returns the number of registered linear constraints (0 if uninitialized).
pub fn (p &Problem) constraint_count() int {
	return if p.valid { p.n_constraints } else { 0 }
}

// add_variable appends a decision variable with finite objective cost and bounds [lower, upper].
// Must be called before add_constraint (fails closed with err_invalid_problem once any constraint
// exists). Rejects NaN, lower == +inf, upper == -inf, lower > upper, or exceeding max_vars.
// Error-atomic.
pub fn (mut p Problem) add_variable(cost f64, lower f64, upper f64) !VarId {
	if !p.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Problem')
	}
	if p.n_constraints > 0 {
		return errors.new_literal(err_invalid_problem, .invalid_input, 'variables must be added before constraints')
	}
	if !math.is_finite(cost) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'variable cost must be finite')
	}
	if math.is_nan(lower) || math.is_nan(upper) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'variable bounds cannot be NaN')
	}
	if lower == math.inf(1) || upper == math.inf(-1) || lower > upper {
		return errors.new_literal(err_invalid_problem, .invalid_input, 'invalid variable bounds')
	}
	if p.n_vars >= p.limits.max_vars {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'max_vars limit exceeded')
	}
	idx := p.n_vars
	p.costs.set(idx, cost) or { return translate_memory_error(err) }
	p.lowers.set(idx, lower) or { return translate_memory_error(err) }
	p.uppers.set(idx, upper) or { return translate_memory_error(err) }
	p.n_vars++
	return VarId{
		problem_id: p.id
		idx:        idx
		valid:      true
	}
}

// add_constraint appends a linear constraint sum(coeffs[j] * x[j]) <kind> rhs.
// Requires var_count() > 0, coeffs.len == var_count(), and all finite values. Error-atomic.
pub fn (mut p Problem) add_constraint(coeffs []f64, kind ConstraintKind, rhs f64) !int {
	if !p.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Problem')
	}
	if kind == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset ConstraintKind')
	}
	if p.n_vars == 0 {
		return errors.new_literal(err_invalid_problem, .invalid_input, 'cannot add constraint with 0 variables')
	}
	if coeffs.len != p.n_vars {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'constraint coeffs length mismatch')
	}
	if !math.is_finite(rhs) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'constraint rhs must be finite')
	}
	for c in coeffs {
		if !math.is_finite(c) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'constraint coefficient must be finite')
		}
	}
	if p.n_constraints >= p.limits.max_constraints {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'max_constraints limit exceeded')
	}
	row := p.n_constraints
	base_idx := row * p.limits.max_vars
	for j := 0; j < p.n_vars; j++ {
		p.a_coeffs.set(base_idx + j, coeffs[j]) or { return translate_memory_error(err) }
	}
	p.c_kinds.set(row, int(kind)) or { return translate_memory_error(err) }
	p.c_rhs.set(row, rhs) or { return translate_memory_error(err) }
	p.n_constraints++
	return row
}

// evaluate_objective computes c^T * x for x of length var_count().
pub fn (p &Problem) evaluate_objective(x []f64) !f64 {
	if !p.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Problem')
	}
	if x.len != p.n_vars {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'x length mismatch')
	}
	mut total := 0.0
	for j := 0; j < p.n_vars; j++ {
		xj := x[j]
		if !math.is_finite(xj) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'x contains non-finite value')
		}
		cj := p.costs.at(j) or { return translate_memory_error(err) }
		total += cj * xj
	}
	return total
}

// max_constraint_violation computes the maximum bound or linear constraint violation at x.
pub fn (p &Problem) max_constraint_violation(x []f64) !f64 {
	if !p.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Problem')
	}
	if x.len != p.n_vars {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'x length mismatch')
	}
	for xj in x {
		if !math.is_finite(xj) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'x contains non-finite value')
		}
	}
	mut max_v := 0.0
	for j := 0; j < p.n_vars; j++ {
		xj := x[j]
		lj := p.lowers.at(j) or { return translate_memory_error(err) }
		uj := p.uppers.at(j) or { return translate_memory_error(err) }
		if !math.is_inf(lj, -1) {
			v := lj - xj
			if v > max_v {
				max_v = v
			}
		}
		if !math.is_inf(uj, 1) {
			v := xj - uj
			if v > max_v {
				max_v = v
			}
		}
	}
	for i := 0; i < p.n_constraints; i++ {
		base_idx := i * p.limits.max_vars
		mut sum := 0.0
		mut comp := 0.0
		for j := 0; j < p.n_vars; j++ {
			aij := p.a_coeffs.at(base_idx + j) or { return translate_memory_error(err) }
			xj := x[j]
			prod := aij * xj
			if !math.is_finite(prod) {
				return math.nan()
			}
			perr := math.fma(aij, xj, -prod)
			s_next := sum + prod
			if !math.is_finite(s_next) {
				return math.nan()
			}
			bv := s_next - sum
			serr := (sum - (s_next - bv)) + (prod - bv)
			sum = s_next
			comp += serr + perr
		}
		if !math.is_finite(sum + comp) {
			return math.nan()
		}
		rhs := p.c_rhs.at(i) or { return translate_memory_error(err) }
		s_rhs := sum - rhs
		mut diff := 0.0
		if math.is_finite(s_rhs) {
			bv := s_rhs - sum
			serr := (sum - (s_rhs - bv)) + (-rhs - bv)
			diff = s_rhs + (comp + serr)
		} else {
			diff = s_rhs
		}
		raw_kind := p.c_kinds.at(i) or { return translate_memory_error(err) }
		kind := decode_constraint_kind(raw_kind)!
		mut viol := 0.0
		match kind {
			.le {
				viol = diff
			}
			.ge {
				viol = -diff
			}
			.eq {
				viol = math.abs(diff)
			}
			.unset {
				return errors.new_literal(err_internal, .internal, 'invalid stored constraint kind')
			}
		}
		if viol > max_v || math.is_nan(viol) {
			max_v = viol
		}
	}
	return max_v
}

// destroy releases owned LP problem buffers idempotently (safe on zero or partially initialized values).
pub fn (mut p Problem) destroy() {
	p.costs.destroy()
	p.lowers.destroy()
	p.uppers.destroy()
	p.a_coeffs.destroy()
	p.c_kinds.destroy()
	p.c_rhs.destroy()
	p = Problem{}
}

// LpSolverConfig configures iteration budget and numerical tolerances for the Simplex Solver.
// Zero value LpSolverConfig{} fails closed.
pub struct LpSolverConfig {
pub:
	max_iterations  int
	feasibility_tol f64
	optimality_tol  f64
	pivot_tol       f64
}

// validate verifies positive max_iterations and strictly positive finite tolerances.
pub fn (c LpSolverConfig) validate() ! {
	if c.max_iterations <= 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'max_iterations must be positive')
	}
	if !math.is_finite(c.feasibility_tol) || c.feasibility_tol <= 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'feasibility_tol must be finite and positive')
	}
	if !math.is_finite(c.optimality_tol) || c.optimality_tol <= 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'optimality_tol must be finite and positive')
	}
	if !math.is_finite(c.pivot_tol) || c.pivot_tol <= 0.0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'pivot_tol must be finite and positive')
	}
}

// strict_lp_config returns a validated LpSolverConfig preset with 1e-9 feasibility/optimality
// tolerances and 1e-12 pivot tolerance.
pub fn strict_lp_config(max_iterations int) !LpSolverConfig {
	cfg := LpSolverConfig{
		max_iterations:  max_iterations
		feasibility_tol: 1e-9
		optimality_tol:  1e-9
		pivot_tol:       1e-12
	}
	cfg.validate()!
	return cfg
}

// Solver solves bounded linear programs using two-phase Simplex with Bland's anti-cycling rule.
// Zero value Solver{} is invalid (is_valid() == false) and fails closed.
pub struct Solver {
	cfg   LpSolverConfig
	valid bool
}

// new_solver constructs a validated LP Solver from cfg.
pub fn new_solver(cfg LpSolverConfig) !Solver {
	cfg.validate()!
	return Solver{
		cfg:   cfg
		valid: true
	}
}

// is_valid reports whether s holds a validated Solver.
pub fn (s Solver) is_valid() bool {
	return s.valid
}

fn decode_constraint_kind(raw int) !ConstraintKind {
	return match raw {
		int(ConstraintKind.le) { .le }
		int(ConstraintKind.ge) { .ge }
		int(ConstraintKind.eq) { .eq }
		else { errors.new_literal(err_internal, .internal, 'invalid stored constraint kind') }
	}
}

fn check_lp_ctx(ctx &bctx.Context, problem_id u64, n_vars int, iters int) !(bool, Solution) {
	ctx.check() or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == bctx.err_uninitialized {
			return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized context')
		}
		if code == bctx.err_canceled {
			return true, Solution{
				problem_id: problem_id
				stat:       .canceled
				n_vars:     n_vars
				iters:      iters
				valid:      true
			}
		}
		if code == bctx.err_deadline_exceeded {
			return true, Solution{
				problem_id: problem_id
				stat:       .time_limit
				n_vars:     n_vars
				iters:      iters
				valid:      true
			}
		}
		return errors.new_literal(err_internal, .internal, 'unexpected context error')
	}
	return false, Solution{}
}

const lp_smallest_normal_f64 = 2.2250738585072014e-308

fn simplex_pivot(mut tab []f64, stride int, n_rows int, n_cols int, mut basis []int, active_row []bool, is_art []bool, r_piv int, c_piv int) bool {
	piv_off := r_piv * stride
	piv := tab[piv_off + c_piv]
	if !math.is_finite(piv) || piv == 0.0 {
		return false
	}
	for j := 0; j <= n_cols; j++ {
		old := tab[piv_off + j]
		if old != 0.0 {
			next := old / piv
			if (j == n_cols || !is_art[j])
				&& (math.abs(next) < lp_smallest_normal_f64 || !math.is_finite(next)) {
				return false
			}
			tab[piv_off + j] = next
		}
	}
	tab[piv_off + c_piv] = 1.0
	for i := 0; i <= n_rows; i++ {
		if i == r_piv || (i < n_rows && !active_row[i]) {
			continue
		}
		row_off := i * stride
		factor := tab[row_off + c_piv]
		if factor != 0.0 {
			for j := 0; j <= n_cols; j++ {
				if j == c_piv {
					continue
				}
				pv := tab[piv_off + j]
				if pv != 0.0 {
					checked := j == n_cols || !is_art[j]
					prod := factor * pv
					if checked && (!math.is_finite(prod) || prod == 0.0
						|| (i < n_rows && math.abs(prod) < lp_smallest_normal_f64)) {
						return false
					}
					updated := tab[row_off + j] - prod
					if checked && !math.is_finite(updated) {
						return false
					}
					tab[row_off + j] = updated
				}
			}
			tab[row_off + c_piv] = 0.0
		}
	}
	basis[r_piv] = c_piv
	return true
}

fn reconstruct_lp_primal(p &Problem, y []f64, var_kind []int, y_pos_col []int, y_neg_col []int, mut x []f64) ! {
	for j := 0; j < p.n_vars; j++ {
		lj := p.lowers.at(j) or { return translate_memory_error(err) }
		uj := p.uppers.at(j) or { return translate_memory_error(err) }
		match var_kind[j] {
			0 {
				x[j] = lj
			}
			1 {
				x[j] = lj + y[y_pos_col[j]]
			}
			2 {
				x[j] = uj - y[y_neg_col[j]]
			}
			else {
				x[j] = y[y_pos_col[j]] - y[y_neg_col[j]]
			}
		}
	}
}

fn lp_scaled_dot2(p &Problem, row_base int, use_costs bool, sense_sign f64, d []f64) !(f64, f64) {
	mut has_ceiling := false
	mut exp_ceiling := 0
	for {
		mut has_nz := false
		mut max_exp := 0
		for j := 0; j < p.n_vars; j++ {
			dj := d[j]
			if dj == 0.0 {
				continue
			}
			aj := if use_costs {
				sense_sign * (p.costs.at(j) or { return translate_memory_error(err) })
			} else {
				p.a_coeffs.at(row_base + j) or { return translate_memory_error(err) }
			}
			if aj == 0.0 {
				continue
			}
			_, ea := math.frexp(aj)
			_, ed := math.frexp(dj)
			ep := ea + ed
			if has_ceiling && ep >= exp_ceiling {
				continue
			}
			if !has_nz || ep > max_exp {
				max_exp = ep
				has_nz = true
			}
		}
		if !has_nz {
			return 0.0, 0.0
		}
		band_floor := max_exp - 1000
		mut sum := 0.0
		mut comp := 0.0
		mut abs_sum := 0.0
		mut has_lower := false
		for j := 0; j < p.n_vars; j++ {
			dj := d[j]
			if dj == 0.0 {
				continue
			}
			aj := if use_costs {
				sense_sign * (p.costs.at(j) or { return translate_memory_error(err) })
			} else {
				p.a_coeffs.at(row_base + j) or { return translate_memory_error(err) }
			}
			if aj == 0.0 {
				continue
			}
			ma, ea := math.frexp(aj)
			md, ed := math.frexp(dj)
			ep := ea + ed
			if has_ceiling && ep >= exp_ceiling {
				continue
			}
			if ep < band_floor {
				has_lower = true
				continue
			}
			md_s := math.ldexp(md, ep - max_exp)
			prod := ma * md_s
			perr := math.fma(ma, md_s, -prod)
			s_next := sum + prod
			bv := s_next - sum
			serr := (sum - (s_next - bv)) + (prod - bv)
			sum = s_next
			comp += serr + perr
			abs_sum += math.abs(prod)
		}
		total := sum + comp
		if total != 0.0 || !has_lower {
			return total, abs_sum
		}
		has_ceiling = true
		exp_ceiling = band_floor
	}
	return 0.0, 0.0
}

fn validate_lp_unbounded_ray(p &Problem, tab []f64, stride int, n_rows int, n_cols int, n_y int, basis []int, active_row []bool, var_kind []int, y_pos_col []int, y_neg_col []int, enter int, sense_sign f64, cfg LpSolverConfig) !bool {
	// 1. Verify the current basic point x0 is genuinely feasible against the original problem.
	mut y0 := []f64{len: n_y}
	mut x0 := []f64{len: p.n_vars}
	mut dy := []f64{len: n_y}
	mut dx := []f64{len: p.n_vars}
	defer {
		unsafe {
			y0.free()
			x0.free()
			dy.free()
			dx.free()
		}
	}
	for r := 0; r < n_rows; r++ {
		if active_row[r] && basis[r] < n_y {
			val := tab[r * stride + n_cols]
			y0[basis[r]] = if val < 0.0 && val >= -cfg.feasibility_tol { 0.0 } else { val }
		}
	}
	reconstruct_lp_primal(p, y0, var_kind, y_pos_col, y_neg_col, mut x0)!
	for xj in x0 {
		if !math.is_finite(xj) {
			return false
		}
	}
	primal_res := p.max_constraint_violation(x0)!
	if !math.is_finite(primal_res) || primal_res > cfg.feasibility_tol {
		return false
	}

	// 2. Extract the simplex recession ray in y-space and map back to original variables.
	//    Allow tiny negative rounding noise on a basic variable's ray component only within
	//    ray_tol = min(feasibility_tol, 1e-14) relative to the ray norm; clamp noise to 0.0.
	ray_tol := math.min(cfg.feasibility_tol, 1e-14)
	if enter < n_y {
		dy[enter] = 1.0
	}
	mut max_dy := if enter < n_y { 1.0 } else { 0.0 }
	for r := 0; r < n_rows; r++ {
		if active_row[r] && basis[r] < n_y {
			dval := -tab[r * stride + enter]
			if !math.is_finite(dval) {
				return false
			}
			av := math.abs(dval)
			if av > max_dy {
				max_dy = av
			}
			dy[basis[r]] = dval
		}
	}
	if max_dy == 0.0 || !math.is_finite(max_dy) {
		return false
	}
	for k := 0; k < n_y; k++ {
		if dy[k] < 0.0 {
			if -dy[k] > ray_tol * max_dy {
				return false
			}
			dy[k] = 0.0
		}
	}
	mut d_max := 0.0
	for j := 0; j < p.n_vars; j++ {
		val := match var_kind[j] {
			0 { 0.0 }
			1 { dy[y_pos_col[j]] }
			2 { -dy[y_neg_col[j]] }
			else { dy[y_pos_col[j]] - dy[y_neg_col[j]] }
		}
		if !math.is_finite(val) {
			return false
		}
		dx[j] = val
		av := math.abs(val)
		if av > d_max {
			d_max = av
		}
	}
	if d_max == 0.0 || !math.is_finite(d_max) {
		return false
	}
	// Power-of-two normalization preserves every mantissa bit exactly while scaling ||dx||_inf into [0.5, 1).
	// Clamp any sub-ray_tol component violating a finite lower or upper bound to exact 0.0 before
	// revalidating objective improvement and constraints (prevents finite-box variables from
	// leaking small nonzero recession components into the objective).
	_, d_exp := math.frexp(d_max)
	mut has_nonzero_dx := false
	for j := 0; j < p.n_vars; j++ {
		dx[j] = math.ldexp(dx[j], -d_exp)
		lj := p.lowers.at(j) or { return translate_memory_error(err) }
		uj := p.uppers.at(j) or { return translate_memory_error(err) }
		if !math.is_inf(lj, -1) && dx[j] < 0.0 {
			if -dx[j] > ray_tol {
				return false
			}
			dx[j] = 0.0
		}
		if !math.is_inf(uj, 1) && dx[j] > 0.0 {
			if dx[j] > ray_tol {
				return false
			}
			dx[j] = 0.0
		}
		if dx[j] != 0.0 {
			has_nonzero_dx = true
		}
	}
	if !has_nonzero_dx {
		return false
	}

	return lp_ray_improves_original_problem(p, dx, sense_sign, ray_tol)
}

fn build_optimal_lp_solution(p &Problem, x []f64, iters int, dual_res f64, feasibility_tol f64) !Solution {
	for xj in x {
		if !math.is_finite(xj) {
			return Solution{
				problem_id: p.id
				stat:       .numerical_failure
				n_vars:     p.n_vars
				iters:      iters
				valid:      true
			}
		}
	}
	primal_res := p.max_constraint_violation(x)!
	obj_val := p.evaluate_objective(x)!
	if !math.is_finite(primal_res) || !math.is_finite(obj_val) || primal_res > feasibility_tol {
		return Solution{
			problem_id: p.id
			stat:       .numerical_failure
			n_vars:     p.n_vars
			iters:      iters
			primal_res: primal_res
			dual_res:   dual_res
			valid:      true
		}
	}
	mut primal_buf := memory.buffer[f64](p.n_vars) or { return translate_memory_error(err) }
	mut ok := false
	defer {
		if !ok {
			primal_buf.destroy()
		}
	}
	for j := 0; j < p.n_vars; j++ {
		primal_buf.set(j, x[j]) or { return translate_memory_error(err) }
	}
	ok = true
	return Solution{
		problem_id: p.id
		stat:       .optimal
		n_vars:     p.n_vars
		primal_buf: primal_buf
		has_buf:    true
		obj_val:    obj_val
		iters:      iters
		primal_res: primal_res
		dual_res:   dual_res
		valid:      true
	}
}

// solve executes two-phase Simplex on p under cooperative cancellation/deadline ctx.
// Value receiver avoids pointer-bearing Result escape promotion under V 0.5.3 -gc none.
// Fails closed on uninitialized s, ctx, or p; returns Solution with explicit SolveStatus.
pub fn (s Solver) solve(ctx &bctx.Context, p &Problem) !Solution {
	if !s.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Solver')
	}
	if !p.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized Problem')
	}
	stopped0, sol0 := check_lp_ctx(ctx, p.id, p.n_vars, 0)!
	if stopped0 {
		return sol0
	}
	if p.n_vars == 0 {
		return errors.new_literal(err_invalid_problem, .invalid_input, 'LP has 0 variables')
	}

	// Classify variables and map into non-negative variables y >= 0.
	// 0: fixed (l == u), 1: lower-bounded (l finite, u > l), 2: upper-only (l == -inf, u finite), 3: free.
	mut var_kind := []int{len: p.n_vars}
	mut y_pos_col := []int{len: p.n_vars, init: -1}
	mut y_neg_col := []int{len: p.n_vars, init: -1}
	defer {
		unsafe {
			var_kind.free()
			y_pos_col.free()
			y_neg_col.free()
		}
	}
	n_y, n_ub_rows := classify_lp_variables(p, mut var_kind, mut y_pos_col, mut y_neg_col)!
	columns := LpVariableMap{
		var_kind:  var_kind
		y_pos_col: y_pos_col
		y_neg_col: y_neg_col
		n_y:       n_y
	}

	mut y_cost := []f64{len: n_y}
	defer {
		unsafe { y_cost.free() }
	}
	sense_sign := if p.sense_val == .maximize { -1.0 } else { 1.0 }
	build_lp_transformed_cost(p, columns, sense_sign, mut y_cost)!

	// Allocate dense transformed constraint storage only for explicit constraints
	// (already bounded by ProblemLimits.validate()); upper-bound rows are sparse
	// and written directly into the checked simplex tableau below.
	raw_cells := memory.checked_mul_u64(u64(p.n_constraints), u64(n_y)) or {
		return translate_memory_error(err)
	}
	if raw_cells > u64(max_int) || !memory.check_array_metadata_cap(int(raw_cells), u64(sizeof(f64))) {
		return errors.new_literal(err_overflow, .invalid_input, 'LP constraint workspace overflows representable buffer')
	}
	mut row_y := []f64{len: int(raw_cells)}
	mut row_rhs := []f64{len: p.n_constraints}
	mut row_kind := []ConstraintKind{len: p.n_constraints}
	mut ub_var_col := []int{cap: n_ub_rows}
	mut ub_rhs := []f64{cap: n_ub_rows}
	defer {
		unsafe {
			row_y.free()
			row_rhs.free()
			row_kind.free()
			ub_var_col.free()
			ub_rhs.free()
		}
	}

	row_status, n_con_rows, n_slacks, n_surplus, n_art := s.transform_lp_constraints(p,
		columns, mut row_y, mut row_rhs, mut row_kind)!
	if row_status != .unset {
		return lp_status_solution(p, row_status, 0)
	}
	upper_status := add_lp_upper_bound_rows(p, columns, mut ub_var_col, mut ub_rhs)!
	if upper_status != .unset {
		return lp_status_solution(p, upper_status, 0)
	}
	n_rows := n_con_rows + ub_var_col.len
	if n_rows == 0 {
		return s.solve_lp_without_rows(p, columns, y_cost)
	}
	n_cols := n_y + n_slacks + ub_var_col.len + n_surplus + n_art
	return s.solve_lp_tableau(ctx, p, columns, y_cost, sense_sign, row_y, row_rhs, row_kind,
		ub_var_col, ub_rhs, n_con_rows, n_rows, n_cols, n_slacks + ub_var_col.len, n_surplus, n_art)
}

fn lp_ray_improves_original_problem(p &Problem, dx []f64, sense_sign f64, ray_tol f64) !bool {
	// 3. Require strictly improving objective along the ray beyond floating-point noise.
	obj_dot, obj_abs := lp_scaled_dot2(p, 0, true, sense_sign, dx)!
	if !math.is_finite(obj_dot) || obj_dot >= 0.0 || -obj_dot <= 1e-12 * obj_abs {
		return false
	}

	// 4. Verify all original linear constraints against the recession ray within ray_tol
	//    relative to each row's scaled magnitude (multi-band lp_scaled_dot2 exposes hidden
	//    lower-band violations after exact cancellation such as x - y + 2^-1001*z <= 1).
	for i := 0; i < p.n_constraints; i++ {
		raw_kind := p.c_kinds.at(i) or { return translate_memory_error(err) }
		kind := decode_constraint_kind(raw_kind)!
		dot_s, abs_s := lp_scaled_dot2(p, i * p.limits.max_vars, false, 1.0, dx)!
		if !math.is_finite(dot_s) {
			return false
		}
		match kind {
			.eq {
				if math.abs(dot_s) > ray_tol * abs_s {
					return false
				}
			}
			.le {
				if dot_s > ray_tol * abs_s {
					return false
				}
			}
			.ge {
				if -dot_s > ray_tol * abs_s {
					return false
				}
			}
			.unset {
				return false
			}
		}
	}
	return true
}

fn classify_lp_variables(p &Problem, mut var_kind []int, mut y_pos_col []int, mut y_neg_col []int) !(int, int) {
	mut n_y := 0
	mut n_ub_rows := 0
	for j := 0; j < p.n_vars; j++ {
		lj := p.lowers.at(j) or { return translate_memory_error(err) }
		uj := p.uppers.at(j) or { return translate_memory_error(err) }
		l_inf := math.is_inf(lj, -1)
		u_inf := math.is_inf(uj, 1)
		if !l_inf && !u_inf && lj == uj {
			var_kind[j] = 0
		} else if !l_inf {
			var_kind[j] = 1
			y_pos_col[j] = n_y
			n_y++
			if !u_inf {
				n_ub_rows++
			}
		} else if !u_inf {
			var_kind[j] = 2
			y_neg_col[j] = n_y
			n_y++
		} else {
			var_kind[j] = 3
			y_pos_col[j] = n_y
			y_neg_col[j] = n_y + 1
			n_y += 2
		}
	}
	return n_y, n_ub_rows
}

// Borrows the column mapping owned by solve.
struct LpVariableMap {
	var_kind  []int
	y_pos_col []int
	y_neg_col []int
	n_y       int
}

fn build_lp_transformed_cost(p &Problem, columns LpVariableMap, sense_sign f64, mut y_cost []f64) ! {
	for j := 0; j < p.n_vars; j++ {
		cj := sense_sign * (p.costs.at(j) or { return translate_memory_error(err) })
		match columns.var_kind[j] {
			1 {
				y_cost[columns.y_pos_col[j]] = cj
			}
			2 {
				y_cost[columns.y_neg_col[j]] = -cj
			}
			3 {
				y_cost[columns.y_pos_col[j]] = cj
				y_cost[columns.y_neg_col[j]] = -cj
			}
			else {}
		}
	}
}

fn lp_status_solution(p &Problem, stat SolveStatus, iters int) Solution {
	return Solution{
		problem_id: p.id
		stat:       stat
		n_vars:     p.n_vars
		iters:      iters
		valid:      true
	}
}

fn (s Solver) transform_lp_constraints(p &Problem, columns LpVariableMap, mut row_y []f64, mut row_rhs []f64, mut row_kind []ConstraintKind) !(SolveStatus, int, int, int, int) {
	n_y := columns.n_y
	mut n_con_rows := 0
	mut n_slacks := 0
	mut n_surplus := 0
	mut n_art := 0

	for i := 0; i < p.n_constraints; i++ {
		base_in := i * p.limits.max_vars
		rhs_sum := p.c_rhs.at(i) or { return translate_memory_error(err) }
		raw_kind := p.c_kinds.at(i) or { return translate_memory_error(err) }
		mut kind := decode_constraint_kind(raw_kind)!
		row_out := n_con_rows * n_y
		rhs_status, adjusted_rhs, any_nonzero := transform_lp_constraint_row(p, columns,
			base_in, row_out, rhs_sum, mut row_y)!
		if rhs_status != .unset {
			return rhs_status, 0, 0, 0, 0
		}
		mut rhs_adj := adjusted_rhs
		if !any_nonzero {
			mut feas := true
			match kind {
				.le { feas = 0.0 <= rhs_adj + s.cfg.feasibility_tol }
				.ge { feas = 0.0 >= rhs_adj - s.cfg.feasibility_tol }
				.eq { feas = math.abs(rhs_adj) <= s.cfg.feasibility_tol }
				.unset { feas = false }
			}
			if !feas {
				return .infeasible, 0, 0, 0, 0
			}
			for k := 0; k < n_y; k++ {
				row_y[row_out + k] = 0.0
			}
			continue
		}
		if rhs_adj < 0.0 {
			rhs_adj = -rhs_adj
			for k := 0; k < n_y; k++ {
				row_y[row_out + k] = -row_y[row_out + k]
			}
			if kind == .le {
				kind = .ge
			} else if kind == .ge {
				kind = .le
			}
		}
		row_rhs[n_con_rows] = rhs_adj
		row_kind[n_con_rows] = kind
		match kind {
			.le { n_slacks++ }
			.ge {
				n_surplus++
				n_art++
			}
			.eq { n_art++ }
			.unset {}
		}
		n_con_rows++
	}
	return .unset, n_con_rows, n_slacks, n_surplus, n_art
}

fn transform_lp_constraint_row(p &Problem, columns LpVariableMap, base_in int, row_out int, initial_rhs f64, mut row_y []f64) !(SolveStatus, f64, bool) {
	n_y := columns.n_y
	mut rhs_sum := initial_rhs
	mut rhs_comp := 0.0
	mut any_nonzero := false
	for j := 0; j < p.n_vars; j++ {
		aij := p.a_coeffs.at(base_in + j) or { return translate_memory_error(err) }
		if aij == 0.0 {
			continue
		}
		lj := p.lowers.at(j) or { return translate_memory_error(err) }
		uj := p.uppers.at(j) or { return translate_memory_error(err) }
		mut shift_val := 0.0
		mut has_shift := false
		match columns.var_kind[j] {
			0 {
				shift_val = lj
				has_shift = true
			}
			1 {
				shift_val = lj
				has_shift = true
				row_y[row_out + columns.y_pos_col[j]] += aij
				any_nonzero = true
			}
			2 {
				shift_val = uj
				has_shift = true
				row_y[row_out + columns.y_neg_col[j]] -= aij
				any_nonzero = true
			}
			else {
				row_y[row_out + columns.y_pos_col[j]] += aij
				row_y[row_out + columns.y_neg_col[j]] -= aij
				any_nonzero = true
			}
		}
		if has_shift {
			term := -aij * shift_val
			if !math.is_finite(term) {
				return .numerical_failure, 0.0, false
			}
			perr := math.fma(-aij, shift_val, -term)
			s_next := rhs_sum + term
			if !math.is_finite(s_next) {
				return .numerical_failure, 0.0, false
			}
			bv := s_next - rhs_sum
			serr := (rhs_sum - (s_next - bv)) + (term - bv)
			rhs_sum = s_next
			rhs_comp += serr + perr
		}
	}
	rhs_adj := rhs_sum + rhs_comp
	if !math.is_finite(rhs_adj) {
		return .numerical_failure, 0.0, false
	}
	if any_nonzero {
		for k := 0; k < n_y; k++ {
			if !math.is_finite(row_y[row_out + k]) {
				return .numerical_failure, 0.0, false
			}
		}
	}
	return .unset, rhs_adj, any_nonzero
}

fn add_lp_upper_bound_rows(p &Problem, columns LpVariableMap, mut ub_var_col []int, mut ub_rhs []f64) !SolveStatus {
	for j := 0; j < p.n_vars; j++ {
		if columns.var_kind[j] == 1 {
			uj := p.uppers.at(j) or { return translate_memory_error(err) }
			if !math.is_inf(uj, 1) {
				lj := p.lowers.at(j) or { return translate_memory_error(err) }
				span := uj - lj
				if !math.is_finite(span) {
					return .numerical_failure
				}
				ub_var_col << columns.y_pos_col[j]
				ub_rhs << span
			}
		}
	}
	return .unset
}

fn (s Solver) solve_lp_without_rows(p &Problem, columns LpVariableMap, y_cost []f64) !Solution {
	n_y := columns.n_y
	mut max_dual_viol := 0.0
	for k := 0; k < n_y; k++ {
		if y_cost[k] < -s.cfg.optimality_tol {
			return lp_status_solution(p, .unbounded, 0)
		}
		if -y_cost[k] > max_dual_viol {
			max_dual_viol = -y_cost[k]
		}
	}
	mut y := []f64{len: n_y}
	mut x := []f64{len: p.n_vars}
	defer {
		unsafe {
			y.free()
			x.free()
		}
	}
	reconstruct_lp_primal(p, y, columns.var_kind, columns.y_pos_col, columns.y_neg_col, mut x)!
	return build_optimal_lp_solution(p, x, 0, max_dual_viol, s.cfg.feasibility_tol)
}

struct LpTableauShape {
	n_rows  int
	n_cols  int
	stride  int
	obj_off int
}

fn (s Solver) solve_lp_tableau(ctx &bctx.Context, p &Problem, columns LpVariableMap, y_cost []f64, sense_sign f64, row_y []f64, row_rhs []f64, row_kind []ConstraintKind, ub_var_col []int, ub_rhs []f64, n_con_rows int, n_rows int, n_cols int, n_slacks int, n_surplus int, n_art int) !Solution {
	stride := n_cols + 1
	tab_cells := memory.checked_mul_u64(u64(n_rows + 1), u64(stride)) or {
		return translate_memory_error(err)
	}
	if tab_cells > u64(max_int) || !memory.check_array_metadata_cap(int(tab_cells), u64(sizeof(f64))) {
		return errors.new_literal(err_overflow, .invalid_input, 'simplex tableau overflows representable buffer')
	}
	mut tab := []f64{len: int(tab_cells)}
	mut basis := []int{len: n_rows}
	mut active_row := []bool{len: n_rows, init: true}
	mut is_art := []bool{len: n_cols}
	defer {
		unsafe {
			tab.free()
			basis.free()
			active_row.free()
			is_art.free()
		}
	}
	shape := LpTableauShape{
		n_rows:  n_rows
		n_cols:  n_cols
		stride:  stride
		obj_off: n_rows * stride
	}
	fill_lp_tableau(shape, columns.n_y, row_y, row_rhs, row_kind, ub_var_col, ub_rhs,
		n_con_rows, n_slacks, n_surplus, mut tab, mut basis, mut is_art)
	mut iters := 0
	if n_art > 0 {
		set_lp_artificial_objective(shape, basis, is_art, mut tab)
		phase_one, phase_one_iters := s.minimize_lp_artificial_objective(ctx, p, shape,
			mut tab, mut basis, active_row, is_art)!
		if phase_one.valid {
			return phase_one
		}
		cleanup, cleanup_iters := s.remove_lp_artificial_basis(ctx, p, shape,
			mut tab, mut basis, mut active_row, is_art, phase_one_iters)!
		if cleanup.valid {
			return cleanup
		}
		iters = cleanup_iters
	}
	set_lp_original_objective(shape, columns.n_y, y_cost, basis, active_row, mut tab)
	return s.optimize_lp_original_objective(ctx, p, shape, columns, sense_sign,
		mut tab, mut basis, active_row, is_art, iters)
}

fn fill_lp_tableau(shape LpTableauShape, n_y int, row_y []f64, row_rhs []f64, row_kind []ConstraintKind, ub_var_col []int, ub_rhs []f64, n_con_rows int, n_slacks int, n_surplus int, mut tab []f64, mut basis []int, mut is_art []bool) {
	n_cols := shape.n_cols
	stride := shape.stride
	mut slack_col := n_y
	mut art_col := n_y + n_slacks + n_surplus
	for r := 0; r < n_con_rows; r++ {
		tab_off := r * stride
		src_off := r * n_y
		for k := 0; k < n_y; k++ {
			tab[tab_off + k] = row_y[src_off + k]
		}
		tab[tab_off + n_cols] = row_rhs[r]
		match row_kind[r] {
			.le {
				tab[tab_off + slack_col] = 1.0
				basis[r] = slack_col
				slack_col++
			}
			.ge {
				tab[tab_off + slack_col] = -1.0
				slack_col++
				tab[tab_off + art_col] = 1.0
				is_art[art_col] = true
				basis[r] = art_col
				art_col++
			}
			.eq {
				tab[tab_off + art_col] = 1.0
				is_art[art_col] = true
				basis[r] = art_col
				art_col++
			}
			.unset {}
		}
	}
	for u := 0; u < ub_var_col.len; u++ {
		r := n_con_rows + u
		tab_off := r * stride
		tab[tab_off + ub_var_col[u]] = 1.0
		tab[tab_off + n_cols] = ub_rhs[u]
		tab[tab_off + slack_col] = 1.0
		basis[r] = slack_col
		slack_col++
	}
}

fn set_lp_artificial_objective(shape LpTableauShape, basis []int, is_art []bool, mut tab []f64) {
	n_rows := shape.n_rows
	n_cols := shape.n_cols
	stride := shape.stride
	obj_off := shape.obj_off
	for j := 0; j < n_cols; j++ {
		tab[obj_off + j] = if is_art[j] { 1.0 } else { 0.0 }
	}
	tab[obj_off + n_cols] = 0.0
	for r := 0; r < n_rows; r++ {
		if is_art[basis[r]] {
			r_off := r * stride
			for j := 0; j <= n_cols; j++ {
				tab[obj_off + j] -= tab[r_off + j]
			}
			tab[obj_off + basis[r]] = 0.0
		}
	}
}

fn set_lp_original_objective(shape LpTableauShape, n_y int, y_cost []f64, basis []int, active_row []bool, mut tab []f64) {
	n_rows := shape.n_rows
	n_cols := shape.n_cols
	stride := shape.stride
	obj_off := shape.obj_off
	for j := 0; j <= n_cols; j++ {
		tab[obj_off + j] = if j < n_y { y_cost[j] } else { 0.0 }
	}
	for r := 0; r < n_rows; r++ {
		if !active_row[r] {
			continue
		}
		bcol := basis[r]
		cb := tab[obj_off + bcol]
		if cb != 0.0 {
			r_off := r * stride
			for j := 0; j <= n_cols; j++ {
				tab[obj_off + j] -= cb * tab[r_off + j]
			}
			tab[obj_off + bcol] = 0.0
		}
	}
}

fn (s Solver) minimize_lp_artificial_objective(ctx &bctx.Context, p &Problem, shape LpTableauShape, mut tab []f64, mut basis []int, active_row []bool, is_art []bool) !(Solution, int) {
	n_rows := shape.n_rows
	n_cols := shape.n_cols
	stride := shape.stride
	obj_off := shape.obj_off
	mut iters := 0
	for {
		stopped, sol := check_lp_ctx(ctx, p.id, p.n_vars, iters)!
		if stopped {
			return sol, iters
		}
		mut enter := -1
		for j := 0; j < n_cols; j++ {
			rc := tab[obj_off + j]
			if !math.is_finite(rc) {
				return lp_status_solution(p, .numerical_failure, iters), iters
			}
			if enter < 0 && rc < -s.cfg.optimality_tol {
				enter = j
			}
		}
		if enter < 0 {
			break
		}
		if iters >= s.cfg.max_iterations {
			return lp_status_solution(p, .iteration_limit, iters), iters
		}
		mut leave := -1
		mut best_ratio := math.inf(1)
		mut best_bcol := max_int
		for r := 0; r < n_rows; r++ {
			if !active_row[r] {
				continue
			}
			a_re := tab[r * stride + enter]
			rhs_r := tab[r * stride + n_cols]
			if !math.is_finite(a_re) || !math.is_finite(rhs_r) {
				return lp_status_solution(p, .numerical_failure, iters), iters
			}
			if a_re <= s.cfg.pivot_tol {
				continue
			}
			ratio := if rhs_r < 0.0 { 0.0 } else { rhs_r / a_re }
			if !math.is_finite(ratio) {
				continue
			}
			tie_tol := if math.is_finite(best_ratio) {
				1e-15 * math.max(1.0, math.abs(best_ratio))
			} else {
				0.0
			}
			if leave < 0 || ratio < best_ratio - tie_tol
				|| (math.abs(ratio - best_ratio) <= tie_tol && basis[r] < best_bcol) {
				best_ratio = ratio
				best_bcol = basis[r]
				leave = r
			}
		}
		if leave < 0 {
			return lp_status_solution(p, .numerical_failure, iters), iters
		}
		if !simplex_pivot(mut tab, stride, n_rows, n_cols, mut basis, active_row, is_art,
			leave, enter) {
			return lp_status_solution(p, .numerical_failure, iters), iters
		}
		iters++
	}

	w_opt := -tab[obj_off + n_cols]
	if !math.is_finite(w_opt) {
		return lp_status_solution(p, .numerical_failure, iters), iters
	}
	if w_opt > s.cfg.feasibility_tol {
		return Solution{
			problem_id: p.id
			stat:       .infeasible
			n_vars:     p.n_vars
			iters:      iters
			primal_res: w_opt
			valid:      true
		}, iters
	}
	return Solution{}, iters
}

fn (s Solver) remove_lp_artificial_basis(ctx &bctx.Context, p &Problem, shape LpTableauShape, mut tab []f64, mut basis []int, mut active_row []bool, is_art []bool, initial_iters int) !(Solution, int) {
	n_rows := shape.n_rows
	n_cols := shape.n_cols
	stride := shape.stride
	mut iters := initial_iters
	// Drive any zero-valued artificial variables out of the basis or drop redundant rows.
	// Polls context and charges the shared max_iterations pivot budget; picks largest pivot.
	for r := 0; r < n_rows; r++ {
		if !active_row[r] || !is_art[basis[r]] {
			continue
		}
		stopped_cl, sol_cl := check_lp_ctx(ctx, p.id, p.n_vars, iters)!
		if stopped_cl {
			return sol_cl, iters
		}
		r_off := r * stride
		mut piv_col := -1
		mut best_abs := s.cfg.pivot_tol
		for j := 0; j < n_cols; j++ {
			if is_art[j] {
				continue
			}
			aj := math.abs(tab[r_off + j])
			if !math.is_finite(aj) {
				return lp_status_solution(p, .numerical_failure, iters), iters
			}
			if aj > best_abs {
				best_abs = aj
				piv_col = j
			}
		}
		if piv_col >= 0 {
			if iters >= s.cfg.max_iterations {
				return lp_status_solution(p, .iteration_limit, iters), iters
			}
			if !simplex_pivot(mut tab, stride, n_rows, n_cols, mut basis, active_row, is_art,
				r, piv_col) {
				return lp_status_solution(p, .numerical_failure, iters), iters
			}
			iters++
		} else {
			rhs_val := tab[r_off + n_cols]
			if !math.is_finite(rhs_val) {
				return lp_status_solution(p, .numerical_failure, iters), iters
			}
			if math.abs(rhs_val) > s.cfg.feasibility_tol {
				return lp_status_solution(p, .infeasible, iters), iters
			}
			active_row[r] = false
		}
	}
	return Solution{}, iters
}

fn (s Solver) optimize_lp_original_objective(ctx &bctx.Context, p &Problem, shape LpTableauShape, columns LpVariableMap, sense_sign f64, mut tab []f64, mut basis []int, active_row []bool, is_art []bool, initial_iters int) !Solution {
	n_rows := shape.n_rows
	n_cols := shape.n_cols
	stride := shape.stride
	obj_off := shape.obj_off
	n_y := columns.n_y
	mut iters := initial_iters
	mut max_dual_viol := 0.0
	for {
		stopped, sol := check_lp_ctx(ctx, p.id, p.n_vars, iters)!
		if stopped {
			return sol
		}
		mut enter := -1
		max_dual_viol = 0.0
		for j := 0; j < n_cols; j++ {
			if is_art[j] {
				continue
			}
			rc := tab[obj_off + j]
			if !math.is_finite(rc) {
				return lp_status_solution(p, .numerical_failure, iters)
			}
			if -rc > max_dual_viol {
				max_dual_viol = -rc
			}
			if enter < 0 && rc < -s.cfg.optimality_tol {
				enter = j
			}
		}
		if enter < 0 {
			break
		}
		if iters >= s.cfg.max_iterations {
			return Solution{
				problem_id: p.id
				stat:       .iteration_limit
				n_vars:     p.n_vars
				iters:      iters
				dual_res:   max_dual_viol
				valid:      true
			}
		}
		leave, saw_pos_entry, valid_row := select_lp_phase_two_leaving(shape, tab, basis,
			active_row, is_art, enter, s.cfg.pivot_tol)
		if !valid_row {
			return lp_status_solution(p, .numerical_failure, iters)
		}
		if leave < 0 {
			// A genuinely positive leaving entry below pivot_tol (above 1e-14 * row_max) or an
			// unverified recession ray does NOT certify unboundedness; tiny <= 1e-14 rounding
			// residues on parallel rows defer to original-constraint ray validation.
			ray_valid := if saw_pos_entry {
				false
			} else {
				validate_lp_unbounded_ray(p, tab, stride, n_rows, n_cols, n_y, basis,
					active_row, columns.var_kind, columns.y_pos_col, columns.y_neg_col, enter, sense_sign, s.cfg)!
			}
			return Solution{
				problem_id: p.id
				stat:       if ray_valid {
					SolveStatus.unbounded
				} else {
					SolveStatus.numerical_failure
				}
				n_vars:     p.n_vars
				iters:      iters
				valid:      true
			}
		}
		if !simplex_pivot(mut tab, stride, n_rows, n_cols, mut basis, active_row, is_art,
			leave, enter) {
			return lp_status_solution(p, .numerical_failure, iters)
		}
		iters++
	}

	mut y := []f64{len: n_y}
	mut x := []f64{len: p.n_vars}
	defer {
		unsafe {
			y.free()
			x.free()
		}
	}
	for r := 0; r < n_rows; r++ {
		if active_row[r] && basis[r] < n_y {
			val := tab[r * stride + n_cols]
			y[basis[r]] = if val < 0.0 && val >= -s.cfg.feasibility_tol { 0.0 } else { val }
		}
	}
	reconstruct_lp_primal(p, y, columns.var_kind, columns.y_pos_col, columns.y_neg_col, mut x)!
	return build_optimal_lp_solution(p, x, iters, max_dual_viol, s.cfg.feasibility_tol)
}

fn select_lp_phase_two_leaving(shape LpTableauShape, tab []f64, basis []int, active_row []bool, is_art []bool, enter int, pivot_tol f64) (int, bool, bool) {
	n_rows := shape.n_rows
	n_cols := shape.n_cols
	stride := shape.stride
	mut leave := -1
	mut saw_pos_entry := false
	mut best_ratio := math.inf(1)
	mut best_bcol := max_int
	for r := 0; r < n_rows; r++ {
		if !active_row[r] {
			continue
		}
		a_re := tab[r * stride + enter]
		rhs_r := tab[r * stride + n_cols]
		if !math.is_finite(a_re) || !math.is_finite(rhs_r) {
			return -1, false, false
		}
		if a_re <= pivot_tol {
			if a_re > 0.0 {
				mut row_max := a_re
				r_off := r * stride
				for j := 0; j < n_cols; j++ {
					if is_art[j] {
						continue
					}
					av := math.abs(tab[r_off + j])
					if av > row_max {
						row_max = av
					}
				}
				if a_re > 1e-14 * row_max {
					saw_pos_entry = true
				}
			}
			continue
		}
		ratio := if rhs_r < 0.0 { 0.0 } else { rhs_r / a_re }
		if !math.is_finite(ratio) {
			continue
		}
		tie_tol := if math.is_finite(best_ratio) {
			1e-15 * math.max(1.0, math.abs(best_ratio))
		} else {
			0.0
		}
		if leave < 0 || ratio < best_ratio - tie_tol
			|| (math.abs(ratio - best_ratio) <= tie_tol && basis[r] < best_bcol) {
			best_ratio = ratio
			best_bcol = basis[r]
			leave = r
		}
	}
	return leave, saw_pos_entry, true
}
