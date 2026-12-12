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
		mut lhs := 0.0
		for j := 0; j < p.n_vars; j++ {
			aij := p.a_coeffs.at(base_idx + j) or { return translate_memory_error(err) }
			lhs += aij * x[j]
		}
		rhs := p.c_rhs.at(i) or { return translate_memory_error(err) }
		raw_kind := p.c_kinds.at(i) or { return translate_memory_error(err) }
		kind := decode_constraint_kind(raw_kind)!
		mut viol := 0.0
		match kind {
			.le {
				viol = lhs - rhs
			}
			.ge {
				viol = rhs - lhs
			}
			.eq {
				viol = math.abs(lhs - rhs)
			}
			.unset {
				return errors.new_literal(err_internal, .internal, 'invalid stored constraint kind')
			}
		}
		if viol > max_v {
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

fn simplex_pivot(mut tab []f64, stride int, n_rows int, n_cols int, mut basis []int, active_row []bool, r_piv int, c_piv int) {
	piv_off := r_piv * stride
	piv := tab[piv_off + c_piv]
	inv_piv := 1.0 / piv
	for j := 0; j <= n_cols; j++ {
		tab[piv_off + j] *= inv_piv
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
				tab[row_off + j] -= factor * tab[piv_off + j]
			}
			tab[row_off + c_piv] = 0.0
		}
	}
	basis[r_piv] = c_piv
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

	mut y_cost := []f64{len: n_y}
	defer {
		unsafe { y_cost.free() }
	}
	sense_sign := if p.sense_val == .maximize { -1.0 } else { 1.0 }
	for j := 0; j < p.n_vars; j++ {
		cj := sense_sign * (p.costs.at(j) or { return translate_memory_error(err) })
		match var_kind[j] {
			1 {
				y_cost[y_pos_col[j]] = cj
			}
			2 {
				y_cost[y_neg_col[j]] = -cj
			}
			3 {
				y_cost[y_pos_col[j]] = cj
				y_cost[y_neg_col[j]] = -cj
			}
			else {}
		}
	}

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

	mut n_con_rows := 0
	mut n_slacks := 0
	mut n_surplus := 0
	mut n_art := 0

	for i := 0; i < p.n_constraints; i++ {
		base_in := i * p.limits.max_vars
		mut rhs_adj := p.c_rhs.at(i) or { return translate_memory_error(err) }
		raw_kind := p.c_kinds.at(i) or { return translate_memory_error(err) }
		mut kind := decode_constraint_kind(raw_kind)!
		row_out := n_con_rows * n_y
		mut any_nonzero := false
		for j := 0; j < p.n_vars; j++ {
			aij := p.a_coeffs.at(base_in + j) or { return translate_memory_error(err) }
			if aij == 0.0 {
				continue
			}
			lj := p.lowers.at(j) or { return translate_memory_error(err) }
			uj := p.uppers.at(j) or { return translate_memory_error(err) }
			match var_kind[j] {
				0 {
					rhs_adj -= aij * lj
				}
				1 {
					rhs_adj -= aij * lj
					row_y[row_out + y_pos_col[j]] += aij
					any_nonzero = true
				}
				2 {
					rhs_adj -= aij * uj
					row_y[row_out + y_neg_col[j]] -= aij
					any_nonzero = true
				}
				else {
					row_y[row_out + y_pos_col[j]] += aij
					row_y[row_out + y_neg_col[j]] -= aij
					any_nonzero = true
				}
			}
			if !math.is_finite(rhs_adj) {
				return Solution{
					problem_id: p.id
					stat:       .numerical_failure
					n_vars:     p.n_vars
					valid:      true
				}
			}
		}
		if any_nonzero {
			for k := 0; k < n_y; k++ {
				if !math.is_finite(row_y[row_out + k]) {
					return Solution{
						problem_id: p.id
						stat:       .numerical_failure
						n_vars:     p.n_vars
						valid:      true
					}
				}
			}
		}
		if !any_nonzero {
			mut feas := true
			match kind {
				.le { feas = 0.0 <= rhs_adj + s.cfg.feasibility_tol }
				.ge { feas = 0.0 >= rhs_adj - s.cfg.feasibility_tol }
				.eq { feas = math.abs(rhs_adj) <= s.cfg.feasibility_tol }
				.unset { feas = false }
			}
			if !feas {
				return Solution{
					problem_id: p.id
					stat:       .infeasible
					n_vars:     p.n_vars
					valid:      true
				}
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

	for j := 0; j < p.n_vars; j++ {
		if var_kind[j] == 1 {
			uj := p.uppers.at(j) or { return translate_memory_error(err) }
			if !math.is_inf(uj, 1) {
				lj := p.lowers.at(j) or { return translate_memory_error(err) }
				span := uj - lj
				if !math.is_finite(span) {
					return Solution{
						problem_id: p.id
						stat:       .numerical_failure
						n_vars:     p.n_vars
						valid:      true
					}
				}
				ub_var_col << y_pos_col[j]
				ub_rhs << span
				n_slacks++
			}
		}
	}
	n_rows := n_con_rows + ub_var_col.len

	if n_rows == 0 {
		mut max_dual_viol := 0.0
		for k := 0; k < n_y; k++ {
			if y_cost[k] < -s.cfg.optimality_tol {
				return Solution{
					problem_id: p.id
					stat:       .unbounded
					n_vars:     p.n_vars
					valid:      true
				}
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
		reconstruct_lp_primal(p, y, var_kind, y_pos_col, y_neg_col, mut x)!
		return build_optimal_lp_solution(p, x, 0, max_dual_viol, s.cfg.feasibility_tol)
	}

	n_cols := n_y + n_slacks + n_surplus + n_art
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

	mut iters := 0
	obj_off := n_rows * stride

	// Phase I: minimize sum of artificial variables.
	if n_art > 0 {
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

		for {
			stopped, sol := check_lp_ctx(ctx, p.id, p.n_vars, iters)!
			if stopped {
				return sol
			}
			mut enter := -1
			for j := 0; j < n_cols; j++ {
				if tab[obj_off + j] < -s.cfg.optimality_tol {
					enter = j
					break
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
					valid:      true
				}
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
					return Solution{
						problem_id: p.id
						stat:       .numerical_failure
						n_vars:     p.n_vars
						iters:      iters
						valid:      true
					}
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
				return Solution{
					problem_id: p.id
					stat:       .numerical_failure
					n_vars:     p.n_vars
					iters:      iters
					valid:      true
				}
			}
			simplex_pivot(mut tab, stride, n_rows, n_cols, mut basis, active_row, leave,
				enter)
			iters++
		}

		w_opt := -tab[obj_off + n_cols]
		if !math.is_finite(w_opt) {
			return Solution{
				problem_id: p.id
				stat:       .numerical_failure
				n_vars:     p.n_vars
				iters:      iters
				valid:      true
			}
		}
		if w_opt > s.cfg.feasibility_tol {
			return Solution{
				problem_id: p.id
				stat:       .infeasible
				n_vars:     p.n_vars
				iters:      iters
				primal_res: w_opt
				valid:      true
			}
		}

		// Drive any zero-valued artificial variables out of the basis or drop redundant rows.
		// Polls context and charges the shared max_iterations pivot budget; picks largest pivot.
		for r := 0; r < n_rows; r++ {
			if !active_row[r] || !is_art[basis[r]] {
				continue
			}
			stopped_cl, sol_cl := check_lp_ctx(ctx, p.id, p.n_vars, iters)!
			if stopped_cl {
				return sol_cl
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
					return Solution{
						problem_id: p.id
						stat:       .numerical_failure
						n_vars:     p.n_vars
						iters:      iters
						valid:      true
					}
				}
				if aj > best_abs {
					best_abs = aj
					piv_col = j
				}
			}
			if piv_col >= 0 {
				if iters >= s.cfg.max_iterations {
					return Solution{
						problem_id: p.id
						stat:       .iteration_limit
						n_vars:     p.n_vars
						iters:      iters
						valid:      true
					}
				}
				simplex_pivot(mut tab, stride, n_rows, n_cols, mut basis, active_row, r,
					piv_col)
				iters++
			} else {
				rhs_val := tab[r_off + n_cols]
				if !math.is_finite(rhs_val) {
					return Solution{
						problem_id: p.id
						stat:       .numerical_failure
						n_vars:     p.n_vars
						iters:      iters
						valid:      true
					}
				}
				if math.abs(rhs_val) > s.cfg.feasibility_tol {
					return Solution{
						problem_id: p.id
						stat:       .infeasible
						n_vars:     p.n_vars
						iters:      iters
						valid:      true
					}
				}
				active_row[r] = false
			}
		}
	}

	// Phase II: optimize original minimization objective over non-artificial columns.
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
				return Solution{
					problem_id: p.id
					stat:       .numerical_failure
					n_vars:     p.n_vars
					iters:      iters
					valid:      true
				}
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
				return Solution{
					problem_id: p.id
					stat:       .numerical_failure
					n_vars:     p.n_vars
					iters:      iters
					valid:      true
				}
			}
			if a_re > 0.0 {
				saw_pos_entry = true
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
			// A positive leaving entry below pivot_tol or non-finite ratio does NOT prove unboundedness.
			return Solution{
				problem_id: p.id
				stat:       if saw_pos_entry {
					SolveStatus.numerical_failure
				} else {
					SolveStatus.unbounded
				}
				n_vars:     p.n_vars
				iters:      iters
				valid:      true
			}
		}
		simplex_pivot(mut tab, stride, n_rows, n_cols, mut basis, active_row, leave,
			enter)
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
	reconstruct_lp_primal(p, y, var_kind, y_pos_col, y_neg_col, mut x)!
	return build_optimal_lp_solution(p, x, iters, max_dual_viol, s.cfg.feasibility_tol)
}
