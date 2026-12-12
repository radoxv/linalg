# Module `linalg.optimize` Specification

Import: `import linalg.optimize`

Numerical optimization and linear programming submodule (V6 `optimize` P2
surface). Provides bounded two-phase Simplex LP (`Problem`, `Solver`,
`Solution`, `VarId`), continuous box-constrained and unconstrained smooth
optimization (`Objective`, Barzilai-Borwein projected gradient, L-BFGS),
explicit `SolveStatus` never conflated with primal availability, and
cooperative cancellation/deadlines via `import base.context as bctx`.

## Error Codes (`192000..192999`)

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_invalid_policy` | `192001` | `invalid_input` | `.unset` enum (`Sense`, `ConstraintKind`, `ContinuousMethod`) or invalid solver config |
| `err_uninitialized` | `192002` | `invalid_input` | Zero-value or destroyed `Problem`, `Solver`, `Solution`, `Objective`, or `bctx.Context` |
| `err_invalid_problem` | `192003` | `invalid_input` | Empty problem (0 vars), `lower > upper`, infinite objective cost, or box bounds incompatible with `.lbfgs` |
| `err_invalid_variable` | `192004` | `invalid_input` | Invalid or cross-problem `VarId` |
| `err_nan_or_inf` | `192005` | `invalid_input` | Non-finite coefficient, RHS, bound (`NaN`), or initial point `x0` |
| `err_no_primal_solution` | `192006` | `invalid_input` | `copy_values_into` invoked on a `Solution` whose `status()` does not permit primal values |
| `err_invalid_limit` | `192007` | `invalid_input` | Non-positive `ProblemLimits`, `max_iterations`, or `max_evals` |
| `err_limit_exceeded` | `192008` | `limit_exceeded` | Adding a variable or constraint would exceed `ProblemLimits` |
| `err_overflow` | `192009` | `invalid_input` | Checked tableau or buffer size overflow |
| `err_allocation_failed` | `192010` | `unavailable` | Backing `memory.Buffer` allocation failed |
| `err_length_mismatch` | `192011` | `invalid_input` | Constraint coefficients, `x0`, or destination slice length mismatches problem dimension |
| `err_nil_callback` | `192012` | `invalid_input` | Nil `ObjectiveEvalFn` callback passed to `new_objective` / `new_box_objective` |
| `err_callback_failed` | `192013` | `unavailable` | User `ObjectiveEvalFn` returned an error |
| `err_internal` | `192014` | `internal` | Unexpected lower-layer dependency error |

## Common Enums & `Solution`

- `pub enum Sense { unset, minimize, maximize }`
- `pub enum ConstraintKind { unset, le, ge, eq }`
- `pub enum ContinuousMethod { unset, gradient_descent, lbfgs }`
- `pub enum SolveStatus { unset, optimal, approximate, infeasible, unbounded, iteration_limit, time_limit, canceled, numerical_failure }`
  - `has_primal()` is `true` **only** for `.optimal` and `.approximate`.
  - `.infeasible`, `.unbounded`, `.iteration_limit`, `.time_limit`, `.canceled`,
    and `.numerical_failure` never expose primal values (`value(id)` returns
    `none`, `objective()` returns `none`, `copy_values_into` returns
    `err_no_primal_solution`).
- `pub struct VarId` (opaque stack handle with `problem_id` and `index`): `is_valid() bool`, `index() int`.
- `Solution` (single owner; idempotent `destroy()`):
  - `is_valid() bool`, `status() SolveStatus`, `has_primal() bool`,
    `var_count() int`, `value(id VarId) ?f64` (checks `has_primal()` AND
    matching `problem_id`), `value_at(index int) ?f64`,
    `copy_values_into(mut dst []f64) !int`, `objective() ?f64`,
    `iterations() int`, `evaluations() int`, `primal_residual() f64`,
    `dual_residual() f64`, `destroy()`.

## Linear Programming (`optimize/lp.v`)

- `pub struct ProblemLimits { pub: max_vars int, max_constraints int }` with `validate() !` (both `> 0` and checked `max_vars * max_constraints` buffer cap).
- `Problem` (single owner; idempotent `destroy()`):
  - `new_problem(sense Sense, limits ProblemLimits) !Problem`
  - `add_variable(cost f64, lower f64, upper f64) !VarId` (`cost` finite; `lower`/`upper` non-NaN, `lower != +inf`, `upper != -inf`, `lower <= upper`; finite fixed bounds `lower == upper` allowed; must be called before any `add_constraint`, otherwise fails closed atomically with `err_invalid_problem`).
  - `add_constraint(coeffs []f64, kind ConstraintKind, rhs f64) !int` (`var_count() > 0`, `coeffs.len == var_count()`, all finite; error-atomic).
  - `is_valid() bool`, `sense() Sense`, `var_count() int`, `constraint_count() int`,
    `evaluate_objective(x []f64) !f64`, `max_constraint_violation(x []f64) !f64`, `destroy()`.
- `pub struct LpSolverConfig { pub: max_iterations int, feasibility_tol f64, optimality_tol f64, pivot_tol f64 }`
  - `validate() !` rejects `max_iterations <= 0` or any non-positive/non-finite tolerance.
  - `strict_lp_config(max_iterations int) !LpSolverConfig` (`feasibility_tol: 1e-9`, `optimality_tol: 1e-9`, `pivot_tol: 1e-12`).
- `Solver` (pure validated value; value receiver):
  - `new_solver(cfg LpSolverConfig) !Solver`, `is_valid() bool`.
  - `solve(ctx &bctx.Context, p &Problem) !Solution`:
    - Fails closed with `err_uninitialized` on uninitialized `s`, `ctx`, or `p`, or `err_invalid_problem` if `p.var_count() == 0`.
    - Transforms general bounds (`lower`, `upper`, free variables) into standard non-negative form, solves via two-phase Simplex with Bland's anti-cycling rule under one shared `max_iterations` budget across both phases, checks `ctx.check()` before and during iterations (mapping `bctx.err_canceled` -> `.canceled`, `bctx.err_deadline_exceeded` -> `.time_limit`), and verifies primal & dual residuals against the original problem coordinates before returning `.optimal`.

## Continuous Smooth Optimization (`optimize/continuous.v`)

- `pub type ObjectiveEvalFn = fn (x []f64, mut grad []f64, user_data voidptr) !f64`
- `Objective` (single owner; idempotent `destroy()`):
  - `new_objective(dim int, eval_fn ObjectiveEvalFn, user_data voidptr) !Objective`
  - `new_box_objective(lower []f64, upper []f64, eval_fn ObjectiveEvalFn, user_data voidptr) !Objective` (rejects NaN, `lower == +inf`, `upper == -inf`, `lower > upper`)
  - `is_valid() bool`, `dim() int`, `has_bounds() bool`, `evaluate_into(x []f64, mut dst []f64) !f64` (stages gradient in private buffer before writing `dst`; caller-owned callback side effects are outside rollback scope), `destroy()`.
- `pub struct ContinuousConfig { pub: method ContinuousMethod, max_iterations int, max_evals int, grad_tol f64, approx_grad_tol f64, step_tol f64, armijo_c1 f64, backtrack_ratio f64, initial_step f64, history_size int }`
  - `validate() !` rejects `.unset` method, non-positive limits/tolerances/initial_step, `approx_grad_tol < grad_tol`, `armijo_c1` or `backtrack_ratio` outside `(0, 1)`, and `history_size < 1` when `method == .lbfgs`.
  - `strict_lbfgs_config(max_iterations int, max_evals int, history_size int) !ContinuousConfig` (`grad_tol: 1e-8`, `approx_grad_tol: 1e-4`)
  - `strict_projected_gd_config(max_iterations int, max_evals int) !ContinuousConfig` (`grad_tol: 1e-8`, `approx_grad_tol: 1e-4`)
- `minimize(ctx &bctx.Context, obj &Objective, x0 []f64, cfg ContinuousConfig) !Solution`:
  - `.gradient_descent`: Barzilai-Borwein projected gradient descent with Armijo backtracking line search (supports both unconstrained and box-constrained objectives; fails closed with `err_invalid_problem` if `x0` violates explicit box bounds — never silently projects `x0`).
  - `.lbfgs`: limited-memory BFGS two-loop recursion with Armijo backtracking for unconstrained smooth objectives (rejects bounded objectives with `err_invalid_problem`).
  - Checks `ctx.check()` before the first callback, every iteration, and inside backtracking; counts every callback evaluation (including rejected line-search trials) against `max_evals`.
  - Explicit termination classification:
    - `.optimal`: projected-gradient $\ell_\infty$ norm $\le \text{grad\_tol}$ (`has_primal() == true`).
    - `.approximate`: stopped on budget (`max_iterations` / `max_evals`) or `step_tol` with a finite feasible iterate whose projected-gradient $\ell_\infty$ norm $\le \text{approx\_grad\_tol}$ (`has_primal() == true`).
    - `.iteration_limit`: budget exhausted while projected-gradient $\ell_\infty$ norm $> \text{approx\_grad\_tol}$ (`has_primal() == false`, no primal exposed).
    - `.time_limit` / `.canceled`: context deadline or cancellation (`has_primal() == false`).
    - `.numerical_failure`: non-finite objective/gradient or callback failure (`has_primal() == false`).
