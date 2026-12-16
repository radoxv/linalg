# Mathematical Laws and Reference Oracles

This specification defines the mathematical laws and independent reference
oracles targeted by the deterministic, fixed-seed native law test suites
(`linalg_laws_test.v`, `signal/signal_laws_test.v`,
`optimize/optimize_laws_test.v`, `autodiff/autodiff_laws_test.v`). Law suites
must never reuse SUT internals to compute expected values.

## Root Module `linalg` Laws

| Law | Statement | Domain & Limits |
| --- | --- | --- |
| Blocked GEMM refinement | `gemm_into(A, B, mut dst, cfg)` matches naive triple-loop reference `alpha * op(A) * op(B) + beta * C0` for arbitrary non-multiple matrix sizes and `block_size` values (with 0-ULP bit parity in `.strict` via exact `math.fma` order along `p`) | Finite `f64`, disjoint `dst`, tolerance $O(k \cdot \epsilon \cdot \|A\| \|B\|)$ in `.approx` and 0 ULP in `.strict` |
| LU reconstruction & solve | For nonsingular $A$, $P A \approx L U$, $\det(A) \approx \text{sign}(P) \prod U_{ii}$, and $\|A x - b\|_2 / (\|A\|_F \|x\|_2 + \|b\|_2) \le C \epsilon \kappa(A)$ | Nonsingular square $A$ above `pivot_tol * ||A||_inf` |
| Column-pivoted QR orthonormality & normal equations | For $m \ge n$ full-rank $A$, $\|Q^T Q - I_n\|_F \le \tau$, $\|Q R - A P\|_F \le \tau \|A\|_F$, $|R_{00}| \ge \dots \ge |R_{n-1,n-1}|$, and least-squares residual satisfies $\|A^T (A x - b)\|_2 \le \tau \|A\|_F (\|A\|_F \|x\|_2 + \|b\|_2)$ | Full-rank $A \in \mathbb{R}^{m \times n}$, $m \ge n$ |
| Cholesky reconstruction | For SPD $A$, $L$ is lower-triangular with positive diagonal, $\|L L^T - A\|_F \le \tau \|A\|_F$, and $\log \det(A) \approx 2 \sum \ln L_{ii}$ | Symmetric ($|A_{ij} - A_{ji}| \le \text{symmetry\_tol} \cdot \|A\|_\infty$) positive definite $A$ |
| Error atomicity | Any rejected `gemv_into`, `gemm_into`, `trsv_into`, `solve_into`, `copy_l_into`, `copy_u_into`, `copy_q_into`, `copy_r_into` leaves `dst` bit-for-bit unchanged | All policy, shape, overlap, NaN, singular, non-SPD, and rank-deficient errors |

## Submodule `linalg.signal` Laws

| Law | Statement | Domain & Limits |
| --- | --- | --- |
| FFT vs direct DFT refinement | Radix-2 Cooley-Tukey, 5-smooth mixed-radix `2/3/5` Cooley-Tukey, and Bluestein arbitrary-$N$ `FftPlan` all match an independent $O(N^2)$ direct DFT reference for power-of-two, 5-smooth, prime, and non-5-smooth composite lengths | $1 \le N \le \text{max\_fft\_len}$, finite `Complex` inputs |
| FFT round-trip & Parseval conservation | `IFFT(FFT(x)) ≈ x` under `.backward` and `.ortho`; under `.ortho`, $\sum |X_k|^2 \approx \sum |x_n|^2$ (energy conservation) | $N \ge 1$, finite inputs |
| Window symmetry & endpoints | `.symmetric` windows satisfy $w[i] == w[N - 1 - i]$ ($N \ge 1$); `.periodic` length-$N$ window equals the first $N$ samples of `.symmetric` length-$(N+1)$ for all $N \ge 2$ (`N == 1` yields `[1.0]`) | $N \ge 1$ |
| FIR linearity & reset idempotence | `FIR(a*x + b*y) ≈ a*FIR(x) + b*FIR(y)` from zero state; processing after `reset()` reproduces fresh-filter output identically | Finite taps and samples |
| Overlap-save `FftFirFilter` vs direct `FirFilter` equivalence | Streaming `FftFirFilter.process_into` across arbitrary chunk sizes (1-sample, `< M`, non-multiple, multi-block) matches direct `FirFilter` sample-for-sample within block-norm-relative FFT tolerance (`<= 1e-11`); `flush_into` matches `M - 1` trailing zeros on `FirFilter`, a second `flush_into` emits zeros, and `reset()` restores fresh-filter output | Finite taps ($1 \le M \le \text{fft\_size} \le \text{max\_fft\_len}$, power-of-two `fft_size`) and finite samples (with exact causal direct fallback on blocks containing non-finite inputs under `.propagate`) |
| IIR BIBO stability gate | Schur-Cohn validation on $Q(w) = P(r w) / (a_0 r^m)$ ($r = 1 - \text{margin}$) accepts filters with $\max |p_k| < r$ and fails closed on any pole $|p_k| \ge r$, $a_0 = 0$, or non-finite recursion; accepted IIR filters have bounded impulse response | Finite coeffs, `margin` $\in (0, 1)$ |
| Resampler DC gain, anti-aliasing & chunk invariance | Steady-state unit DC output converges to $1.0$; above-output-Nyquist tones are attenuated when downsampling with low-pass polyphase filters (`taps_per_phase >= 8`, smooth window); streaming one chunk vs split sub-chunks produces identical output sample-for-sample | Positive rational `up / down`, finite samples, anti-aliasing for multi-tap low-pass configurations |

## Submodule `linalg.optimize` Laws

| Law | Statement | Domain & Limits |
| --- | --- | --- |
| LP KKT / primal-dual soundness | Every `.optimal` LP solution satisfies all original constraints within `feasibility_tol` and matches an independent reference certificate; `.infeasible` and `.unbounded` return `has_primal() == false` and `value(id) == none` | Bounded LP within shared `max_iterations` |
| Status/solution separation | `value(id)` returns `some` iff `status() in {.optimal, .approximate}` and `id` belongs to the solved problem; `.infeasible`, `.unbounded`, `.iteration_limit`, `.time_limit`, `.canceled`, `.numerical_failure` always return `none` | All LP and continuous solves |
| Cooperative cancellation & deadline monotonicity | Canceled or expired `bctx.Context` terminates deterministically with `.canceled` or `.time_limit` without returning a bogus primal solution | Valid `bctx.Context` backed by system or `base.clock.ManualClock` |
| Continuous optimality & box feasibility | Every `.optimal` continuous solution stays within $[l, u]$ and has projected-gradient $\ell_\infty$ norm $\le \text{grad\_tol}$; `.approximate` requires $\le \text{approx\_grad\_tol}$; monotonic Armijo descent ensures $f(x_{\text{final}}) \le f(x_0)$ | Smooth finite objective, feasible `x0` |

## Submodule `linalg.autodiff` Laws

| Law | Statement | Domain & Limits |
| --- | --- | --- |
| Forward vs reverse agreement | For every smooth composite scalar/vector expression, reverse-mode `Tape.backward` adjoints equal forward-mode `Dual` partial derivatives and closed-form analytic derivatives within floating-point tolerance | Smooth domain, finite inputs |
| Chain, product & accumulation rules | `d(f(g(x)))/dx == f'(g(x)) * g'(x)`, `d(u*v)/dx == u'*v + u*v'`, and `backward_accumulate(loss, s)` adds a fresh sweep contribution without double-counting prior intermediate adjoints | Smooth domain |
| Handle lifetime & isolation | On a live `Tape`, `Var` handles issued before `reset()` or from another `Tape` fail closed (`err_invalid_handle`); operating on a destroyed/zero `Tape` fails closed (`err_uninitialized`, `grad()` returns `none`) | All tape operations |
| Bounded capacity atomicity | Exceeding `TapeConfig.max_nodes` (`cap - len < required`) fails closed (`err_limit_exceeded`) leaving `tape.len()`, existing nodes, and `dst` unchanged | Any finite `max_nodes >= 1` |
