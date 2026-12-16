# Module `linalg.signal` Specification

Import: `import linalg.signal`

Digital signal processing submodule (V6 `signal` P2 surface). Provides `Complex`,
reusable `FftPlan` (radix-2 Cooley-Tukey, Stockham mixed-radix 2/3/5 for all
5-smooth lengths, and arbitrary-length Bluestein chirp-z fallback),
explicit periodic/symmetric `Window`, stateful `FirFilter`, Schur-Cohn
BIBO-stability-verified `IirFilter`, and polyphase rational FIR `Resampler`.

## Error Codes (`191000..191999`)

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_invalid_policy` | `191001` | `invalid_input` | `.unset` enum (`FftDirection`, `FftNormalization`, `WindowKind`, `WindowSymmetry`, `NanPolicy`, `AliasPolicy`) or invalid config |
| `err_uninitialized` | `191002` | `invalid_input` | Zero-value or destroyed `FftPlan`, `Window`, `FirFilter`, `IirFilter`, `Resampler`, or `TensorView` |
| `err_invalid_length` | `191003` | `invalid_input` | Non-positive FFT/window length or empty filter taps/coefficients |
| `err_length_mismatch` | `191004` | `invalid_input` | Input/destination slice length does not match plan, window, or paired buffer |
| `err_nan_or_inf` | `191005` | `invalid_input` | Non-finite sample, tap, coefficient, or output under `.reject` |
| `err_overlap_denied` | `191006` | `conflict` | Overlapping `input` and `dst` denied under `memory.AliasPolicy.forbid_overlap` |
| `err_unstable_filter` | `191007` | `invalid_input` | IIR denominator `a[0] == 0` or any pole with $|p_k| \ge 1 - \text{stability\_margin}$ |
| `err_invalid_rate` | `191008` | `invalid_input` | Non-positive `sample_rate_hz`, cutoff outside $(0, f_s/2)$, or non-positive `up`/`down` |
| `err_overflow` | `191009` | `invalid_input` | Checked length or FFT padding overflow |
| `err_allocation_failed` | `191010` | `unavailable` | Backing `memory.Buffer` allocation failed |
| `err_limit_exceeded` | `191011` | `limit_exceeded` | FFT length exceeds `max_fft_len` (`1 << 24`) |
| `err_unsupported_device` | `191012` | `unsupported` | Non-CPU `tensor.Device` view supplied to `transform_tensor_into` |
| `err_internal` | `191013` | `internal` | Unexpected lower-layer dependency error |

## `Complex` (Stack Value)

- `pub struct Complex { pub: re f64, im f64 }`
- `complex(re f64, im f64) Complex`
- Methods: `add(other Complex) Complex`, `sub(other Complex) Complex`,
  `mul(other Complex) Complex`, `conj() Complex`, `scale(factor f64) Complex`,
  `abs() f64` (overflow-safe `math.hypot`), `abs_sq() f64`, `is_finite() bool`.

## `FftPlan` (`signal/fft.v`)

- `pub enum FftDirection { unset, forward, inverse }`
- `pub enum FftNormalization { unset, unscaled, backward, ortho }`
  - `.unscaled`: factor `1.0` for both forward and inverse.
  - `.backward`: factor `1.0` for forward, `1.0 / N` for inverse.
  - `.ortho`: factor `1.0 / sqrt(N)` for both forward and inverse (energy-preserving Parseval transform).
- `pub struct FftConfig { pub: len int, sample_rate_hz f64, direction FftDirection, normalization FftNormalization, nan_policy kernels.NanPolicy }`
  - `validate() !` rejects `len <= 0` (`err_invalid_length`), `len > max_fft_len` (`err_limit_exceeded`), non-finite or `<= 0` `sample_rate_hz`, and any `.unset` enum.
- `FftPlan` (single owner; idempotent `destroy()`):
  - `new_fft_plan(cfg FftConfig) !FftPlan` (uses exact in-place radix-2 Cooley-Tukey when `len` is a power of two, Stockham auto-sort mixed-radix `2 / 3 / 5` Cooley-Tukey when `len` is `5-smooth` ($N = 2^a \cdot 3^b \cdot 5^c$), and $O(N \log N)$ Bluestein chirp-z with precomputed twiddles and scratch for all other positive lengths).
  - `is_valid() bool`, `len() int`, `sample_rate_hz() f64`, `direction() FftDirection`, `normalization() FftNormalization`, `bin_freq_hz(bin int) !f64` (overflow-safe `(f64(signed_bin) / f64(len)) * sample_rate_hz` in `[-fs/2, fs/2)` for `0 <= bin < len`).
  - `transform_into(input []Complex, mut dst []Complex, alias memory.AliasPolicy) !` (0 heap allocations per successful call; `.allow_overlap` stages safely through internal scratch so both exact in-place and shifted slice overlaps are supported; error-atomic).
  - `transform_real_into(samples []f64, mut dst []Complex) !` (requires `direction() == .forward`, failing with `err_invalid_policy` on `.inverse`; 0 heap allocations per successful call; error-atomic).
  - `transform_tensor_into(samples tensor.TensorView[f64], mut dst []Complex) !` (requires 1D CPU tensor view and `direction() == .forward`; 0 heap allocations per successful call; error-atomic).
  - `destroy()`.

## `Window` (`signal/window.v`)

- `pub enum WindowKind { unset, rectangular, hann, hamming, blackman, bartlett }`
- `pub enum WindowSymmetry { unset, periodic, symmetric }`
  - `.periodic` uses denominator $N$ (spectral analysis / FFT DFT-even; for $N \ge 2$, equals the first $N$ samples of `.symmetric` length $N + 1$; for $N == 1$, returns `[1.0]`).
  - `.symmetric` uses denominator $N - 1$ (FIR filter design; $N == 1$ yields `[1.0]`).
- `window_into(mut dst []f64, kind WindowKind, sym WindowSymmetry) !` (canonical `(mut dst, policy...)` order; 0 heap allocations; error-atomic).
- `Window` (single owner; idempotent `destroy()`):
  - `new_window(kind WindowKind, sym WindowSymmetry, n int) !Window`
  - `hann(n int, sym WindowSymmetry) !Window`
  - `hamming(n int, sym WindowSymmetry) !Window`
  - `blackman(n int, sym WindowSymmetry) !Window`
  - `is_valid() bool`, `len() int`, `kind() WindowKind`, `symmetry() WindowSymmetry`, `at(index int) !f64`, `coherent_gain() f64`, `enbw() ?f64` (`none` when uninitialized or `sum(w) == 0`, e.g. symmetric length-2 Hann), `as_view() memory.View[f64]`, `copy_into(mut dst []f64) !int`, `apply_into(samples []f64, mut dst []f64, alias memory.AliasPolicy, nan_policy kernels.NanPolicy) !`, `destroy()`.

## `FirFilter`, `FftFirFilter`, & `IirFilter` (`signal/filter.v`)

- `pub struct FirConfig { pub: sample_rate_hz f64, taps []f64, nan_policy kernels.NanPolicy }` with `validate() !`.
- `FirFilter` (direct-form single owner; idempotent `destroy()`):
  - `new_fir_filter(cfg FirConfig) !FirFilter`
  - `is_valid() bool`, `order() int`, `tap_count() int`, `sample_rate_hz() f64`, `group_delay_samples() f64` (`f64(taps.len - 1) / 2.0`),
    `process_sample(x f64) !f64`, `process_into(input []f64, mut dst []f64, alias memory.AliasPolicy) !` (error-atomic; `.allow_overlap` stages safely for both exact in-place and shifted overlaps), `reset()`, `destroy()`.
- `recommended_fft_fir_size(tap_count int) !int` (returns a power-of-two `fft_size` suited for overlap-save filtering, targeting $\ge 4 \cdot \text{tap\_count}$ with floor `64` and cap `max_fft_len`; rejects `tap_count <= 0` with `err_invalid_length` and `> max_fft_len` with `err_limit_exceeded`).
- `pub struct FftFirConfig { pub: sample_rate_hz f64, taps []f64, fft_size int, nan_policy kernels.NanPolicy }` with `validate() !` (rejects `.unset` `nan_policy`, non-positive/non-finite `sample_rate_hz`, empty or non-finite `taps`, non-power-of-two `fft_size`, `fft_size < taps.len`, and `fft_size > max_fft_len`).
- `FftFirFilter` (opt-in causal streaming overlap-save FFT FIR filter with half-length real-FFT packing; single owner; idempotent `destroy()`):
  - `new_fft_fir_filter(cfg FftFirConfig) !FftFirFilter` (uses exact binary-exponent `frexp`/`ldexp` scaling for extreme tap magnitudes and exact direct evaluation for 1-tap filters)
  - `is_valid() bool`, `order() int`, `tap_count() int`, `fft_size() int`, `block_size() int` (`fft_size - (tap_count - 1)`), `sample_rate_hz() f64`, `group_delay_samples() f64`,
    `process_into(input []f64, mut dst []f64, alias memory.AliasPolicy) !` (0 heap allocations when `input.len <= block_size()`; causal equivalence with `FirFilter` across arbitrary chunk sizes within block-norm-relative FFT tolerance $O(\epsilon \|h\|_2 \|x_{\text{block}}\|_2 \log N_{\text{fft}})$, falling back to exact causal direct convolution on blocks containing non-finite inputs under `.propagate`; error-atomic on caller `dst` and observable overlap history, excluding disposable internal scratch; `.allow_overlap` stages safely for both exact in-place and shifted overlaps),
    `flush_into(mut dst []f64) !` (emits the `order()`-sample linear-convolution tail by feeding `order()` trailing zeros and leaves internal history zeroed so a second flush emits all zeros; rejects `dst.len != order()` with `err_length_mismatch` without mutating state or `dst`),
    `reset()`, `destroy()`.
- `design_lowpass_fir_into(sample_rate_hz f64, cutoff_hz f64, mut dst []f64, window_kind WindowKind) !` (canonical `(inputs..., mut dst, policy)` order; windowed-sinc symmetric linear-phase FIR normalized to unity DC gain; rejects non-normalizable zero-sum tapers such as symmetric length-2 Hann with `err_invalid_length` without mutating `dst`).
- `pub struct IirConfig { pub: sample_rate_hz f64, b []f64, a []f64, stability_margin f64, nan_policy kernels.NanPolicy }`
  - `validate() !` rejects empty `b`/`a`, non-finite coefficients, `a[0] == 0.0`, non-finite `b[j]/a[0]` or `a[j]/a[0]`, `stability_margin` outside `(0.0, 1.0)`, and any denominator $P(z) = a_0 z^m + \dots + a_m$ whose scaled polynomial $Q(w) = P(r w) / (a_0 r^m)$ ($r = 1 - \text{stability\_margin}$) fails the Schur-Cohn reflection-coefficient recursion ($|k_d| < 1$ and finite at every step; constant denominators have no poles and pass).
- `IirFilter` (Direct Form II Transposed; single owner; idempotent `destroy()`):
  - `new_iir_filter(cfg IirConfig) !IirFilter`
  - `is_valid() bool`, `order() int`, `sample_rate_hz() f64`, `stability_margin() f64`,
    `process_sample(x f64) !f64`, `process_into(input []f64, mut dst []f64, alias memory.AliasPolicy) !` (error-atomic: snapshots state on `.reject` overflow so failed calls leave state and `dst` unchanged; `.allow_overlap` stages safely), `reset()`, `destroy()`.

## `Resampler` (`signal/resampler.v`)

- `pub struct ResamplerConfig { pub: in_rate_hz f64, up int, down int, taps_per_phase int, window_kind WindowKind, nan_policy kernels.NanPolicy }`
  - `validate() !` rejects non-positive/non-finite `in_rate_hz`, `up <= 0`, `down <= 0`, `taps_per_phase <= 0`, non-finite derived output rate, representable tap-bank overflow (`reduced_up * taps_per_phase`), or `.unset` `window_kind`/`nan_policy`.
- `Resampler` (polyphase windowed-sinc FIR resampler with unity DC gain per phase; single owner; idempotent `destroy()`):
  - `new_resampler(cfg ResamplerConfig) !Resampler` (reduces `(up, down)` by $\gcd(\text{up}, \text{down})$, designs prototype anti-aliasing lowpass FIR with cutoff $\min(0.5, 0.5 \cdot \text{up} / \text{down}) / \text{up}$ normalized to unity DC gain per polyphase branch; rejects zero-sum non-normalizable phases).
  - `is_valid() bool`, `in_rate_hz() f64`, `out_rate_hz() f64`, `up() int`, `down() int`, `taps_per_phase() int`, `latency_input_samples() f64`, `max_output_len(input_len int) !int`,
    `push_into(input []f64, mut dst []f64) !int` (requires strictly disjoint `dst` (`err_overlap_denied`) and `dst.len >= max_output_len(input.len)` (`err_length_mismatch`); error-atomic: validates input finiteness and lengths before mutating internal history/phase or `dst`), `reset()`, `destroy()`.
