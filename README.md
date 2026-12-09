# wvdw-gpu

Helicity amplitudes on the GPU in the Weyl–van-der-Waerden spinor formalism for
massive particles, following S. Dittmaier, *Weyl–van-der-Waerden formalism for
helicity amplitudes of massive particles*, Phys. Rev. D 59 (1998) 016007,
[hep-ph/9805445](https://arxiv.org/abs/hep-ph/9805445).

> Status: work in progress. See [TODO.md](TODO.md).

## Motivation

<!-- TODO: why this formalism maps well onto GPUs (helicities as data, no warp divergence,
     symmetries as input permutations); relation to existing GPU event-generator work. -->

## Formalism

<!-- TODO: short summary of conventions (spinor metric, K_ȦB, κ_i decomposition,
     wavefunctions, gauge spinors), with equation numbers from the paper. -->

## Structure

```
include/wvdw/      header-only __host__ __device__ spinor library (float/double)
include/mcps/      phase space and monte carlo integration
include/proc/      γγ → f f̄: generic contraction (A) and compact closed form (B)
external/random123 submodule, for philox random numbers
src/               kernel launches, reduction
tests/             unit tests (host) and amplitude checks (device)
bench/             profiling scripts and results
```

## Dependencies

- [random123 (D. E. Shaw Research)](https://github.com/DEShawResearch/random123) for counter-based Philox random numbers, usable on CPU and GPU. Included as a submodule under `external/random123` after `git clone --recursive` or `git submodule update --init`. BSD-style licence, see `external/random123/LICENSE`.

## Building

```sh
git clone --recursive https://github.com/mxreyer/wvdw-gpu.git
cd wvdw-gpu
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

CUDA targets are built only when a CUDA compiler is found
(default architecture `sm_75`; override with `-DCMAKE_CUDA_ARCHITECTURES=...`).

## Validation

Host-side tests for the spinor library, phase space, Monte Carlo integration and the
γγ → f f̄ amplitude (`ctest --test-dir build`). Identities are checked in `float` and
`double` on **the same inputs**: random objects (100 per test) are drawn once in
`double` (fixed seed) and converted to the type under test. Some draws are replaced by
special cases, built directly in the type under test:

- momenta: on-axis, near-axis (transverse momentum of order 1, 10, 100, 1000 × machine
  epsilon, the region where the naive `1 - cos θ` cancels) and at rest;
- two-body phase space: very high energy, just above threshold, final state close to the
  beam axis and tiny masses.

Errors are the largest deviation from the expected value over all draws, in units of
the machine epsilon of the respective type (`float`: 1.19e-7, `double`: 2.22e-16).
The deviation is **absolute** for the library checks and the accumulator checks, and
**relative** for `twobody`, `mc volume` and `aa_ffbar` (for amplitudes, normalised to
|a| + |b| + their natural coupling size). The tolerance is a fixed multiple of epsilon.
A test fails if the error exceeds it or is NaN.

| file | check | float max (× ε) | double max (× ε) | allowed (× ε) |
|---|---|--:|--:|--:|
| complex | \|a\|\|b\| = \|ab\| | 0.98 | 1.45 | 10 |
| complex | multiplication commutes | 1.00 | 0.50 | 10 |
| complex | i² = −1 | 0.00 | 0.00 | 10 |
| complex | a a\* = \|a\|² | 0.23 | 0.24 | 10 |
| complex | (ab)/b = a | 1.12 | 1.12 | 10 |
| complex | real times complex | 0.00 | 0.00 | 10 |
| complex | real division | 0.71 | 0.50 | 10 |
| complex | unary minus | 0.00 | 0.00 | 10 |
| spinor | sign convention of ⟨φψ⟩ | 0.00 | 0.00 | 10 |
| spinor | ⟨φψ⟩ = −⟨ψφ⟩ | 1.00 | 1.00 | 10 |
| spinor | dotted product | 1.00 | 1.00 | 10 |
| spinor | Schouten identity | 3.16 | 2.69 | 20 |
| spinor | raised product, contract | 0.00 | 0.00 | 10 |
| spinor | raise / lower round trips, (φ\*)\* | 0.00 | 0.00 | 10 |
| tensor | raise / lower round trips (both indices), (K\*)\* | 0.00 | 0.00 | 10 |
| momentum | unit vector products | 0.00 | 0.00 | 10 |
| momentum | commutes, associative with scalars | 1.57 | 1.08 | 10 |
| momentum | scalar division | 0.50 | 1.00 | 10 |
| momentum | squared spatial norm | 0.00 | 0.00 | 10 |
| momentum | k² = 0 for lightlike k | 2.46 | 1.65 | 10 |
| momentum | √(k²) = m | 4.56 | 5.75 | 10 |
| momentum | K_ȦB: lower / upper / full contraction | 0.00 | 0.00 | 10 |
| momentum | K_ȦB contract first / second index | 1.01 | 1.50 | 10 |
| momentum | K_ȦB contracted with p^ȦB = 2 k·p | 4.00 | 8.00 | 10 |
| momentum | eigensystem and κ decomposition (2.15)–(2.20) | 6.00 | 4.01 | 10 |
| wavefunctions | Weyl equations for Dirac spinors | 2.52 | 3.05 | 10 |
| wavefunctions | barred Dirac spinors: Ψ̄Ψ = ±2m | 2.00 | 4.00 | 10 |
| wavefunctions | Dirac spinors: Ψ†Ψ = 2k⁰ / 2\|k\| / 0 | 4.02 | 6.00 | 10 |
| wavefunctions | ⟨φψ⟩ = ±m_f (4.8), (5.3) | 1.01 | 2.01 | 10 |
| wavefunctions | massless polarisation: Klein–Gordon, k·ε = 0 | 7.21 | 4.00 | 100 |
| wavefunctions | massless polarisation: gauge shift ∝ k | 12.21 | 12.03 | 100 |
| wavefunctions | massless polarisation: normalisation | 48.00 | 16.49 | 100 |
| twobody | energy conservation | 0.50 | 0.50 | 10 |
| twobody | momenta on shell | 3.28 | 2.52 | 10 |
| montecarlo | accumulator mean and variance | — | 0.00 | 10 |
| montecarlo | merged accumulators: mean and variance | — | 0.00 | 10 |
| montecarlo | mc volume: two-body phase space | 0.69 | 6.67 | 10 |
| aa_ffbar | unpolarised \|M\|² = analytic formula | 14.72 | 7.64 | 30 |
| aa_ffbar | parity | 0.51 | 0.47 | 10 |
| aa_ffbar | CP | 1.74 | 1.53 | 10 |
| aa_ffbar | Bose symmetry | 0.78 | 0.72 | 10 |
| aa_ffbar | rotation about the beam axis | 4.94 | 4.75 | 20 |

Parity, CP, Bose symmetry and rotation are checked for all 16 helicity configurations.

The total cross section is a statistical test, so its deviation is given in units of
the Monte Carlo error σ. It integrates the unpolarised |M|² over 10⁶ events at
√s = 1000 GeV for m_f = 162 and 479 GeV and compares with the Breit–Wheeler formula:

| file | check | float max (× σ) | double max (× σ) | allowed (× σ) |
|---|---|--:|--:|--:|
| aa_ffbar | total cross section | 0.36 | 0.36 | 3 |

Notes:

- Rows that show `0.00` involve only exact operations (sign flips, index shuffling,
  small representable numbers).
- The accumulator rows have no `float` value: sums are always accumulated in `double`,
  also for `float` weights, and checked against the `double` epsilon.
- The polarisation checks have a larger tolerance because their conditioning depends on
  the gauge spinor. The polarisation vectors scale as 1/|⟨gk⟩|, so with
  r = |⟨gk⟩| / (|g||k|) the rounding error of the normalisation is amplified by about
  2/r². The worst draw (r ≈ 0.22) reaches 48 ε in `float` and 16 ε in `double` on
  identical input. The gap is the accumulated rounding of that one draw and not a
  systematic precision loss: averaged over all draws `float` is not worse than `double`.

## Benchmarks

<!-- TODO: kernel A vs kernel B — GPU, registers/thread, occupancy, FLOPs, events/s;
     CPU baseline. Details in bench/results.md. -->

## What I learned

<!-- TODO -->
