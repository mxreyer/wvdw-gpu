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
include/wvdw/   header-only __host__ __device__ spinor library (float/double)
procs/          γγ → f f̄: generic contraction (A) and compact closed form (B)
src/            phase space, kernel launches, reduction
tests/          unit tests (host) and amplitude checks (device)
bench/          profiling scripts and results
```

## Building

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

CUDA targets are built only when a CUDA compiler is found
(default architecture `sm_75`; override with `-DCMAKE_CUDA_ARCHITECTURES=...`).

## Validation

Host-side unit tests for the library (`ctest --test-dir build`). Every identity is
checked in `float` and `double` on **the same inputs**: 100 random objects per test
are drawn once in `double` (fixed seed) and converted to the type under test. For
momenta the draw is followed by special cases: on-axis, near-axis (transverse momentum
of order 1, 10, 100, 1000 × machine epsilon, the region where the naive
`1 - cos θ` cancels) and at rest, which are built directly in the type under test.

Errors are the largest **absolute** deviation from the expected value over all draws,
in units of the machine epsilon of the respective type
(`float`: 1.19e-7, `double`: 2.22e-16). The tolerance is a fixed multiple of epsilon.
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
| spinor | ⟨φψ⟩ = −⟨ψφ⟩ | 1.00 | 1.00 | 10 |
| spinor | dotted product | 1.00 | 1.00 | 10 |
| spinor | Schouten identity | 3.16 | 2.69 | 20 |
| spinor | raised product, contract | 0.00 | 0.00 | 10 |
| spinor | raise / lower round trips, (φ\*)\* | 0.00 | 0.00 | 10 |
| tensor | raise / lower round trips (both indices), (K\*)\* | 0.00 | 0.00 | 10 |
| momentum | unit vector products | 0.00 | 0.00 | 10 |
| momentum | commutes, associative with scalars | 1.57 | 1.08 | 10 |
| momentum | scalar division | 0.50 | 1.00 | 10 |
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

Notes:

- Rows that show `0.00` are exact by construction (sign flips, index shuffling).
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
