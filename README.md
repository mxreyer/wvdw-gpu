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

<!-- TODO: table of checks — identity, precision (float/double), max relative error, status. -->

## Benchmarks

<!-- TODO: kernel A vs kernel B — GPU, registers/thread, occupancy, FLOPs, events/s;
     CPU baseline. Details in bench/results.md. -->

## What I learned

<!-- TODO -->
