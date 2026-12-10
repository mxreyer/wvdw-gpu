# wvdw-gpu

Helicity amplitudes on the GPU in the Weyl–van-der-Waerden spinor formalism for
massive particles, following S. Dittmaier, *Weyl–van-der-Waerden formalism for
helicity amplitudes of massive particles*, Phys. Rev. D 59 (1998) 016007,
[hep-ph/9805445](https://arxiv.org/abs/hep-ph/9805445).

> Status: work in progress.

## Motivation

This is a small personal project for learning how to write GPU code.
I picked a nontrivial topic that I am already familiar with: in the
Monte Carlo integration of cross sections for high-energy processes, one computes
the same amplitudes for a large number of random phase-space points. This
problem is suitable for _single instruction, multiple threads (SIMT)_ processing
on a GPU. As the goal is performant code, the amplitude formulas should be
efficient as well: the Weyl–van-der-Waerden formalism is known
to produce compact analytical results for low-multiplicity processes that are
straightforward to evaluate.

Learning is guided by Claude Code, but the code is written by myself.

## Structure

```
include/           header-only __host__ __device__ libraries, float/double
include/wvdw/      spinor library
include/mcps/      phase space and Monte Carlo integration
include/proc/      γγ → ff̄: compact closed form (done), generic contraction (todo)
external/random123 submodule, for philox random numbers
src/               kernel launches (todo), reduction (todo)
tests/             unit tests and amplitude checks
bench/             profiling scripts and results (todo)
```

## Dependencies

- [random123 (D. E. Shaw Research)](https://github.com/DEShawResearch/random123)
  for counter-based Philox random numbers, usable on CPU and GPU. Included as a
  submodule under `external/random123` after `git clone --recursive` or
  `git submodule update --init`. BSD-style licence, see `external/random123/LICENSE`.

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
`γγ → ff̄` amplitude (`ctest --test-dir build`). Identities from the paper are checked
in `float` and `double` on the same inputs.

Parity, CP, Bose symmetry and rotation are checked for all 16 helicity configurations
of the amplitude for `γγ → ff̄`.

The total `γγ → ff̄` cross section (obtained via MC integration) is cross-checked
against the Breit–Wheeler formula.

Device-side test: (todo)

## Benchmarks

<!-- TODO: generic contraction kernel vs compact closed form kernel — GPU,
     registers/thread, occupancy, FLOPs, events/s;
     CPU baseline. Details in bench/results.md. -->

(todo)

## License

MIT, see [LICENSE](LICENSE). The bundled `external/random123` submodule has its own
BSD-style licence.
