# TODO

Equation numbers refer to S. Dittmaier, hep-ph/9805445 (Phys. Rev. D 59 (1998) 016007).

## Step 1 — spinor library (`include/wvdw/`, header-only, `__host__ __device__`, templated on `float`/`double`)

### Implementation
- [x] `complex.hpp`: own complex type `cplx<T>` (+, −, ×, ÷, conj, abs2, sqrt of real); no `std::complex`
- [x] host/device qualifier macro (expands to nothing without `__CUDACC__`/`__HIPCC__`)
- [x] `spinor.hpp`: 2-component spinor; ε (2.2); raise/lower (2.3); ⟨φψ⟩ and ⟨φψ⟩* (2.4)
- [x] `momentum.hpp`: 4-vector; Minkowski product; K_ȦB (2.9) and K^ȦB (2.10)
- [ ] `momentum.hpp`: k → (λ₁, λ₂, n₁, n₂, κ₁, κ₂) (2.15), (2.17); massless k_A (2.20)
  - [ ] λ₂ as m²/(k⁰+|k|), not k⁰−|k|
  - [ ] n₁, n₂ without trig; k_T = 0 handled (φ = 0); stable √(|k|±k³)
- [ ] `wavefunctions.hpp`: Dirac spinors Ψ^(±)_{k,i} (3.5), Ψ̄^(±)_{k,i} (3.6), massless (3.9)
- [ ] `wavefunctions.hpp`: photon ε_±, ε*_± for a given gauge spinor (3.20)

### Tests (`tests/spinor_tests.cpp`): float and double; random momenta and momenta exactly along ±z
- [x] antisymmetry ⟨φψ⟩ = −⟨ψφ⟩, ⟨φφ⟩ = 0 (2.5)
- [x] Schouten identity (2.7)
- [x] K_ȦB P^ȦB = 2k·p (2.13)
- [x] K_ȦB K^ȦC = k² δ_B^C (2.14)
- [ ] K_ȦB = Σᵢ κ_{i,Ȧ} κ_{i,B} (2.17); massless K_ȦB = k_Ȧ k_B (2.20)
- [ ] ⟨nᵢnᵢ⟩ = 0, ⟨n₂n₁⟩ = 1 (2.18)
- [ ] ⟨κ₂κ₁⟩ = √k² = m (2.19)
- [ ] Weyl equations (3.4) for all four Ψ^(±)_{k,i}
- [ ] normalisation Ψ†Ψ = 2k⁰δ, Ψ̄Ψ = ±2mδ (3.7)
- [ ] ⟨φψ⟩ = m_f for the outgoing-fermion spinor pairs of (4.8)/(5.3), both helicities
- [ ] k·ε_± = 0 (3.13)
- [ ] ε_λ·ε*_λ′ = −δ_λλ′ (3.14)
- [ ] ε_± changes by ∝ k_Ȧk_B under a change of gauge spinor (text after Table 1)
- [ ] record max relative error per test in float vs double (feeds the README precision table)

## Step 2 — γγ → f f̄ on the GPU

### Implementation
- [ ] `procs/aa_ffbar_generic.hpp` (kernel A): Table 1 + Table 2 contraction, diagrams (a) + (b), arbitrary gauge spinors
- [ ] `procs/aa_ffbar_compact.hpp` (kernel B): (5.6) with gauge spinors (5.4); (−,+) via k₁↔k₂, (−,−) via parity (5.8)
- [ ] `src/main.cu`: phase-space kernel (one event/thread, Philox, SoA, 2→2 CM frame)
- [ ] `src/main.cu`: kernels A and B summed over 16 helicities; reduction for σ
- [ ] CPU build of the same code as baseline

### Checks (`tests/aa_ffbar_checks.cu`)
- [ ] A = B for all 16 helicities, event by event, including phase
- [ ] A independent of the choice of two arbitrary gauge spinors
- [ ] parity (5.8) and CP (5.9) numerically
- [ ] Σ|M|² and σ vs Breit–Wheeler (with Q_f⁴, N_c); **verify the reference formula independently first**
- [ ] Nsight Compute A vs B: registers/thread, occupancy, FLOPs, events/s; float vs double max rel. error → `bench/results.md`
