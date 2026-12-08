// include/wvdw/wavefunctions.hpp
#pragma once

#include <wvdw/config.hpp>
#include <wvdw/spinor.hpp>
#include <wvdw/momentum.hpp>
#include <cmath>

namespace wvdw {

// dirac sign type: +1, -1
enum class diracsign {p, m};

// dirac index type: 1, 2
enum class diracindex {one, two};

// polarization index: +1, -1, 0/long
enum class polindex {p, m, l};

// polarization outgoing -> ast; incoming -> no ast
enum class polkin {out, in};

// diracsign to int
WVDW_HD constexpr int to_int(diracsign ds) {
    switch (ds) {
        case diracsign::p:
            return +1;
        case diracsign::m:
            return -1;
    }
}

// flip polindex
WVDW_HD constexpr polindex flip(polindex p) {
    switch (p) {
        case polindex::p:
            return polindex::m;
        case polindex::m:
            return polindex::p;
        case polindex::l:
            return polindex::l;
    }
}

// dirac spinor
template <typename T>
struct diracspinor {
    spinor<T, index::l>  phi;
    spinor<T, index::ud> psi;
};

// barred dirac spinor
template <typename T>
struct diracspinorbar {
    spinor<T, index::u>  phi;
    spinor<T, index::ld> psi;
};

// polarization
template <typename T, index I, index J>
using polarization = tensor<T, I, J>;

// calculate dirac spinor
template <typename T, diracsign S, diracindex I>
WVDW_HD diracspinor<T> get_diracspinor(momentum<T> k, T m) {
    auto kappas = vec2eigenkap(k, m);
    if constexpr (I == diracindex::one) {
        return {kappas.kap1, -T(to_int(S))*conj(raise(kappas.kap2))};
    } else if constexpr (I == diracindex::two) {
        return {T(to_int(S))*kappas.kap2, conj(raise(kappas.kap1))};
    }
}

// calculate barred dirac spinor
template <typename T, diracsign S, diracindex I>
WVDW_HD diracspinorbar<T> get_diracspinorbar(momentum<T> k, T m) {
    auto kappas = vec2eigenkap(k, m);
    if constexpr (I == diracindex::one) {
        return {-T(to_int(S))*raise(kappas.kap2), conj(kappas.kap1)};
    } else if constexpr (I == diracindex::two) {
        return {raise(kappas.kap1), T(to_int(S))*conj(kappas.kap2)};
    }
}

// calculate massless polarization
template <typename T, polindex I, polkin K>
WVDW_HD polarization<T, index::ld, index::l> get_polarization(spinor<T, index::l> k, spinor<T, index::l> g) {
    using std::sqrt;
    static_assert(I != polindex::l, "polarization of massless particle cannot be longitudinal");
    auto gk = g*k;
    auto sqrt2 = complex<T>{sqrt(T(2)), T(0)};
    if constexpr (I == polindex::p && K == polkin::in) {
        return sqrt2/conj(gk)*outer(conj(g), k);
    } else if constexpr (I == polindex::m && K == polkin::in) {
        return sqrt2/gk*outer(conj(k), g);
    } else if constexpr (I == polindex::p && K == polkin::out) {
        return sqrt2/gk*outer(conj(k), g);
    } else if constexpr (I == polindex::m && K == polkin::out) {
        return sqrt2/conj(gk)*outer(conj(g), k);
    }
}

// calculate massless polarization (wrapper taking four-momentum)
template <typename T, polindex I, polkin K>
WVDW_HD polarization<T, index::ld, index::l> get_polarization(momentum<T> k4, spinor<T, index::l> g) {
    auto k = vec2eigenkap(k4, T(0)).kap1;
    return get_polarization<T, I, K>(k, g);
}

} // namespace wvdw
