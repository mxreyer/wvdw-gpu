// include/wvdw/wavefunctions.hpp
#pragma once

#include <wvdw/config.hpp>
#include <wvdw/spinor.hpp>
#include <wvdw/fourvector.hpp>
#include <cmath>

namespace wvdw{

// dirac sign type: +1, -1
enum class diracsign {p, m};

// diracsign to int
WVDW_HD constexpr int to_int(diracsign ds) {
   switch (ds) {
        case diracsign::p:
            return +1;
        case diracsign::m:
            return -1;
    }
}

// dirac index type: 1, 2
enum class diracindex {one, two};

// dirac spinor
template <typename T>
struct diracspinor {
    spinor<T,index::l>  phi;
    spinor<T,index::ud> psi;
};

//barred dirac spinor
template <typename T>
struct diracspinorbar {
    spinor<T,index::u>  phi;
    spinor<T,index::ld> psi;
};

// calculate dirac spinor
template <typename T, diracsign S, diracindex I>
WVDW_HD diracspinor<T> get_diracspinor(fourvector<T> k, T m) {
    auto kappas = vec2eigenkap(k, m);
    if constexpr (I == diracindex::one) {
        return {kappas.kap1,-T(to_int(S))*conj(raise(kappas.kap2))};
    } else if constexpr (I == diracindex::two) {
        return {T(to_int(S))*kappas.kap2,conj(raise(kappas.kap1))};
    } 
}

// calculate barred dirac spinor
template <typename T, diracsign S, diracindex I>
WVDW_HD diracspinorbar<T> get_diracspinorbar(fourvector<T> k, T m) {
    auto kappas = vec2eigenkap(k, m);
    if constexpr (I == diracindex::one) {
        return {-T(to_int(S))*raise(kappas.kap2),conj(kappas.kap1)};
    } else if constexpr (I == diracindex::two) {
        return {raise(kappas.kap1),T(to_int(S))*conj(kappas.kap2)};
    } 
}

} // namespace wvdw
