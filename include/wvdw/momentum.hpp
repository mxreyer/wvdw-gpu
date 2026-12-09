// include/wvdw/momentum.hpp
#pragma once

#include <wvdw/config.hpp>
#include <wvdw/tensor.hpp>
#include <cmath>
#include <cfloat>

namespace wvdw {

// contravariant momentum components k^\mu
template <typename T>
struct momentum {
    T zero;
    T one;
    T two;
    T three;
};

// eigensystem of a momentum spinor matrix
template <typename T>
struct eigensystem {
    T lbd1;
    T lbd2;
    spinor<T, index::l> n1;
    spinor<T, index::l> n2;
};

// decomposition of momentum spinor into kappas
template <typename T>
struct eigenkappas {
    spinor<T, index::l> kap1;
    spinor<T, index::l> kap2;
};

// multiplication with scalar from left
template <typename T>
WVDW_HD momentum<T> operator*(T a, momentum<T> k) {
    return {a*k.zero, a*k.one, a*k.two, a*k.three};
}

// multiplication with scalar from right
template <typename T>
WVDW_HD momentum<T> operator*(momentum<T> k, T a) {
    return {k.zero*a, k.one*a, k.two*a, k.three*a};
}

// division by scalar
template <typename T>
WVDW_HD momentum<T> operator/(momentum<T> k, T a) {
    return {k.zero/a, k.one/a, k.two/a, k.three/a};
}

// scalar product
template <typename T>
WVDW_HD T operator*(momentum<T> k, momentum<T> p) {
    return {k.zero*p.zero - k.one*p.one - k.two*p.two - k.three*p.three};
}

// squared norm of spatial components
template <typename T>
WVDW_HD T spatnorm2(momentum<T> k) {
    return k.one*k.one + k.two*k.two + k.three*k.three;
}

// norm of spatial components
template <typename T>
WVDW_HD T spatnorm(momentum<T> k) {
    using std::sqrt;
    return sqrt(spatnorm2(k));
}

// squared invariant mass
template <typename T>
WVDW_HD T mass2(momentum<T> k) {
    return k*k;
}

// invariant mass
template <typename T>
WVDW_HD T mass(momentum<T> k) {
    using std::sqrt;
    return sqrt(mass2(k));
}

// build wvdw tensor
template <typename T>
WVDW_HD tensor<T, index::ld, index::l> vec2tensor(momentum<T> k) {
    complex<T> oneone{k.zero + k.three, T(0)};
    complex<T> twoone{k.one, -k.two};
    complex<T> onetwo{k.one, k.two};
    complex<T> twotwo{k.zero - k.three, T(0)};
    return {oneone, twoone, onetwo, twotwo};
}

// build eigensystem of wvdw tensor
template <typename T>
WVDW_HD eigensystem<T> vec2eigen(momentum<T> k, T m) {
    using std::sqrt;
    using std::hypot;
    T eps;
    if constexpr (sizeof(T) == sizeof(float)) {
        eps = FLT_EPSILON;
    } else {
        eps = DBL_EPSILON;
    }
    // particle at rest
    auto kabs = spatnorm(k);
    if (kabs <= eps*m) {
        auto n1 = spinor<T, index::l>{{T(1), T(0)}, {T(0), T(0)}};
        auto n2 = spinor<T, index::l>{{T(0), T(0)}, {-T(1), T(0)}};
        return {m, m, n1, n2};
    }
    // if kT is small, set e^iphi -> 1
    complex<T> e_iphi({T(1), T(0)});
    auto kT = hypot(k.one, k.two);
    if (kT > eps*kabs) {
        e_iphi = complex<T>{k.one/kT, k.two/kT};
    }
    // if k3~|k|, 1-costh = (|k| - k3)/|k| subtracts two ~equal numbers -> rewrite when k3>=0
    T omcosth(0);
    if (k.three >= T(0)) {
        omcosth = (kT*kT)/kabs/(kabs + k.three);
    } else {
        omcosth = (kabs - k.three)/kabs;
    }
    // if -k3~|k|, 1+costh = (|k| + k3)/|k| subtracts two ~equal numbers -> rewrite when k3<0
    T opcosth(0);
    if (k.three < T(0)) {
        opcosth = (kT*kT)/kabs/(kabs - k.three);
    } else {
        opcosth = (kabs + k.three)/kabs;
    }
    // compute n1, n2
    auto costhhalf = complex<T>{sqrt(opcosth/T(2)), T(0)};
    auto sinthhalf = complex<T>{sqrt(omcosth/T(2)), T(0)};
    auto n1 = spinor<T, index::l>{conj(e_iphi)*costhhalf, sinthhalf};
    auto n2 = spinor<T, index::l>{sinthhalf, -e_iphi*costhhalf};
    // compute lbd1, lbd2
    T lbd1 = k.zero + kabs;
    T lbd2 = (m*m)/(k.zero + kabs);
    // return the eigensystem
    return {lbd1, lbd2, n1, n2};
}

// build eigensystem of wvdw tensor, kappa version
template <typename T>
WVDW_HD eigenkappas<T> vec2eigenkap(momentum<T> k, T m) {
    using std::sqrt;
    auto keig = vec2eigen(k, m);
    auto kap1 = sqrt(keig.lbd1)*keig.n1;
    auto kap2 = sqrt(keig.lbd2)*keig.n2;
    return {kap1, kap2};
}

} // namespace wvdw
