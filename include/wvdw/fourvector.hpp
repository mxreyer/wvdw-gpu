// include/wvdw/fourvector.hpp
#pragma once

#include <wvdw/config.hpp>
#include <wvdw/tensor2.hpp>
#include <limits>
#include <cmath>

namespace wvdw{

// contravariant four-vector components v^\mu
template <typename T>
struct fourvector {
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
    spinor<T,index::l> n1;
    spinor<T,index::l> n2;
};

// decomposition of momentum spinor into kappas
template <typename T>
struct eigenkappas {
    spinor<T,index::l> kap1;
    spinor<T,index::l> kap2;
};


// multiplication with scalar
template <typename T>
WVDW_HD fourvector<T> operator*(T a, fourvector<T> v) {
    return {a*v.zero, a*v.one, a*v.two, a*v.three};
}
template <typename T>
WVDW_HD fourvector<T> operator*(fourvector<T> v, T a) {
    return {v.zero*a, v.one*a, v.two*a, v.three*a};
}

// division by scalar
template <typename T>
WVDW_HD fourvector<T> operator/(fourvector<T> v, T a) {
    return {v.zero/a, v.one/a, v.two/a, v.three/a};
}

// scalar product
template <typename T>
WVDW_HD T operator*(fourvector<T> v, fourvector<T> w) {
    return {v.zero*w.zero - v.one*w.one - v.two*w.two - v.three*w.three};
}

// norm of spatial components
template <typename T>
WVDW_HD T spatnorm2(fourvector<T> v) {
    return v.one*v.one + v.two*v.two + v.three*v.three;
}
template <typename T>
WVDW_HD T spatnorm(fourvector<T> v) {
    using std::sqrt;
    return sqrt(spatnorm2(v));
}

// invariant mass
template <typename T>
WVDW_HD T mass2(fourvector<T> v) {
    return v*v;
}
template <typename T>
WVDW_HD T mass(fourvector<T> v) {
    using std::sqrt;
    return sqrt(mass2(v));
}

// build wvdw tensor
template <typename T>
WVDW_HD tensor2<T,index::ld,index::l> vec2tensor2(fourvector<T> v) {
    complex<T> oneone{v.zero+v.three,T(0)};
    complex<T> twoone{v.one,-v.two};
    complex<T> onetwo{v.one,v.two};
    complex<T> twotwo{v.zero-v.three,T(0)};
    return{oneone,twoone,onetwo,twotwo};
}

// build eigensystem of wvdw tensor
template <typename T>
WVDW_HD eigensystem<T> vec2eigen(fourvector<T> k, T m) {
    using std::sqrt;
    using std::hypot;
    T eps(std::numeric_limits<T>::epsilon());
    // particle at rest
    auto kabs = spatnorm(k);
    if (kabs <= eps * m) {
        auto n1 = spinor<T,index::l>{{T(1),T(0)},{T(0),T(0)}};
        auto n2 = spinor<T,index::l>{{T(0),T(0)},{-T(1),T(0)}};
        return{m,m,n1,n2};
    }
    // if kT is small, set e^iphi -> 1
    complex<T> e_iphi({T(1),T(0)});
    auto kT = hypot(k.one, k.two); 
    if (kT > eps * kabs) {
        e_iphi = complex<T>{k.one/kT,k.two/kT};
    }
    // if k3~|k|, 1-costh = (|k| - k3)/|k| subtracts two ~equal numbers -> rewrite when k>=0
    T omcosth(0);
    if (k.three >= T(0)) {
        omcosth = (kT*kT)/kabs/(kabs + k.three);
    } else {
        omcosth = (kabs - k.three)/kabs;
    }
    // if -k3~|k|, 1+costh = (|k| + k3)/|k| subtracts two ~equal numbers -> rewrite when k<0 
    T opcosth(0);
    if (k.three < T(0)) {
        opcosth = (kT*kT)/kabs/(kabs - k.three);
    } else {
        opcosth = (kabs + k.three)/kabs;
    }
    // compute n1, n2
    auto costhhalf = complex<T>{sqrt(opcosth/T(2)),T(0)};
    auto sinthhalf = complex<T>{sqrt(omcosth/T(2)),T(0)};  
    auto n1 = spinor<T,index::l>{conj(e_iphi)*costhhalf,sinthhalf};
    auto n2 = spinor<T,index::l>{sinthhalf,-e_iphi*costhhalf};
    // compute lbd1, lbd2
    T lbd1 = k.zero + kabs;
    T lbd2 = (m*m)/(k.zero + kabs);
    //return the eigensystem
    return{lbd1,lbd2,n1,n2};
}

// build eigensystem of wvdw tensor, normalized kappa version
template <typename T>
WVDW_HD eigenkappas<T> vec2eigenkap(fourvector<T> k, T m) {
    using std::sqrt;
    auto keig = vec2eigen(k,m);
    auto kap1 = sqrt(keig.lbd1)*keig.n1;
    auto kap2 = sqrt(keig.lbd2)*keig.n2;
    return{kap1,kap2};
}

} // namespace wvdw
