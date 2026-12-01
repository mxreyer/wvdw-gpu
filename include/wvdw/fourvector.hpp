// include/wvdw/fourvector.hpp
#pragma once

#include <wvdw/config.hpp>
#include <wvdw/tensor2.hpp>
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

} // namespace wvdw