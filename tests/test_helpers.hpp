// tests_helpers.hpp
#pragma once

#include <iostream>
#include <random>
#include <cmath>
#include <wvdw/spinor.hpp>
#include <wvdw/momentum.hpp>

namespace wvdw {

/****************************************************/
/* printing                                         */
/****************************************************/

// print complex
template <typename T>
std::ostream& operator<<(std::ostream& os, const complex<T>& a) {
    if (a.im >= 0) {
        os << a.re << "+" << a.im << "i";
    } else {
        os << a.re << "-" << -a.im << "i";
    }
    return os;
}

// print spinor
template <typename T, index I>
std::ostream& operator<<(std::ostream& os, const spinor<T, I>& phi) {
    os << "(" << phi.one << ", " << phi.two << ")";
    return os;
}

// print tensor
template <typename T, index I, index J>
std::ostream& operator<<(std::ostream& os, const tensor<T, I, J>& k) {
    os << "(" << k.oneone << ", " << k.twoone << "," << k.onetwo << ", " << k.twotwo << ")";
    return os;
}

// print momentum
template <typename T>
std::ostream& operator<<(std::ostream& os, const momentum<T>& k) {
    os << "(" << k.zero << ", " << k.one << ", " << k.two << ", " << k.three << ")";
    return os;
}

/****************************************************/
/* random number generation                         */
/****************************************************/

// generate random real
template <typename T>
T random_real(std::mt19937& gen) {
    std::uniform_real_distribution<T> dist(T(-1), T(1));
    T x = dist(gen);
    return x;
}

// generate random complex
template <typename T>
complex<T> random_complex(std::mt19937& gen) {
    std::uniform_real_distribution<T> dist(T(-1), T(1));
    T re = dist(gen);
    T im = dist(gen);
    return {re, im};
}

// generate random spinor
template <typename T, index I>
spinor<T, I> random_spinor(std::mt19937& gen) {
    auto a = wvdw::random_complex<T>(gen);
    auto b = wvdw::random_complex<T>(gen);
    return {a, b};
}

// generate random tensor
template <typename T, index I, index J>
tensor<T, I, J> random_tensor(std::mt19937& gen) {
    auto a = wvdw::random_complex<T>(gen);
    auto b = wvdw::random_complex<T>(gen);
    auto c = wvdw::random_complex<T>(gen);
    auto d = wvdw::random_complex<T>(gen);
    return {a, b, c, d};
}

// generate random momentum
template <typename T>
momentum<T> random_momentum(std::mt19937& gen) {
    std::uniform_real_distribution<T> dist_0(T(0), T(1));
    T zero = dist_0(gen);
    std::uniform_real_distribution<T> dist_spat(T(-1), T(1));
    T one = dist_spat(gen);
    T two = dist_spat(gen);
    T three = dist_spat(gen);
    return {zero, one, two, three};
}

/****************************************************/
/* convert objects in double to given type          */
/****************************************************/

// convert complex from double to T
template <typename T>
complex<T> from_dbl_to_type(complex<double> z) {
    return {T(z.re), T(z.im)};
}

// convert momentum from double to T
template <typename T>
momentum<T> from_dbl_to_type(momentum<double> k) {
    return {T(k.zero), T(k.one), T(k.two), T(k.three)};
}

// convert spinor from double to T
template <typename T, index I>
spinor<T, I> from_dbl_to_type(spinor<double, I> phi) {
    return {from_dbl_to_type<T>(phi.one), from_dbl_to_type<T>(phi.two)};
}

// convert tensor from double to T
template <typename T, index I, index J>
tensor<T, I, J> from_dbl_to_type(tensor<double, I, J> k) {
    return {from_dbl_to_type<T>(k.oneone), from_dbl_to_type<T>(k.twoone),
            from_dbl_to_type<T>(k.onetwo), from_dbl_to_type<T>(k.twotwo)};
}

// convert eigenkappas from double to T
template <typename T>
eigenkappas<T> from_dbl_to_type(eigenkappas<double> kaps) {
    return {from_dbl_to_type<T>(kaps.kap1), from_dbl_to_type<T>(kaps.kap2)};
}

/****************************************************/
/* misc.                                            */
/****************************************************/

// rotate momentum around 3-axis
template <typename T>
WVDW_HD momentum<T> rotate3(momentum<T> k, T phi) {
    using std::sin;
    using std::cos;
    T sph = sin(phi);
    T cph = cos(phi);
    return {k.zero, cph*k.one + sph*k.two, cph*k.two - sph*k.one, k.three};
}

} // namespace wvdw
