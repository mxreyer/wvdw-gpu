// include/wvdw/complex.hpp
#pragma once

#include <wvdw/config.hpp>
#include <cmath>

namespace wvdw {

// complex number
template <typename T>
struct complex {
    T re;
    T im;
};

// conjugation
template <typename T>
WVDW_HD complex<T> conj(complex<T> a) {
    return {a.re, -a.im};
}

// absolute value squared
template <typename T>
WVDW_HD T abs2(complex<T> a) {
    return a.re*a.re + a.im*a.im;
}

// absolute value
template <typename T>
WVDW_HD T abs(complex<T> a) {
    using std::sqrt;
    return sqrt(abs2(a));
}

// complex argument
template <typename T>
WVDW_HD T arg(complex<T> a) {
    using std::atan2;
    return atan2(a.im, a.re);
}

// addition
template <typename T>
WVDW_HD complex<T> operator+(complex<T> a, complex<T> b) {
    return {a.re + b.re, a.im + b.im};
}

// unary minus
template <typename T>
WVDW_HD complex<T> operator-(complex<T> a) {
    return {-a.re, -a.im};
}

// subtraction
template <typename T>
WVDW_HD complex<T> operator-(complex<T> a, complex<T> b) {
    return {a.re - b.re, a.im - b.im};
}

// multiplication of complex numbers
template <typename T>
WVDW_HD complex<T> operator*(complex<T> a, complex<T> b) {
    return {a.re*b.re - a.im*b.im, a.re*b.im + a.im*b.re};
}

// multiplication with real number from left
template <typename T>
WVDW_HD complex<T> operator*(T a, complex<T> b) {
    return {a*b.re, a*b.im};
}

// multiplication with real number from right
template <typename T>
WVDW_HD complex<T> operator*(complex<T> a, T b) {
    return {a.re*b, a.im*b};
}

// division of complex numbers
template <typename T>
WVDW_HD complex<T> operator/(complex<T> a, complex<T> b) {
    return a*conj(b)/abs2(b);
}

// division of complex number by real number
template <typename T>
WVDW_HD complex<T> operator/(complex<T> a, T b) {
    return {a.re/b, a.im/b};
}

} // namespace wvdw
