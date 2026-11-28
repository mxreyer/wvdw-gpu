// include/wvdw/complex.hpp
#pragma once

#include <wvdw/config.hpp>
#include <cmath>

namespace wvdw{

template <typename T>
struct complex {
    T re;
    T im;
};

template <typename T>
WVDW_HD complex<T> conj(complex<T> a) {
    return {a.re, -a.im};
}

template <typename T>
WVDW_HD T abs2(complex<T> a) {
    return a.re*a.re + a.im*a.im;
}

template <typename T>
WVDW_HD T abs(complex<T> a) {
    using std::sqrt;
    return sqrt(abs2(a));
}

template <typename T>
WVDW_HD T arg(complex<T> a) {
    using std::atan2;
    return atan2(a.im,a.re);
}

template <typename T>
WVDW_HD complex<T> operator+(complex<T> a, complex<T> b) {
    return {a.re + b.re, a.im + b.im};
}

template <typename T>
WVDW_HD complex<T> operator-(complex<T> a) {
    return {-a.re, -a.im};
}

template <typename T>
WVDW_HD complex<T> operator-(complex<T> a, complex<T> b) {
    return {a.re - b.re, a.im - b.im};
}

template <typename T>
WVDW_HD complex<T> operator*(complex<T> a, complex<T> b) {
    return {a.re*b.re - a.im*b.im, a.re*b.im + a.im*b.re};
}

template <typename T>
WVDW_HD complex<T> operator*(T a, complex<T> b) {
    return {a*b.re, a*b.im};
}

template <typename T>
WVDW_HD complex<T> operator*(complex<T> a, T b) {
    return {a.re*b, a.im*b};
}

template <typename T>
WVDW_HD complex<T> operator/(complex<T> a, complex<T> b) {
    return a * conj(b) / abs2(b);
}

template <typename T>
WVDW_HD complex<T> operator/(complex<T> a, T b) {
    return {a.re/b, a.im/b};
}

} // namespace wvdw