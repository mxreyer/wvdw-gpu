// include/wvdw/spinor.hpp
#pragma once

#include <wvdw/config.hpp>
#include <wvdw/complex.hpp>
#include <cmath>

namespace wvdw{

template <typename T>
struct spinor {
    complex<T> one;
    complex<T> two;
};

template <typename T>
WVDW_HD complex<T> operator*(spinor<T> phi, spinor<T> psi) {
    return phi.one*psi.two - phi.two*psi.one;
}

template <typename T>
WVDW_HD spinor<T> operator*(complex<T> z, spinor<T> phi) {
    return {z*phi.one, z*phi.two};
}

template <typename T>
WVDW_HD spinor<T> operator*(spinor<T> phi, complex<T> z) {
    return {phi.one*z, phi.two*z};
}

template <typename T>
WVDW_HD spinor<T> operator*(T r, spinor<T> phi) {
    return {r*phi.one, r*phi.two};
}

template <typename T>
WVDW_HD spinor<T> operator*(spinor<T> phi, T r) {
    return {phi.one*r, phi.two*r};
}

template <typename T>
WVDW_HD spinor<T> operator/(spinor<T> phi, complex<T> z) {
    return {phi.one/z, phi.two/z};
}

template <typename T>
WVDW_HD spinor<T> operator/(spinor<T> phi, T r) {
    return {phi.one/r, phi.two/r};
}

} // namespace wvdw