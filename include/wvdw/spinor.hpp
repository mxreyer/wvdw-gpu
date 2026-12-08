// include/wvdw/spinor.hpp
#pragma once

#include <wvdw/config.hpp>
#include <wvdw/index.hpp>
#include <wvdw/complex.hpp>

namespace wvdw {

// spinor with index of type I
template <typename T, index I>
struct spinor {
    complex<T> one;
    complex<T> two;
};

// dotted <-> undotted index (conjugation)
template <typename T, index I>
WVDW_HD spinor<T, dot_ind(I)> conj(spinor<T, I> phi) {
    return {conj(phi.one), conj(phi.two)};
}

// unary minus
template <typename T, index I>
WVDW_HD spinor<T, I> operator-(spinor<T, I> phi) {
    return {-phi.one, -phi.two};
}

// raise index
template <typename T, index I>
WVDW_HD spinor<T, raise_ind(I)> raise(spinor<T, I> phi) {
    static_assert(I == index::l || I == index::ld, "raise needs a lower index");
    return {phi.two, -phi.one};
}

// lower index
template <typename T, index I>
WVDW_HD spinor<T, lower_ind(I)> lower(spinor<T, I> phi) {
    static_assert(I == index::u || I == index::ud, "lower needs an upper index");
    return {-phi.two, phi.one};
}

// contract two spinors
template <typename T, index I, index J>
WVDW_HD complex<T> contract(spinor<T, I> phi, spinor<T, J> psi) {
    static_assert(is_contractable(I, J), "contract needs matching indices (upper and lower, both (un)dotted)");
    return phi.one*psi.one + phi.two*psi.two;
}

// inner spinor product
template <typename T, index I>
WVDW_HD complex<T> operator*(spinor<T, I> phi, spinor<T, I> psi) {
    return phi.one*psi.two - phi.two*psi.one;
}

// multiply spinor product with complex from left
template <typename T, index I>
WVDW_HD spinor<T, I> operator*(complex<T> z, spinor<T, I> phi) {
    return {z*phi.one, z*phi.two};
}

// multiply spinor product with complex from right
template <typename T, index I>
WVDW_HD spinor<T, I> operator*(spinor<T, I> phi, complex<T> z) {
    return {phi.one*z, phi.two*z};
}

// multiply spinor product with real from left
template <typename T, index I>
WVDW_HD spinor<T, I> operator*(T r, spinor<T, I> phi) {
    return {r*phi.one, r*phi.two};
}

// multiply spinor product with real from right
template <typename T, index I>
WVDW_HD spinor<T, I> operator*(spinor<T, I> phi, T r) {
    return {phi.one*r, phi.two*r};
}

// spinor division by complex
template <typename T, index I>
WVDW_HD spinor<T, I> operator/(spinor<T, I> phi, complex<T> z) {
    return {phi.one/z, phi.two/z};
}

// spinor division by real
template <typename T, index I>
WVDW_HD spinor<T, I> operator/(spinor<T, I> phi, T r) {
    return {phi.one/r, phi.two/r};
}

} // namespace wvdw
