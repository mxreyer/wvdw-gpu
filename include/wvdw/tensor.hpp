// include/wvdw/tensor.hpp
#pragma once

#include <wvdw/index.hpp>
#include <wvdw/complex.hpp>
#include <wvdw/spinor.hpp>
#include <cassert>
#include <limits>

namespace wvdw {

// tensor with indices of type I and J
template <typename T, index I, index J>
struct tensor {
    complex<T> oneone;
    complex<T> twoone;
    complex<T> onetwo;
    complex<T> twotwo;
};

// sum of tensors
template <typename T, index I, index J>
WVDW_HD tensor<T, I, J> operator+(tensor<T, I, J> k, tensor<T, I, J> p) {
    return {k.oneone + p.oneone, k.twoone + p.twoone, k.onetwo + p.onetwo, k.twotwo + p.twotwo};
}

// difference of tensors
template <typename T, index I, index J>
WVDW_HD tensor<T, I, J> operator-(tensor<T, I, J> k, tensor<T, I, J> p) {
    return {k.oneone - p.oneone, k.twoone - p.twoone, k.onetwo - p.onetwo, k.twotwo - p.twotwo};
}

// unary minus
template <typename T, index I, index J>
WVDW_HD tensor<T, I, J> operator-(tensor<T, I, J> k) {
    return {-k.oneone, -k.twoone, -k.onetwo, -k.twotwo};
}

// multiply tensor with complex from left
template <typename T, index I, index J>
WVDW_HD tensor<T, I, J> operator*(complex<T> z, tensor<T, I, J> k) {
    return {z*k.oneone, z*k.twoone, z*k.onetwo, z*k.twotwo};
}

// multiply tensor with complex from right
template <typename T, index I, index J>
WVDW_HD tensor<T, I, J> operator*(tensor<T, I, J> k, complex<T> z) {
    return {k.oneone*z, k.twoone*z, k.onetwo*z, k.twotwo*z};
}

// multiply tensor with real from left
template <typename T, index I, index J>
WVDW_HD tensor<T, I, J> operator*(T r, tensor<T, I, J> k) {
    return {r*k.oneone, r*k.twoone, r*k.onetwo, r*k.twotwo};
}

// multiply tensor with real from right
template <typename T, index I, index J>
WVDW_HD tensor<T, I, J> operator*(tensor<T, I, J> k, T r) {
    return {k.oneone*r, k.twoone*r, k.onetwo*r, k.twotwo*r};
}

// dot both indices
template <typename T, index I, index J>
WVDW_HD tensor<T, dot_ind(I), dot_ind(J)> conj(tensor<T, I, J> k) {
    return {conj(k.oneone), conj(k.twoone), conj(k.onetwo), conj(k.twotwo)};
}

// raise first index
template <typename T, index I, index J>
WVDW_HD tensor<T, raise_ind(I), J> raise_first(tensor<T, I, J> k) {
    static_assert(I == index::l || I == index::ld, "raise_first needs a lower index");
    return {k.twoone, -k.oneone, k.twotwo, -k.onetwo};
}

// raise second index
template <typename T, index I, index J>
WVDW_HD tensor<T, I, raise_ind(J)> raise_second(tensor<T, I, J> k) {
    static_assert(J == index::l || J == index::ld, "raise_second needs a lower index");
    return {k.onetwo, k.twotwo, -k.oneone, -k.twoone};
}

// lower first index
template <typename T, index I, index J>
WVDW_HD tensor<T, lower_ind(I), J> lower_first(tensor<T, I, J> k) {
    static_assert(I == index::u || I == index::ud, "lower_first needs an upper index");
    return {-k.twoone, k.oneone, -k.twotwo, k.onetwo};
}

// lower second index
template <typename T, index I, index J>
WVDW_HD tensor<T, I, lower_ind(J)> lower_second(tensor<T, I, J> k) {
    static_assert(J == index::u || J == index::ud, "lower_second needs an upper index");
    return {-k.onetwo, -k.twotwo, k.oneone, k.twoone};
}

// contract both indices of two tensors
template <typename T, index I, index J, index M, index N>
WVDW_HD complex<T> contract(tensor<T, I, J> k, tensor<T, M, N> p) {
    static_assert(is_contractable(I, M) && is_contractable(J, N), "contracted indices need to match (upper and lower, both (un)dotted)");
    return k.oneone*p.oneone + k.twoone*p.twoone + k.onetwo*p.onetwo + k.twotwo*p.twotwo;
}

// contract first index only (of two tensors)
template <typename T, index I, index J, index M, index N>
WVDW_HD tensor<T, J, N> contract_first(tensor<T, I, J> k, tensor<T, M, N> p) {
    static_assert(is_contractable(I, M), "contracted indices need to match (upper and lower, both (un)dotted)");
    auto oneone = k.oneone*p.oneone + k.twoone*p.twoone;
    auto onetwo = k.oneone*p.onetwo + k.twoone*p.twotwo;
    auto twoone = k.onetwo*p.oneone + k.twotwo*p.twoone;
    auto twotwo = k.onetwo*p.onetwo + k.twotwo*p.twotwo;
    return {oneone, twoone, onetwo, twotwo};
}

// contract second index only (of two tensors)
template <typename T, index I, index J, index M, index N>
WVDW_HD tensor<T, I, M> contract_second(tensor<T, I, J> k, tensor<T, M, N> p) {
    static_assert(is_contractable(J, N), "contracted indices need to match (upper and lower, both (un)dotted)");
    auto oneone = k.oneone*p.oneone + k.onetwo*p.onetwo;
    auto onetwo = k.oneone*p.twoone + k.onetwo*p.twotwo;
    auto twoone = k.twoone*p.oneone + k.twotwo*p.onetwo;
    auto twotwo = k.twoone*p.twoone + k.twotwo*p.twotwo;
    return {oneone, twoone, onetwo, twotwo};
}

// contract first index with spinor
template <typename T, index I, index J, index M>
WVDW_HD spinor<T, J> contract_first(tensor<T, I, J> k, spinor<T, M> phi) {
    static_assert(is_contractable(I, M), "contracted indices need to match (upper and lower, both (un)dotted)");
    auto one = k.oneone*phi.one + k.twoone*phi.two;
    auto two = k.onetwo*phi.one + k.twotwo*phi.two;
    return {one, two};
}

// contract second index with spinor
template <typename T, index I, index J, index M>
WVDW_HD spinor<T, I> contract_second(tensor<T, I, J> k, spinor<T, M> phi) {
    static_assert(is_contractable(J, M), "contracted indices need to match (upper and lower, both (un)dotted)");
    auto one = k.oneone*phi.one + k.onetwo*phi.two;
    auto two = k.twoone*phi.one + k.twotwo*phi.two;
    return {one, two};
}

// outer spinor product
template <typename T, index I, index J>
WVDW_HD tensor<T, I, J> outer(spinor<T, I> phi, spinor<T, J> psi) {
    return {phi.one*psi.one, phi.two*psi.one, phi.one*psi.two, phi.two*psi.two};
}

// get components by index
template <typename T, index I, index J>
WVDW_HD complex<T> component(tensor<T, I, J> k, int i, int j) {
    assert(i >= 0 && i < 2 && j >= 0 && j < 2);
    if (i == 0 && j == 0) {
        return k.oneone;
    } else if (i == 1 && j == 0) {
        return k.twoone;
    } else if (i == 0 && j == 1) {
        return k.onetwo;
    } else if (i == 1 && j == 1) {
        return k.twotwo;
    } else {
        const T qnan = std::numeric_limits<T>::quiet_NaN();
        return complex<T>{qnan, qnan};
    }
}

} // namespace wvdw
