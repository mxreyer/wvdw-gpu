// include/wvdw/spinor.hpp
#pragma once

#include <wvdw/config.hpp>
#include <wvdw/complex.hpp>
#include <cmath>

namespace wvdw{

// index type: lower, upper, lower-dotted, upper-dotted
enum class index { l, u, ld, ud };

// check if upper index
WVDW_HD constexpr bool is_upper(index ind) {
    if (ind == index::u || ind == index::ud) return true;
    return false;
}

// check if lower index
WVDW_HD constexpr bool is_lower(index ind) {
    if (ind == index::l || ind == index::ld) return true;
    return false;
}

// check if dotted index
WVDW_HD constexpr bool is_dotted(index ind) {
    if (ind == index::ld || ind == index::ud) return true;
    return false;
}

// check if dotting of two indices matches
WVDW_HD constexpr bool is_dotsmatch(index ind1, index ind2) {
    if (is_dotted(ind1) && is_dotted(ind2)) return true;
    else if (!is_dotted(ind1) && !is_dotted(ind2)) return true;
    return false;
}

// check if indices can be contracted
WVDW_HD constexpr bool is_contractable(index ind1, index ind2) {
    if (is_dotsmatch(ind1,ind2)) {
        if ((is_upper(ind1) && is_lower(ind2)) || (is_upper(ind2) && is_lower(ind1))) {
            return true;
        }
    }
    return false;
}

// dotted <-> undotted index
WVDW_HD constexpr index dot_ind(index ind) {
    switch (ind) {
        case index::l:
            return index::ld;
        case index::u:
            return index::ud;
        case index::ld:
            return index::l;   
        case index::ud:
            return index::u;
    }
}

// raise index (does nothing on index that is already upper)
WVDW_HD constexpr index raise_ind(index ind) {
    switch (ind) {
        case index::l:
            return index::u;
        case index::u:
            return index::u;
        case index::ld:
            return index::ud;   
        case index::ud:
            return index::ud;
    }
}

// lower index (does nothing on index that is already lower)
WVDW_HD constexpr index lower_ind(index ind) {
    switch (ind) {
        case index::l:
            return index::l;
        case index::u:
            return index::l;
        case index::ld:
            return index::ld;   
        case index::ud:
            return index::ld;
    }
}

// spinor with index of type I
template <typename T, index I>
struct spinor {
    complex<T> one;
    complex<T> two;
};

// dotted <-> undotted index (conjugation)
template <typename T, index I>
WVDW_HD spinor<T, dot_ind(I)> conj(spinor<T,I> phi) {
    return {conj(phi.one), conj(phi.two)};
}

// raise index
template <typename T, index I>
WVDW_HD spinor<T, raise_ind(I)> raise(spinor<T,I> phi) {
    static_assert(I == index::l || I == index::ld, "raise needs a lower index");
    return {phi.two, -phi.one};
}

// lower index
template <typename T, index I>
WVDW_HD spinor<T, lower_ind(I)> lower(spinor<T,I> phi) {
    static_assert(I == index::u || I == index::ud, "lower needs an upper index");
    return {-phi.two, phi.one};
}

//// spinor contractions
//template <typename T>
//WVDW_HD complex<T> contract(spinor<T,index::l> phi, spinor<T,index::u> psi) {
//    return phi.one*psi.one + phi.two*psi.two;
//}
//template <typename T>
//WVDW_HD complex<T> contract(spinor<T,index::u> phi, spinor<T,index::l> psi) {
//    return phi.one*psi.one + phi.two*psi.two;
//}
//template <typename T>
//WVDW_HD complex<T> contract(spinor<T,index::ld> phi, spinor<T,index::ud> psi) {
//    return phi.one*psi.one + phi.two*psi.two;
//}
//template <typename T>
//WVDW_HD complex<T> contract(spinor<T,index::ud> phi, spinor<T,index::ld> psi) {
//    return phi.one*psi.one + phi.two*psi.two;
//}

template <typename T, index I, index J>
WVDW_HD complex<T> contract(spinor<T,I> phi, spinor<T,J> psi) {
    static_assert(is_contractable(I,J),"contract needs matching indices (upper and lower, both (un)dotted)");
    return phi.one*psi.one + phi.two*psi.two;
}

// inner spinor product
template <typename T, index I>
WVDW_HD complex<T> operator*(spinor<T,I> phi, spinor<T,I> psi) {
    return phi.one*psi.two - phi.two*psi.one;
}

// spinor product with complex
template <typename T, index I>
WVDW_HD spinor<T,I> operator*(complex<T> z, spinor<T,I> phi) {
    return {z*phi.one, z*phi.two};
}
template <typename T, index I>
WVDW_HD spinor<T,I> operator*(spinor<T,I> phi, complex<T> z) {
    return {phi.one*z, phi.two*z};
}

// spinor product with real
template <typename T, index I>
WVDW_HD spinor<T,I> operator*(T r, spinor<T,I> phi) {
    return {r*phi.one, r*phi.two};
}
template <typename T, index I>
WVDW_HD spinor<T,I> operator*(spinor<T,I> phi, T r) {
    return {phi.one*r, phi.two*r};
}

// spinor division by complex
template <typename T, index I>
WVDW_HD spinor<T,I> operator/(spinor<T,I> phi, complex<T> z) {
    return {phi.one/z, phi.two/z};
}

// spinor division by real
template <typename T, index I>
WVDW_HD spinor<T,I> operator/(spinor<T,I> phi, T r) {
    return {phi.one/r, phi.two/r};
}

} // namespace wvdw