// include/mcps/initialstate.hpp
#pragma once

#include <wvdw/config.hpp>
#include <wvdw/momentum.hpp>

namespace mcps {

// set IS momenta
template <typename T>
WVDW_HD void set_is_momenta(wvdw::momentum<T>& k1mu, wvdw::momentum<T>& k2mu, T sqrts) {
    T E  = sqrts/T(2);
    k1mu = E*wvdw::momentum<T>{1., 0., 0.,  1.};
    k2mu = E*wvdw::momentum<T>{1., 0., 0., -1.};
}

// compute flux factor
template <typename T>
WVDW_HD T fluxfac(T sqrts) {
    return T(0.5)/sqrts/sqrts;
}

} // namespace mcps
