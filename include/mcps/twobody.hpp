// include/mcps/twobody.hpp
#pragma once

#include <wvdw/config.hpp>
#include <wvdw/momentum.hpp>
#include <algorithm>
#include <cmath>

namespace mcps{

template <typename T>
WVDW_HD void set_is_momenta(wvdw::momentum<T>& k1mu, wvdw::momentum<T>& k2mu,T sqrts){
    T E  = sqrts/T(2);
    k1mu = E * wvdw::momentum<T>{1., 0., 0.,  1.};
    k2mu = E * wvdw::momentum<T>{1., 0., 0., -1.};
}

template <typename T>
WVDW_HD T kallenlbdfact(T sqrta, T sqrtb, T sqrtc){
    return (sqrta - sqrtb - sqrtc) * (sqrta + sqrtb + sqrtc)
         * (sqrta - sqrtb + sqrtc) * (sqrta + sqrtb - sqrtc);
}

template <typename T>
WVDW_HD void set_fs_momenta(wvdw::momentum<T>& p1mu, wvdw::momentum<T>& p2mu,
                       T m1, T m2, T sqrts, T phi, T cth){
    using std::sin;
    using std::cos;
    using std::max;

    T m12 = m1*m1;
    T m22 = m2*m2;
    T E1  = ((sqrts - m2)*(sqrts + m2) + m12)/T(2)/sqrts;
    T E2  = ((sqrts - m1)*(sqrts + m1) + m22)/T(2)/sqrts;
    T p   = sqrt(max(kallenlbdfact(sqrts,m1,m2), T(0)))/T(2)/sqrts;

    T sph  = sin(phi);
    T cph  = cos(phi);
    T sth2 = max( (T(1)-cth)*(T(1)+cth), T(0));
    T sth  = sqrt(sth2);

    p1mu = wvdw::momentum<T>{E1,  p*sth*cph,  p*sth*sph,  p*cth};
    p2mu = wvdw::momentum<T>{E2, -p*sth*cph, -p*sth*sph, -p*cth};
}

} // namespace mcps