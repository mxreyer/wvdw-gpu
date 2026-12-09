// include/mcps/twobody.hpp
#pragma once

#include <wvdw/config.hpp>
#include <wvdw/momentum.hpp>
#include <cmath>
#include <mcps/helpers.hpp>
#include <mcps/initialstate.hpp>

namespace mcps {

// set two-body PS momenta from phi and cos(theta)
template <typename T>
WVDW_HD T set_fs_momenta(wvdw::momentum<T>& p1mu, wvdw::momentum<T>& p2mu,
                         T m1, T m2, T sqrts, T phi, T cth) {

    using std::sin;
    using std::cos;
    using std::sqrt;

    T m12 = m1*m1;
    T m22 = m2*m2;
    T E1  = ((sqrts - m2)*(sqrts + m2) + m12)/T(2)/sqrts;
    T E2  = ((sqrts - m1)*(sqrts + m1) + m22)/T(2)/sqrts;
    T p   = sqrt(nonneg(kallenlbdfact(sqrts, m1, m2)))/T(2)/sqrts;

    T sph  = sin(phi);
    T cph  = cos(phi);
    T sth2 = nonneg((T(1) - cth)*(T(1) + cth));
    T sth  = sqrt(sth2);

    p1mu = wvdw::momentum<T>{E1,  p*sth*cph,  p*sth*sph,  p*cth};
    p2mu = wvdw::momentum<T>{E2, -p*sth*cph, -p*sth*sph, -p*cth};

    // return the jacobian as weight
    return p/T(16)/T(M_PI*M_PI)/sqrts;
}

// set two-body PS momenta from two uniform random variables in [0,1) that represent phi and cos(theta)
template <typename T>
WVDW_HD T set_fs_momenta(wvdw::momentum<T>& p1mu, wvdw::momentum<T>& p2mu,
                         T m1, T m2, T sqrts, const T (&uniform_vars)[2]) {

    T weight = set_fs_momenta(p1mu, p2mu, m1, m2, sqrts,
                              T(2)*T(M_PI)*uniform_vars[0],
                              T(2)*(uniform_vars[1] - T(0.5)));

    // return the jacobian as weight
    return T(4)*T(M_PI)*weight;
}

} // namespace mcps
