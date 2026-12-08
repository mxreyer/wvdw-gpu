// include/mcps/twobody.hpp
#pragma once

#include <wvdw/config.hpp>
#include <wvdw/momentum.hpp>
#include <cmath>
#include <algorithm>
#include <array>
#include <mcps/helpers.hpp>
#include <mcps/initialstate.hpp>
#include <mcps/montecarlo.hpp>

namespace mcps {

// set two-body PS momenta from phi and cos(theta)
template <typename T>
WVDW_HD T set_fs_momenta(wvdw::momentum<T>& p1mu, wvdw::momentum<T>& p2mu,
                         T m1, T m2, T sqrts, T phi, T cth) {

    using std::sin;
    using std::cos;
    using std::max;
    using std::sqrt;

    T m12 = m1*m1;
    T m22 = m2*m2;
    T E1  = ((sqrts - m2)*(sqrts + m2) + m12)/T(2)/sqrts;
    T E2  = ((sqrts - m1)*(sqrts + m1) + m22)/T(2)/sqrts;
    T p   = sqrt(max(kallenlbdfact(sqrts, m1, m2), T(0)))/T(2)/sqrts;

    T sph  = sin(phi);
    T cph  = cos(phi);
    T sth2 = max((T(1) - cth)*(T(1) + cth), T(0));
    T sth  = sqrt(sth2);

    p1mu = wvdw::momentum<T>{E1,  p*sth*cph,  p*sth*sph,  p*cth};
    p2mu = wvdw::momentum<T>{E2, -p*sth*cph, -p*sth*sph, -p*cth};

    // return the jacobian as weight
    return sqrt(max(kallenlbdfact(sqrts, m1, m2), T(0)))/T(32)/T(M_PI*M_PI)/sqrts/sqrts;
}

// set two-body PS momenta from two uniform random variables in [0,1) that represent phi and cos(theta)
template <typename T>
WVDW_HD T set_fs_momenta(wvdw::momentum<T>& p1mu, wvdw::momentum<T>& p2mu,
                         T m1, T m2, T sqrts, std::array<T, 2> uniform_vars) {

    T weight = set_fs_momenta(p1mu, p2mu, m1, m2, sqrts,
                              T(2)*T(M_PI)*uniform_vars[0],
                              T(2)*(uniform_vars[1] - T(0.5)));

    // return the jacobian as weight
    return T(4)*T(M_PI)*weight;
}

// set random two-body PS momenta from a random seed and event index
template <typename T>
WVDW_HD T set_fs_momenta(wvdw::momentum<T>& p1mu, wvdw::momentum<T>& p2mu,
                         T m1, T m2, T sqrts, long long seed, long long event_index) {

    auto uniform_vars = uniform_random_vars<T, 2>(seed, event_index);
    T weight = set_fs_momenta(p1mu, p2mu, m1, m2, sqrts, uniform_vars);

    return weight;
}

template <typename T, typename F>
auto mk_event_weight_function(F integrand, T m1, T m2, T sqrts, long long seed) {

    auto event_weight = [sqrts, m1, m2, seed, integrand](long long i) {
        wvdw::momentum<T> k1mu, k2mu, pmu, ppmu;
        set_is_momenta<T>(k1mu, k2mu, sqrts);
        T weight = mcps::set_fs_momenta<T>(pmu, ppmu, m1, m2, sqrts, seed, i);
        return weight*integrand(k1mu, k2mu, pmu, ppmu);
    };

    // return the jacobian as weight
    return event_weight;
}

} // namespace mcps
