// include/mcps/montecarlo.hpp
#pragma once

#include <wvdw/config.hpp>
#include <mcps/initialstate.hpp>
#include <cmath>
#include <algorithm>
#include <array>
#include <limits>
#include <random>

namespace mcps {

inline constexpr double pb_conv_fac = 3.893793721e8;

// mc accumulator
template <typename T>
struct mcres {
    T sumw   = T(0);
    T sumw2  = T(0);
    unsigned long long npts = 0;
};

template <typename T1, typename T2>
WVDW_HD void add(mcres<T1>& res, T2 weight) {
    res.sumw  += T1(weight);
    res.sumw2 += T1(weight)*T1(weight);
    res.npts++;
}

template <typename T>
WVDW_HD void merge(mcres<T>& res1, mcres<T> res2) {
    res1.sumw  += res2.sumw;
    res1.sumw2 += res2.sumw2;
    res1.npts  += res2.npts;
}

template <typename T>
WVDW_HD T meanw(mcres<T> res) {
    return res.sumw/res.npts;
}

template <typename T>
WVDW_HD T meanw2(mcres<T> res) {
    return res.sumw2/T(res.npts);
}

template <typename T>
WVDW_HD T var(mcres<T> res) {
    using std::max;
    T mu = meanw(res);
    return max(meanw2(res) - mu*mu, T(0));
}

template <typename T>
WVDW_HD T err2(mcres<T> res) {
    if (res.npts < 2) return std::numeric_limits<T>::quiet_NaN();
    return var(res)/T(res.npts - 1);
}

template <typename T>
WVDW_HD T err(mcres<T> res) {
    using std::sqrt;
    return sqrt(err2(res));
}

// convert the mean weight of a mc integral into a cross-section [picobarn];
// the jacobian for the PS integral via random variables in [0,1) is
// computed in set_fs_momenta and taken care of in the event_weight function.
template <typename T>
WVDW_HD T mean_to_xs_fac(T sqrts) {
    return pb_conv_fac*fluxfac(sqrts);
}

// event_weight is a wrapper function that returns the weight of
// event i by generating a random PS point and evaluating the integrand
// on it.
template <typename T, typename F>
WVDW_HD mcres<double> mcint(F event_weight, unsigned long long n) {
    mcres<double> res; // accumulate in double regardless of T
    for (unsigned long long i = 0; i < n; i++) {
        add(res, event_weight(i));
    }
    return res;
}

// return D uniformly distributed random numbers, from which a
// D-dim PS point is to be generated
template <typename T, int D>
std::array<T, D> uniform_random_vars(long long seed, long long event_index) {
    std::mt19937 gen(seed + D*event_index);
    auto u = std::array<T, D>{};
    for (int i = 0; i < D; ++i) {
        u[i] = T(std::uniform_real_distribution<double>(0., 1.)(gen));
    }
    return u;
}

} // namespace mcps
