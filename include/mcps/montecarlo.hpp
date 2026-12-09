// include/mcps/montecarlo.hpp
#pragma once

#include <wvdw/config.hpp>
#include <mcps/initialstate.hpp>
#include <mcps/helpers.hpp>
#include <mcps/twobody.hpp>
#include <cmath>
#include <algorithm>
#include <array>
#include <limits>
#include <random>

namespace mcps {

// conversion factor 1/GeV^2 -> pb
inline constexpr double pb_conv_fac = 3.893793721e8;

// mc accumulator
template <typename T>
struct mcres {
    T sumw   = T(0);
    T sumw2  = T(0);
    unsigned long long npts = 0;
};

// add mc point to accumulator
template <typename T1, typename T2>
WVDW_HD void add(mcres<T1>& res, T2 weight) {
    res.sumw  += T1(weight);
    res.sumw2 += T1(weight)*T1(weight);
    res.npts++;
}

// merge two mc accumulators
template <typename T>
WVDW_HD void merge(mcres<T>& res1, mcres<T> res2) {
    res1.sumw  += res2.sumw;
    res1.sumw2 += res2.sumw2;
    res1.npts  += res2.npts;
}

// compute the mean mc weight
template <typename T>
T meanw(mcres<T> res) {
    return res.sumw/res.npts;
}

// compute the mean squared mc weight
template <typename T>
T meanw2(mcres<T> res) {
    return res.sumw2/T(res.npts);
}

// compute the variance of a _single_ mc weight
template <typename T>
T var(mcres<T> res) {
    T mu = meanw(res);
    return nonneg(meanw2(res) - mu*mu);
}

// compute the variance of the _mean_ of all mc weights in the accumulator
template <typename T>
T err2(mcres<T> res) {
    if (res.npts < 2) return std::numeric_limits<T>::quiet_NaN();
    return var(res)/T(res.npts - 1);
}

// compute the error of the _mean_ of all mc weights in the accumulator
template <typename T>
T err(mcres<T> res) {
    using std::sqrt;
    return sqrt(err2(res));
}

// return D uniformly distributed random numbers, from which a
// D-dim PS point is to be generated
template <typename T, int D>
void uniform_random_vars(T (&u)[D], long long seed, long long event_index) {
    std::mt19937 gen(seed + event_index);
    for (int i = 0; i < D; ++i) {
        u[i] = T(std::uniform_real_distribution<double>(0., 1.)(gen));
    }
}

// helper struct that has a ME2 integrand member and a operator that
// takes an event index as input, creates a random PS point, and returns
// a PS weight times integrand value
template <typename T, typename F>
struct event_weight {
    F integrand;
    T sqrts, m1, m2;
    long long seed;
    WVDW_HD T operator()(long long i) const {
        wvdw::momentum<T> k1mu, k2mu, pmu, ppmu;
        T uniform_vars[2];
        uniform_random_vars<T, 2>(uniform_vars, seed, i);
        set_is_momenta<T>(k1mu, k2mu, sqrts);
        T weight = set_fs_momenta<T>(pmu, ppmu, m1, m2, sqrts, uniform_vars);
        return weight*integrand(k1mu, k2mu, pmu, ppmu);
    }
};

// deduction guide
template <typename T, typename F>
event_weight(F, T, T, T, long long) -> event_weight<T, F>;


// compute monte carlo integral of a function f, which is wrapped into
// event_weight; it returns the weight of event i by generating a random
// PS point and evaluating the integrand f on it.
template <typename T, typename F>
mcres<double> mcint(event_weight<T, F> ew, unsigned long long n) {
    mcres<double> res; // accumulate in double regardless of T
    for (unsigned long long i = 0; i < n; i++) {
        add(res, ew(i));
    }
    return res;
}

} // namespace mcps
