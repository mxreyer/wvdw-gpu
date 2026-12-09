// include/mcps/montecarlo.hpp
#pragma once

#include <wvdw/config.hpp>
#include <mcps/initialstate.hpp>
#include <mcps/helpers.hpp>
#include <mcps/twobody.hpp>
#include <cmath>
#include <limits>
#include <cstdint>
#include <Random123/philox.h>
#include <Random123/uniform.hpp>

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

// return D uniformly distributed random numbers
// this may be optimized by using different philox generators for double/float
// and restricting event_index to 32 bits, so that we may use
// Philox2x32 and Philox2x64, respectively, with counter (index,block).
template <typename T, int D>
WVDW_HD void uniform_random_vars(T (&u)[D], unsigned long long seed, unsigned long long event_index) {

    // function for philox random number generation
    r123::Philox4x32 rng;

    // split 64 bit event_index into two 32 bit integers
    uint64_t idx    = static_cast<uint64_t>(event_index); 
    uint32_t idx_lo = static_cast<uint32_t>(idx);         // low  32 bits
    uint32_t idx_hi = static_cast<uint32_t>(idx >> 32);   // high 32 bits 

    // split 64 bit seed into two 32 bit integers
    uint64_t sd     = static_cast<uint64_t>(seed); 
    uint32_t sd_lo  = static_cast<uint32_t>(sd);          // low  32 bits
    uint32_t sd_hi  = static_cast<uint32_t>(sd >> 32);    // high 32 bits 

    // each philox call gives us two random 64 bit integers (see below),
    // so for D random numbers we need to call it ceil(D/2) times
    uint32_t blocks((D+1)/2);
    for (uint32_t b = 0; b < blocks; ++b) {

        // use the seed as key and event_index + block number as counter
        // to generate four random 32 bit integers
        r123::Philox4x32::ctr_type counter = {{idx_lo, idx_hi, b, 0}};
        r123::Philox4x32::key_type key     = {{sd_lo, sd_hi}};
        auto r = rng(counter,key);

        // create two random 64 bit integers from the four 32 bit integers
        uint64_t w1 (uint64_t(r.v[0]) | (uint64_t(r.v[1]) << 32));
        uint64_t w2 (uint64_t(r.v[2]) | (uint64_t(r.v[3]) << 32));

        // convert the random 64bit integers into uniformly distributed doubles between 0 and 1
        double x1 = r123::u01fixedpt<double>(w1);
        double x2 = r123::u01fixedpt<double>(w2);

        u[2*b] = T(x1);
        if (2*b + 1 < D) {u[2*b + 1] = T(x2);}
    }
}

// helper struct that has a ME2 integrand member and a operator that
// takes an event index as input, creates a random PS point, and returns
// a PS weight times integrand value
template <typename T, typename F>
struct event_weight {
    F integrand;
    T sqrts, m1, m2;
    unsigned long long seed;
    WVDW_HD T operator()(unsigned long long i) const {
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
event_weight(F, T, T, T, unsigned long long) -> event_weight<T, F>;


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
