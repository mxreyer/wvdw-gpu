// include/mcps/montecarlo.hpp
#pragma once

#include <wvdw/config.hpp>
#include <cmath>
#include <algorithm>
#include <limits>

namespace mcps{

// mc accumulator
template <typename T>
struct mcres {
    T sumw   = T(0);
    T sumw2  = T(0);
    unsigned long long npts = 0;
};

template<typename T1, typename T2>
WVDW_HD void add(mcres<T1>& res, T2 weight) {
    res.sumw  += T1(weight);
    res.sumw2 += T1(weight)*T1(weight);
    res.npts  ++;
}

template<typename T>
WVDW_HD void merge(mcres<T>& res1, mcres<T> res2) {
    res1.sumw  += res2.sumw;
    res1.sumw2 += res2.sumw2;
    res1.npts  += res2.npts;
}

template<typename T>
WVDW_HD T meanw(mcres<T> res) {
    return res.sumw/res.npts;
}

template<typename T>
WVDW_HD T meanw2(mcres<T> res) {
    return res.sumw2/T(res.npts);
}

template<typename T>
WVDW_HD T var(mcres<T> res) {
    using std::max;
    T mu = meanw(res);
    return max(meanw2(res) - mu*mu,T(0));
}

template<typename T>
WVDW_HD T err2(mcres<T> res) {
    if (res.npts < 2) return std::numeric_limits<T>::quiet_NaN();
    return var(res)/T(res.npts-1);
}


} // namespace mcps