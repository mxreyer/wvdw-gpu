// include/mcps/helpers.hpp
#pragma once

#include <wvdw/config.hpp>

namespace mcps {

// kallen function lambda(a,b,c), given √a, √b, √c
template <typename T>
WVDW_HD T kallenlbdfact(T sqrta, T sqrtb, T sqrtc) {
    return (sqrta - sqrtb - sqrtc)*(sqrta + sqrtb + sqrtc)
         * (sqrta - sqrtb + sqrtc)*(sqrta + sqrtb - sqrtc);
}

template <typename T>
WVDW_HD T nonneg(T x) { return x < T(0) ? T(0) : x; }

} // namespace mcps
