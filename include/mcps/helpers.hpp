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

} // namespace mcps
