// include/wvdw/config.hpp
#pragma once

#if defined(__CUDACC__) || defined(__HIPCC__)
    #define WVDW_HD __host__ __device__
#else
    #define WVDW_HD
#endif
