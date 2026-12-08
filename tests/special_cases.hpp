// special_cases.hpp
#pragma once

#include <cmath>
#include <limits>
#include <wvdw/momentum.hpp>

// overwrite random test momentum/mass i with special test case (massive)
template <typename T>
void set_special_test_mom(const int i, wvdw::momentum<T>& k, T& m) {
    T eps = std::numeric_limits<T>::epsilon();
    switch (i) {
        case 0:
            // m remains random
            k = wvdw::momentum<T>{T(0), T(0), T(0), T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        case 1:
            // m remains random
            k = wvdw::momentum<T>{T(0), T(0), T(0), -T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        case 2:
            // m remains random
            k = wvdw::momentum<T>{T(0), T(0), T(0), T(0)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        case 3:
            // m remains random
            k = wvdw::momentum<T>{T(0), eps*T(1), T(0), T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        case 4:
            // m remains random
            k = wvdw::momentum<T>{T(0), eps*T(10), T(0), T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        case 5:
            // m remains random
            k = wvdw::momentum<T>{T(0), eps*T(100), T(0), T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        case 6:
            // m remains random
            k = wvdw::momentum<T>{T(0), eps*T(1000), T(0), T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        case 7:
            // m remains random
            k = wvdw::momentum<T>{T(0), eps*T(1), T(0), -T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        case 8:
            // m remains random
            k = wvdw::momentum<T>{T(0), eps*T(10), T(0), -T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        case 9:
            // m remains random
            k = wvdw::momentum<T>{T(0), eps*T(100), T(0), -T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        case 10:
            // m remains random
            k = wvdw::momentum<T>{T(0), eps*T(1000), T(0), -T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
    }
}

// overwrite random test momentum/mass i with special test case (massless)
template <typename T>
void set_special_test_mom_massless(const int i, wvdw::momentum<T>& k, T& m) {
    T eps = std::numeric_limits<T>::epsilon();
    switch (i) {
        case 11:
            m = T(0);
            k = wvdw::momentum<T>{T(0), T(0), T(0), T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        case 12:
            m = T(0);
            k = wvdw::momentum<T>{T(0), T(0), T(0), -T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        // massless particle cannot be at rest
        //case 13:
        //    m = T(0);
        //    k = wvdw::momentum<T>{T(0), T(0), T(0), T(0)};
        //    k.zero = sqrt(spatnorm2(k) + m*m);
        //    break;
        case 14:
            m = T(0);
            k = wvdw::momentum<T>{T(0), eps*T(1), T(0), T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        case 15:
            m = T(0);
            k = wvdw::momentum<T>{T(0), eps*T(10), T(0), T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        case 16:
            m = T(0);
            k = wvdw::momentum<T>{T(0), eps*T(100), T(0), T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        case 17:
            m = T(0);
            k = wvdw::momentum<T>{T(0), eps*T(1000), T(0), T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        case 18:
            m = T(0);
            k = wvdw::momentum<T>{T(0), eps*T(1), T(0), -T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        case 19:
            m = T(0);
            k = wvdw::momentum<T>{T(0), eps*T(10), T(0), -T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        case 20:
            m = T(0);
            k = wvdw::momentum<T>{T(0), eps*T(100), T(0), -T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        case 21:
            m = T(0);
            k = wvdw::momentum<T>{T(0), eps*T(1000), T(0), -T(1)};
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
        case 22:
            m = T(0);
            // k remains random
            k.zero = sqrt(spatnorm2(k) + m*m);
            break;
    }
}

// overwrite random 2-body ps parameters i with special test case
template <typename T>
void set_special_test_psparam(const int i, T& sqrts, T& m1, T& m2, T& cth) {
    T eps = std::numeric_limits<T>::epsilon();
    switch (i) {
        case 0:
            // very high energy
            sqrts = T(1000000);
            break;
        case 1:
            // just above threshold
            m1 = m2 = sqrts*(T(0.5) - eps*T(10));
            break;
        case 2:
            // just above threshold
            m1 = m2 = sqrts*(T(0.5) - eps*T(100));
            break;
        case 3:
            // just above threshold
            m1 = m2 = sqrts*(T(0.5) - eps*T(1000));
            break;
        case 4:
            // p close to beam axis 1
            cth = T(1) - eps*T(10);
            break;
        case 5:
            // p close to beam axis 1
            cth = T(1) - eps*T(100);
            break;
        case 6:
            // p close to beam axis 1
            cth = T(1) - eps*T(1000);
            break;
        case 7:
            // p close to beam axis 2
            cth = -T(1) + eps*T(10);
            break;
        case 8:
            // p close to beam axis 2
            cth = -T(1) + eps*T(100);
            break;
        case 9:
            // p close to beam axis 2
            cth = -T(1) + eps*T(1000);
            break;
        case 10:
            // tiny mass
            m1 = m2 = eps*T(10);
            break;
        case 11:
            // tiny mass
            m1 = m2 = eps*T(100);
            break;
        case 12:
            // tiny mass
            m1 = m2 = eps*T(1000);
            break;
    }
}
