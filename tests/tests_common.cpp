// complex_tests.cpp

#include <iostream>
#include <string>
#include <limits>
#include <random>
#include <wvdw/spinor.hpp>
#include <wvdw/momentum.hpp>
#include <wvdw/wavefunctions.hpp>

namespace wvdw {

// print complex
template <typename T>
std::ostream& operator<<(std::ostream& os, const complex<T>& a) {
    if (a.im>=0) {
        os << a.re << "+" << a.im << "i";
    } else {
        os << a.re << "-" << -a.im << "i";
    }
    return os;
}

// print spinor
template <typename T, index I>
std::ostream& operator<<(std::ostream& os, const spinor<T,I>& phi) {
    os << "(" << phi.one << ", " << phi.two << ")";
    return os;
}

// print tensor2
template <typename T, index I, index J>
std::ostream& operator<<(std::ostream& os, const tensor2<T,I,J>& k) {
    os << "(" << k.oneone << ", " << k.twoone << "," << k.onetwo << ", " << k.twotwo << ")";
    return os;
}

// print momentum
template <typename T>
std::ostream& operator<<(std::ostream& os, const momentum<T>& k) {
    os << "(" << k.zero << ", " << k.one << ", " << k.two << ", " << k.three << ")";
    return os;
}

// generate random real
template <typename T>
T random_real(std::mt19937& gen) {
    std::uniform_real_distribution<T> dist(T(-1),T(1));
    T x = dist(gen);
    return x;
}

// generate random complex
template <typename T>
complex<T> random_complex(std::mt19937& gen) {
    std::uniform_real_distribution<T> dist(T(-1),T(1));
    T re = dist(gen);
    T im = dist(gen);
    return {re, im};
}

// generate random spinor
template <typename T, index I>
spinor<T,I> random_spinor(std::mt19937& gen) {
    auto a = wvdw::random_complex<T>(gen);
    auto b = wvdw::random_complex<T>(gen);
    return {a, b};
}

// generate random tensor2
template <typename T, index I, index J>
tensor2<T,I,J> random_tensor2(std::mt19937& gen) {
    auto a = wvdw::random_complex<T>(gen);
    auto b = wvdw::random_complex<T>(gen);
    auto c = wvdw::random_complex<T>(gen);
    auto d = wvdw::random_complex<T>(gen);
    return {a, b, c, d};
}

// generate random momentum 
template <typename T>
momentum<T> random_momentum(std::mt19937& gen) {
    std::uniform_real_distribution<T> dist_0(T(0),T(1));
    T zero = dist_0(gen);
    std::uniform_real_distribution<T> dist_spat(T(-1),T(1));
    T one = dist_spat(gen);
    T two = dist_spat(gen);
    T three = dist_spat(gen);
    return {zero, one, two, three};
}

} // namespace wvdw

inline int failures(0);

// test harness
template <typename T>
void check(const std::string& name, T error, int factor) {
    T tol = factor * std::numeric_limits<T>::epsilon();
    if (!(error <= tol)) { // in contrast to error>tol, this makes NaN fail
        std::cout << "FAIL " << name << " error=" << error << "\n";
        ++failures;
    }
}

// overwrite random test momentum/mass i with special test case (massive)
template <typename T>
void set_special_test_mom(const int i, wvdw::momentum<T>& k, T& m){
    T eps = std::numeric_limits<T>::epsilon();
    switch (i) {
        case 0:
            // m remains random
            k = wvdw::momentum<T>{T(0),T(0),T(0),T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        case 1:
            // m remains random
            k = wvdw::momentum<T>{T(0),T(0),T(0),-T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        case 2:
            // m remains random
            k = wvdw::momentum<T>{T(0),T(0),T(0),T(0)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        case 3:
            // m remains random
            k = wvdw::momentum<T>{T(0),eps*T(1),T(0),T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        case 4:
            // m remains random
            k = wvdw::momentum<T>{T(0),eps*T(10),T(0),T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        case 5:
            // m remains random
            k = wvdw::momentum<T>{T(0),eps*T(100),T(0),T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        case 6:
            // m remains random
            k = wvdw::momentum<T>{T(0),eps*T(1000),T(0),T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        case 7:
             // m remains random
            k = wvdw::momentum<T>{T(0),eps*T(1),T(0),-T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        case 8:
              // m remains random
            k = wvdw::momentum<T>{T(0),eps*T(10),T(0),-T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        case 9:
            // m remains random
            k = wvdw::momentum<T>{T(0),eps*T(100),T(0),-T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        case 10:
            // m remains random
            k = wvdw::momentum<T>{T(0),eps*T(1000),T(0),-T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
    }
}

// overwrite random test momentum/mass i with special test case (massive)
template <typename T>
void set_special_test_mom_massless(const int i, wvdw::momentum<T>& k, T& m){
    T eps = std::numeric_limits<T>::epsilon();
    switch (i) {
        case 11:
            m=T(0);
            k = wvdw::momentum<T>{T(0),T(0),T(0),T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        case 12:
            m=T(0);
            k = wvdw::momentum<T>{T(0),T(0),T(0),-T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        // massless particle cannot be at rest
        //case 13:
        //    m=T(0);
        //    k = wvdw::momentum<T>{T(0),T(0),T(0),T(0)};
        //    k.zero=sqrt(spatnorm2(k)+m*m);
        //    break;
        case 14:
            m=T(0);
            k = wvdw::momentum<T>{T(0),eps*T(1),T(0),T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        case 15:
            m=T(0);
            k = wvdw::momentum<T>{T(0),eps*T(10),T(0),T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        case 16:
            m=T(0);
            k = wvdw::momentum<T>{T(0),eps*T(100),T(0),T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        case 17:
            m=T(0);
            k = wvdw::momentum<T>{T(0),eps*T(1000),T(0),T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        case 18:
            m=T(0);
            k = wvdw::momentum<T>{T(0),eps*T(1),T(0),-T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        case 19:
            m=T(0);
            k = wvdw::momentum<T>{T(0),eps*T(10),T(0),-T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        case 20:
            m=T(0);
            k = wvdw::momentum<T>{T(0),eps*T(100),T(0),-T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        case 21:
            m=T(0);
            k = wvdw::momentum<T>{T(0),eps*T(1000),T(0),-T(1)};
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
        case 22:
            m=T(0);
            // k remains random
            k.zero=sqrt(spatnorm2(k)+m*m);
            break;
    }
}