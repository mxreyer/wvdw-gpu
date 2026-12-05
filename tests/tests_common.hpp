// tests_common.cpp

#include <iostream>
#include <iomanip>
#include <string>
#include <limits>
#include <random>
#include <map>
#include <algorithm>
#include <type_traits>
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

// print tensor
template <typename T, index I, index J>
std::ostream& operator<<(std::ostream& os, const tensor<T,I,J>& k) {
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

// generate random tensor
template <typename T, index I, index J>
tensor<T,I,J> random_tensor(std::mt19937& gen) {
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

// convert complex from double to T
template <typename T>
complex<T> from_dbl_to_type(complex<double> z) {
    return {T(z.re), T(z.im)};
}

// convert momentum from double to T
template <typename T>
momentum<T> from_dbl_to_type(momentum<double> k) {
    return {T(k.zero), T(k.one), T(k.two), T(k.three)};
}

// convert spinor from double to T
template <typename T, index I>
spinor<T, I> from_dbl_to_type(spinor<double, I> phi) {
    return {from_dbl_to_type<T>(phi.one), from_dbl_to_type<T>(phi.two)};
}

// convert tensor from double to T
template <typename T, index I, index J>
tensor<T, I, J> from_dbl_to_type(tensor<double, I, J> k) {
    return {from_dbl_to_type<T>(k.oneone), from_dbl_to_type<T>(k.twoone),
            from_dbl_to_type<T>(k.onetwo), from_dbl_to_type<T>(k.twotwo)};
}

// convert eigenkappas from double to T
template <typename T>
eigenkappas<T> from_dbl_to_type(eigenkappas<double> kaps) {
    return {from_dbl_to_type<T>(kaps.kap1), from_dbl_to_type<T>(kaps.kap2)};
}

// rotate momentum around 3-axis
template <typename T>
WVDW_HD momentum<T> rotate3(momentum<T> k, T phi) {
    using std::sin;
    using std::cos;
    T sph = sin(phi);
    T cph = cos(phi);
    return {k.zero, cph*k.one + sph*k.two, cph*k.two - sph*k.one, k.three};
}

} // namespace wvdw

// failure counter, per test file (inline)
inline int failures(0);

// type to store precision results in (for precision table)
struct precision_record {
    double max_float  = 0.0;
    double max_double = 0.0;
    int    factor     = 0;
};

// precision table, per test file (inline)
inline std::map<std::string,precision_record> precision_table;

// print precision table
inline void print_precision_table() {
    // precompute column width
    std::size_t w = 4;
    for (const auto& [name, rec] : precision_table) {
        w = std::max(w, name.size());
    }
    // print table
    std::cout << std::fixed << std::setprecision(2);
    std::cout << std::left << std::setw(w) << "test" << " | " << std::right
              << "max float err (x eps) | max double err (x eps) | allowed error (x eps)\n";
    std::cout << std::string(w + 21 + 22 + 21 + 9, '-') << "\n";
    for (const auto& [name, rec] : precision_table) {
        std::cout << std::left  << std::setw(w)  << name           << " | "
                  << std::right << std::setw(21) << rec.max_float  << " | "
                                << std::setw(22) << rec.max_double << " | "
                                << std::setw(21) << rec.factor     << "\n";
    }
    std::cout << std::defaultfloat << std::setprecision(6);
}

// test harness
template <typename T>
inline void check(const std::string& name, const std::string& detail, T error, int factor) {
    // compute tolerance
    T eps = std::numeric_limits<T>::epsilon();
    T tol = factor * eps;

    // record error
    auto& rec = precision_table[name];
    double ratio = double(error)/eps;
    if constexpr (std::is_same_v<T,float>) {
        rec.max_float = std::max(rec.max_float, ratio);
    } else {
        rec.max_double = std::max(rec.max_double, ratio);
    }
    rec.factor = std::max(rec.factor, factor);

    // check error vs tolerance
    if (!(error <= tol)) { // in contrast to error>tol, this makes NaN fail
        std::cout << "FAIL " << name << " detail= " << detail << " error=" << error << "\n";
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

// overwrite random test momentum/mass i with special test case (massless)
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

// overwrite random 2-body ps parameters i with special test case
template <typename T>
void set_special_test_psparam(const int i, T& sqrts, T& m1, T& m2, T& cth){
    T eps = std::numeric_limits<T>::epsilon();
    switch (i) {
        case 0:
            // very high energy
            sqrts=T(1000000);
            break;
        case 1:
            // just above threshold
            m1 = m2 = sqrts/T(2)-eps*T(10);
            break;
        case 2:
            // just above threshold
            m1 = m2 = sqrts/T(2)-eps*T(100);
            break;
        case 3:
            // just above threshold
            m1 = m2 = sqrts/T(2)-eps*T(1000);
            break;
        case 4:
            // p close to beam axis 2
            cth = T(1)-eps*T(10);
            break;
        case 5:
            // p close to beam axis 2
            cth = T(1)-eps*T(100);
            break;
        case 6:
            // p close to beam axis 2
            cth = T(1)-eps*T(1000);
            break;
        case 7:
            // p close to beam axis 1
            cth = -T(1)+eps*T(10);
            break;
        case 8:
            // p close to beam axis 1
            cth = -T(1)+eps*T(100);
            break;
        case 9:
            // p close to beam axis 1
            cth = -T(1)+eps*T(1000);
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