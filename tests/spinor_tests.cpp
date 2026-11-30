// spinor_tests.cpp

#include <iostream>
#include <limits>
#include <random>
#include <wvdw/spinor.hpp>
#include <wvdw/fourvector.hpp>

int failures(0);

namespace wvdw {

template <typename T>
std::ostream& operator<<(std::ostream& os, const complex<T>& a) {
    if (a.im>=0) {
        os << a.re << "+" << a.im << "i";
    } else {
        os << a.re << "-" << -a.im << "i";
    }
    return os;
}

template <typename T, index I>
std::ostream& operator<<(std::ostream& os, const spinor<T,I>& phi) {
    os << "(" << phi.one << ", " << phi.two << ")";
    return os;
}

template <typename T>
std::ostream& operator<<(std::ostream& os, const fourvector<T>& v) {
    os << "(" << v.zero << ", " << v.one << ", " << v.two << ", " << v.three << ")";
    return os;
}

template <typename T>
T random_real(std::mt19937& gen) {
    std::uniform_real_distribution<T> dist(T(-1),T(1));
    T x = dist(gen);
    return x;
}

template <typename T>
complex<T> random_complex(std::mt19937& gen) {
    std::uniform_real_distribution<T> dist(T(-1),T(1));
    T re = dist(gen);
    T im = dist(gen);
    return {re, im};
}

template <typename T, index I>
spinor<T,I> random_spinor(std::mt19937& gen) {
    auto a = wvdw::random_complex<T>(gen);
    auto b = wvdw::random_complex<T>(gen);
    return {a, b};
}

template <typename T>
fourvector<T> random_fourvector(std::mt19937& gen) {
    std::uniform_real_distribution<T> dist(T(-1),T(1));
    T zero = dist(gen);
    T one = dist(gen);
    T two = dist(gen);
    T three = dist(gen);
    return {zero, one, two, three};
}

} // namespace wvdw

// complex tests

template <typename T>
void check(const char* name, T error, int factor) {
    T tol = factor * std::numeric_limits<T>::epsilon();
    if (!(error <= tol)) { // in contrast to error>tol, this makes NaN fail
        std::cout << "FAIL " << name << " error=" << error << "\n";
        ++failures;
    }
}

template <typename T>
void test_complex_commutes(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto a = wvdw::random_complex<T>(gen);
        auto b = wvdw::random_complex<T>(gen);
        check("complex commutes", abs(a*b - b*a),10);
    }
}

template <typename T>
void test_imagi_square() {
    wvdw::complex<T> imagi{T(0), T(1)};
    wvdw::complex<T> one{T(1), T(0)};
    check("imagi square", abs(imagi*imagi + one),10);
}

template <typename T>
void test_abs_mult(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto a = wvdw::random_complex<T>(gen);
        auto b = wvdw::random_complex<T>(gen);
        check("abs mult", abs(abs(a)*abs(b) - abs(a*b)),10);
    }
}

template <typename T>
void test_mult_conj(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto a = wvdw::random_complex<T>(gen);
        wvdw::complex<T> res{abs2(a), T(0)};
        check("mult conj", abs(a*conj(a) - res),10);
    }
}

template <typename T>
void test_mult_div(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto a = wvdw::random_complex<T>(gen);
        auto b = wvdw::random_complex<T>(gen);
        check("mult div", abs((a*b)/b - a),10);
    }
}

template <typename T>
void test_realmult_div(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto a = wvdw::random_complex<T>(gen);
        auto b = wvdw::random_real<T>(gen);
        check("realmult div", abs((a*b)/b - a),10);
    }
}

template <typename T>
void test_mult_real_vs_complex(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto r = wvdw::random_real<T>(gen);
        wvdw::complex<T> a{r, T(0)};
        auto b = wvdw::random_complex<T>(gen);
        check("mult real vs complex", abs(r*b - a*b),10);
    }
}

template <typename T>
void test_unary_minus(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto a = wvdw::random_complex<T>(gen);
        check("unary minus", abs(a + (-a)),10);
    }
}

// spinor tests

template <typename T, wvdw::index I>
void test_spinorprod_sign() {
    auto phi = wvdw::spinor<T,I>{{T(1),T(0)},{T(0),T(0)}};
    auto psi = wvdw::spinor<T,I>{{T(0),T(0)},{T(1),T(0)}};
    wvdw::complex<T> one{T(1), T(0)};
    check("spinorprod sign", abs(phi*psi - one),10);
}

template <typename T, wvdw::index I>
void test_spinorprod_antisymm(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto phi = wvdw::random_spinor<T,I>(gen);
        auto psi = wvdw::random_spinor<T,I>(gen);
        check("spinorprod antisymm", abs(phi*psi + psi*phi),10);
    }
}

template <typename T, wvdw::index I>
void test_dotted_product(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto phi = wvdw::random_spinor<T,I>(gen);
        auto psi = wvdw::random_spinor<T,I>(gen);
        check("dotted product", abs(conj(phi*psi) + conj(psi)*conj(phi)),10);
    }
}

template <typename T, wvdw::index I>
void test_raised_product(std::mt19937& gen) {
    static_assert(I == wvdw::index::l || I == wvdw::index::ld, "test_raised_product needs a lower index");
    for (int i = 0; i < 100; ++i) {
        auto phi = wvdw::random_spinor<T,I>(gen);
        auto psi = wvdw::random_spinor<T,I>(gen);
        check("raised product",abs(phi*psi - raise(phi)*raise(psi)),10);
    }
}

template <typename T>
void test_spinorprod_vs_contract(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto phi = wvdw::random_spinor<T,wvdw::index::l>(gen);
        auto psi = wvdw::random_spinor<T,wvdw::index::l>(gen);
        check("spinorprod vs contract 1", abs(phi*psi - contract(phi,raise(psi))),10);
        check("spinorprod vs contract 2", abs(phi*psi + contract(raise(phi),psi)),10);
        check("spinorprod vs contract 3", abs(conj(phi*psi) - contract(conj(phi),conj(raise(psi)))),10);
        check("spinorprod vs contract 4", abs(conj(phi*psi) + contract(conj(raise(phi)),conj(psi))),10);
    }
}

template <typename T, wvdw::index I>
void test_schouten(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto phi = wvdw::random_spinor<T,I>(gen);
        auto psi = wvdw::random_spinor<T,I>(gen);
        auto xi  = wvdw::random_spinor<T,I>(gen);
        auto eta = wvdw::random_spinor<T,I>(gen);
        check("schouten", abs((phi*psi)*(xi*eta) + (phi*xi)*(eta*psi) + (phi*eta)*(psi*xi)),20);
    }
}

template <typename T, wvdw::index I>
void test_dotdot(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto phi = wvdw::random_spinor<T,I>(gen);
        auto res = conj(conj(phi));
        check("dotdot one",abs(res.one-phi.one),10);
        check("dotdot two",abs(res.two-phi.two),10);
    }
}

template <typename T, wvdw::index I>
void test_raiselower(std::mt19937& gen) {
    static_assert(I == wvdw::index::u || I == wvdw::index::ud, "test_raiselower needs an upper index");
    for (int i = 0; i < 100; ++i) {
        auto phi = wvdw::random_spinor<T,I>(gen);
        auto res = raise(lower(phi));
        check("raiselower one",abs(res.one-phi.one),10);
        check("raiselower two",abs(res.two-phi.two),10);
    }
}

template <typename T, wvdw::index I>
void test_lowerraise(std::mt19937& gen) {
    static_assert(I == wvdw::index::l || I == wvdw::index::ld, "test_raiselower needs a lower index");
    for (int i = 0; i < 100; ++i) {
        auto phi = wvdw::random_spinor<T,I>(gen);
        auto res = lower(raise(phi));
        check("lowerraise one",abs(res.one-phi.one),10);
        check("lowerraise two",abs(res.two-phi.two),10);
    }
}

// fourvector

template <typename T>
void test_unit_products() {
    auto e0 = wvdw::fourvector<T>{T(1),T(0),T(0),T(0)};
    auto e1 = wvdw::fourvector<T>{T(0),T(1),T(0),T(0)};
    auto e2 = wvdw::fourvector<T>{T(0),T(0),T(1),T(0)};
    auto e3 = wvdw::fourvector<T>{T(0),T(0),T(0),T(1)};
    check("unit product e0e0", abs(e0*e0-1),10);
    check("unit product e1e1", abs(e1*e1+1),10);
    check("unit product e2e2", abs(e2*e2+1),10);
    check("unit product e3e3", abs(e3*e3+1),10);
    check("unit product e0e1", abs(e0*e1),10);
    check("unit product e1e3", abs(e1*e3),10);
}

template <typename T>
void test_fourvector_commutes(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto v = wvdw::random_fourvector<T>(gen);
        auto w = wvdw::random_fourvector<T>(gen);
        check("forvector commutes", abs(v*w - w*v),10);
    }
}

template <typename T>
void test_fourvector_associative(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto a = wvdw::random_real<T>(gen);
        auto v = wvdw::random_fourvector<T>(gen);
        auto w = wvdw::random_fourvector<T>(gen);
        check("fourvector associative left 1", abs(a*(v*w) - v*(a*w)),10);
        check("fourvector associative left 2", abs(a*(v*w) - (a*v)*w),10);
        check("fourvector associative right 1", abs((v*w)*a - (v*a)*w),10);
        check("fourvector associative right 2", abs((v*w)*a - v*(w*a)),10);
    }
}

template <typename T>
void test_fourvector_div(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto a = wvdw::random_real<T>(gen);
        auto v = wvdw::random_fourvector<T>(gen);
        auto res = (a*v)/a;
        check("fourvector div 0", abs(res.zero-v.zero),10);
        check("fourvector div 1", abs(res.one-v.one),10);
        check("fourvector div 2", abs(res.two-v.two),10);
        check("fourvector div 3", abs(res.three-v.three),10);
    }
}

template <typename T>
void test_spatnorm2() {
    using std::sqrt;
    auto v = wvdw::fourvector<T>{T(1),T(2),T(3),T(4)};
    check("spatnorm2", abs(spatnorm2(v)-T(29)),10);
}

template <typename T>
void test_lightlike(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        using std::sqrt;
        auto v = wvdw::random_fourvector<T>(gen);
        v.zero = spatnorm(v) ;
        check("lightlike", abs(v*v),10);
    }
}

template <typename T>
void test_mass(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        using std::sqrt;
        auto m = abs(wvdw::random_real<T>(gen));
        m+=0.1; // make sure m2 is not tiny
        auto v = wvdw::random_fourvector<T>(gen);
        v.zero = sqrt(m*m + spatnorm2(v)) ;
        check("mass", abs(mass(v) - m),10);
    }
}

int main() {

    // seed rng for unit tests
    std::mt19937 gen(12345);

    // complex
    test_complex_commutes<float>(gen);
    test_complex_commutes<double>(gen);

    test_imagi_square<float>();
    test_imagi_square<double>();

    test_abs_mult<float>(gen);
    test_abs_mult<double>(gen);

    test_mult_conj<float>(gen);
    test_mult_conj<double>(gen);

    test_mult_div<float>(gen);
    test_mult_div<double>(gen);

    test_realmult_div<float>(gen);
    test_realmult_div<double>(gen);

    test_mult_real_vs_complex<float>(gen);
    test_mult_real_vs_complex<double>(gen);

    test_unary_minus<float>(gen);
    test_unary_minus<double>(gen);
    
    // spinor
    test_spinorprod_sign<float,wvdw::index::l>();
    test_spinorprod_sign<double,wvdw::index::l>();
    test_spinorprod_sign<double,wvdw::index::ld>();
    test_spinorprod_sign<double,wvdw::index::u>();
    test_spinorprod_sign<double,wvdw::index::ud>();

    test_spinorprod_antisymm<float,wvdw::index::l>(gen);
    test_spinorprod_antisymm<double,wvdw::index::l>(gen);
    test_spinorprod_antisymm<double,wvdw::index::ld>(gen);
    test_spinorprod_antisymm<double,wvdw::index::u>(gen);
    test_spinorprod_antisymm<double,wvdw::index::ud>(gen);

    test_dotted_product<float,wvdw::index::l>(gen);
    test_dotted_product<double,wvdw::index::l>(gen);
    test_dotted_product<double,wvdw::index::ld>(gen);
    test_dotted_product<double,wvdw::index::u>(gen);
    test_dotted_product<double,wvdw::index::ud>(gen);

    test_raised_product<float,wvdw::index::l>(gen);
    test_raised_product<double,wvdw::index::l>(gen);
    test_raised_product<double,wvdw::index::ld>(gen);

    test_spinorprod_vs_contract<float>(gen);
    test_spinorprod_vs_contract<double>(gen);

    test_schouten<float,wvdw::index::l>(gen);
    test_schouten<double,wvdw::index::l>(gen);
    test_schouten<double,wvdw::index::ld>(gen);
    test_schouten<double,wvdw::index::u>(gen);
    test_schouten<double,wvdw::index::ud>(gen);

    test_dotdot<float,wvdw::index::l>(gen);
    test_dotdot<double,wvdw::index::l>(gen);
    test_dotdot<double,wvdw::index::ld>(gen);
    test_dotdot<double,wvdw::index::u>(gen);
    test_dotdot<double,wvdw::index::ud>(gen);

    test_lowerraise<float,wvdw::index::l>(gen);
    test_lowerraise<double,wvdw::index::l>(gen);
    test_lowerraise<double,wvdw::index::ld>(gen);
    
    test_raiselower<float,wvdw::index::u>(gen);
    test_raiselower<double,wvdw::index::u>(gen);
    test_raiselower<double,wvdw::index::ud>(gen);

    // fourvector

    test_unit_products<float>();
    test_unit_products<double>();

    test_fourvector_commutes<float>(gen);
    test_fourvector_commutes<double>(gen);

    test_fourvector_associative<float>(gen);
    test_fourvector_associative<double>(gen);

    test_fourvector_div<float>(gen);
    test_fourvector_div<double>(gen);

    test_spatnorm2<float>();
    test_spatnorm2<double>();

    test_lightlike<float>(gen);
    test_lightlike<double>(gen);

    test_mass<float>(gen);
    test_mass<double>(gen);

    // summarize unit tests
    std::cout << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}