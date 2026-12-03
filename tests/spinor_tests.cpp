// spinor_tests.cpp

#include <iostream>
#include <string>
#include <limits>
#include <random>
# include <array>
#include <wvdw/spinor.hpp>
#include <wvdw/momentum.hpp>
#include <wvdw/wavefunctions.hpp>

int failures(0);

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

// complex tests

template <typename T>
void check(const std::string& name, T error, int factor) {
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

// tensor2

template <typename T, wvdw::index I, wvdw::index J>
void test_dotdot(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto k = wvdw::random_tensor2<T,I,J>(gen);
        auto res = conj(conj(k));
        check("ldotdot oneone",abs(res.oneone-k.oneone),10);
        check("ldotdot twoone",abs(res.twoone-k.twoone),10);
        check("ldotdot onetwo",abs(res.onetwo-k.onetwo),10);
        check("ldotdot twotwo",abs(res.twotwo-k.twotwo),10);
    }
}

template <typename T, wvdw::index I, wvdw::index J>
void test_lowerraise_first(std::mt19937& gen) {
    static_assert(I == wvdw::index::l || I == wvdw::index::ld, "test_lowerraise_first needs a lower index");
    for (int i = 0; i < 100; ++i) {
        auto k = wvdw::random_tensor2<T,I,J>(gen);
        auto res = lower_first(raise_first(k));
        check("lowerraise first oneone",abs(res.oneone-k.oneone),10);
        check("lowerraise first twoone",abs(res.twoone-k.twoone),10);
        check("lowerraise first onetwo",abs(res.onetwo-k.onetwo),10);
        check("lowerraise first twotwo",abs(res.twotwo-k.twotwo),10);
    }
}

template <typename T, wvdw::index I, wvdw::index J>
void test_raiselower_first(std::mt19937& gen) {
    static_assert(I == wvdw::index::u || I == wvdw::index::ud, "test_raiselower_first needs an upper index");
    for (int i = 0; i < 100; ++i) {
        auto k = wvdw::random_tensor2<T,I,J>(gen);
        auto res = raise_first(lower_first(k));
        check("raiselower first oneone",abs(res.oneone-k.oneone),10);
        check("raiselower first twoone",abs(res.twoone-k.twoone),10);
        check("raiselower first onetwo",abs(res.onetwo-k.onetwo),10);
        check("raiselower first twotwo",abs(res.twotwo-k.twotwo),10);
    }
}

template <typename T, wvdw::index I, wvdw::index J>
void test_lowerraise_second(std::mt19937& gen) {
    static_assert(J == wvdw::index::l || J == wvdw::index::ld, "test_lowerraise_second needs a lower index");
    for (int i = 0; i < 100; ++i) {
        auto k = wvdw::random_tensor2<T,I,J>(gen);
        auto res = lower_second(raise_second(k));
        check("lowerraise second oneone",abs(res.oneone-k.oneone),10);
        check("lowerraise second twoone",abs(res.twoone-k.twoone),10);
        check("lowerraise second onetwo",abs(res.onetwo-k.onetwo),10);
        check("lowerraise second twotwo",abs(res.twotwo-k.twotwo),10);
    }
}

template <typename T, wvdw::index I, wvdw::index J>
void test_raiselower_second(std::mt19937& gen) {
    static_assert(J == wvdw::index::u || J == wvdw::index::ud, "test_raiselower_second needs an upper index");
    for (int i = 0; i < 100; ++i) {
        auto k = wvdw::random_tensor2<T,I,J>(gen);
        auto res = raise_second(lower_second(k));
        check("raiselower second oneone",abs(res.oneone-k.oneone),10);
        check("raiselower second twoone",abs(res.twoone-k.twoone),10);
        check("raiselower second onetwo",abs(res.onetwo-k.onetwo),10);
        check("raiselower second twotwo",abs(res.twotwo-k.twotwo),10);
    }
}

template <typename T, wvdw::index I, wvdw::index J>
void test_raiselower_all(std::mt19937& gen) {
    static_assert(
        (I == wvdw::index::u || I == wvdw::index::ud) && (J == wvdw::index::u || J == wvdw::index::ud),
        "test_raiselower_all needs upper indices");
    for (int i = 0; i < 100; ++i) {
        auto k = wvdw::random_tensor2<T,I,J>(gen);
        auto res = raise_second(raise_first(lower_second(lower_first(k))));
        check("raiselower second oneone",abs(res.oneone-k.oneone),10);
        check("raiselower second twoone",abs(res.twoone-k.twoone),10);
        check("raiselower second onetwo",abs(res.onetwo-k.onetwo),10);
        check("raiselower second twotwo",abs(res.twotwo-k.twotwo),10);
    }
}

// momentum

template <typename T>
void test_unit_products() {
    auto e0 = wvdw::momentum<T>{T(1),T(0),T(0),T(0)};
    auto e1 = wvdw::momentum<T>{T(0),T(1),T(0),T(0)};
    auto e2 = wvdw::momentum<T>{T(0),T(0),T(1),T(0)};
    auto e3 = wvdw::momentum<T>{T(0),T(0),T(0),T(1)};
    check("unit product e0e0", abs(e0*e0-1),10);
    check("unit product e1e1", abs(e1*e1+1),10);
    check("unit product e2e2", abs(e2*e2+1),10);
    check("unit product e3e3", abs(e3*e3+1),10);
    check("unit product e0e1", abs(e0*e1),10);
    check("unit product e1e3", abs(e1*e3),10);
}

template <typename T>
void test_momentum_commutes(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto k = wvdw::random_momentum<T>(gen);
        auto p = wvdw::random_momentum<T>(gen);
        check("momentum commutes", abs(k*p - p*k),10);
    }
}

template <typename T>
void test_momentum_associative(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto a = wvdw::random_real<T>(gen);
        auto k = wvdw::random_momentum<T>(gen);
        auto p = wvdw::random_momentum<T>(gen);
        check("momentum associative left 1", abs(a*(k*p) - k*(a*p)),10);
        check("momentum associative left 2", abs(a*(k*p) - (a*k)*p),10);
        check("momentum associative right 1", abs((k*p)*a - (k*a)*p),10);
        check("momentum associative right 2", abs((k*p)*a - k*(p*a)),10);
    }
}

template <typename T>
void test_momentum_div(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto a = wvdw::random_real<T>(gen);
        auto k = wvdw::random_momentum<T>(gen);
        auto res = (a*k)/a;
        check("momentum div 0", abs(res.zero-k.zero),10);
        check("momentum div 1", abs(res.one-k.one),10);
        check("momentum div 2", abs(res.two-k.two),10);
        check("momentum div 3", abs(res.three-k.three),10);
    }
}

template <typename T>
void test_spatnorm2() {
    using std::sqrt;
    auto k = wvdw::momentum<T>{T(1),T(2),T(3),T(4)};
    check("spatnorm2", abs(spatnorm2(k)-T(29)),10);
}

template <typename T>
void test_lightlike(std::mt19937& gen) {
    using std::sqrt;
    for (int i = 0; i < 100; ++i) {
        auto k = wvdw::random_momentum<T>(gen);
        k.zero = spatnorm(k) ;
        check("lightlike", abs(k*k),10);
    }
}

template <typename T>
void test_mass(std::mt19937& gen) {
    using std::sqrt;
    for (int i = 0; i < 100; ++i) {
        auto m = abs(wvdw::random_real<T>(gen));
        m+=0.1; // make sure m2 is not tiny
        auto k = wvdw::random_momentum<T>(gen);
        k.zero = sqrt(m*m + spatnorm2(k)) ;
        check("mass", abs(mass(k) - m),10);
    }
}

template <typename T>
void test_momtens() {
    auto k = wvdw::momentum<T>{T(7),T(1),T(2),T(3)};
    // lowering indices
    auto reslow = vec2tensor2(k);
    auto explow = wvdw::tensor2<T,wvdw::index::ld,wvdw::index::l>{
        {T(10),T(0)},{T(1),-T(2)},{T(1),T(2)},{T(4),T(0)}
    };
    check("momtens lower oneone",abs(reslow.oneone-explow.oneone),10);
    check("momtens lower twoone",abs(reslow.twoone-explow.twoone),10);
    check("momtens lower onetwo",abs(reslow.onetwo-explow.onetwo),10);
    check("momtens lower twotwo",abs(reslow.twotwo-explow.twotwo),10);
    // raising indices
    auto resup = raise_second(raise_first(reslow));
    auto expup = wvdw::tensor2<T,wvdw::index::ud,wvdw::index::u>{
        {T(4),T(0)},{-T(1),-T(2)},{-T(1),T(2)},{T(10),T(0)}
    };
    check("momtens upper oneone",abs(resup.oneone-expup.oneone),10);
    check("momtens upper twoone",abs(resup.twoone-expup.twoone),10);
    check("momtens upper onetwo",abs(resup.onetwo-expup.onetwo),10);
    check("momtens upper twotwo",abs(resup.twotwo-expup.twotwo),10);
    // contraction of first components
    auto resfirst = contract_first(reslow,resup);
    auto expfirst = wvdw::tensor2<T,wvdw::index::l,wvdw::index::u>{
        {T(35),T(0)},{T(0),T(0)},{T(0),T(0)},{T(35),T(0)}
    };
    check("momtens upper/lower first contract oneone",abs(resfirst.oneone-expfirst.oneone),10);
    check("momtens upper/lower first contract twoone",abs(resfirst.twoone-expfirst.twoone),10);
    check("momtens upper/lower first contract onetwo",abs(resfirst.onetwo-expfirst.onetwo),10);
    check("momtens upper/lower first contract twotwo",abs(resfirst.twotwo-expfirst.twotwo),10);
    // contraction of second components
    auto ressecond = contract_second(reslow,resup);
    auto expsecond = wvdw::tensor2<T,wvdw::index::ld,wvdw::index::ud>{
        {T(35),T(0)},{T(0),T(0)},{T(0),T(0)},{T(35),T(0)}
    };
    check("momtens upper/lower second contract oneone",abs(ressecond.oneone-expsecond.oneone),10);
    check("momtens upper/lower second contract twoone",abs(ressecond.twoone-expsecond.twoone),10);
    check("momtens upper/lower second contract onetwo",abs(ressecond.onetwo-expsecond.onetwo),10);
    check("momtens upper/lower second contract twotwo",abs(ressecond.twotwo-expsecond.twotwo),10);
    // full contract
    auto rescontract = contract(reslow,resup);
    auto expcontract = wvdw::complex<T>{T(70),0};
    check("momtens upper/lower full contract",abs(rescontract-expcontract),10);
}

template <typename T>
void test_momtens_contract(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto k = wvdw::random_momentum<T>(gen);
        auto p = wvdw::random_momentum<T>(gen);
        auto kmat = vec2tensor2(k);
        auto pmat = raise_first(raise_second(vec2tensor2(p)));
        auto exp = wvdw::complex<T>{T(2)*k*p,T(0)};
        auto res = contract(kmat,pmat);
        check("momtens contract", abs(exp - res),10);
    }
}

template <typename T>
void test_momtens_contract_first() {
    auto k = wvdw::momentum<T>{T(1),T(0),T(0),T(0)};
    auto p = wvdw::momentum<T>{T(0),T(0),T(1),T(0)};
    auto kmat = vec2tensor2(k);
    auto pmat = raise_first(raise_second(vec2tensor2(p)));
    auto res = contract_first(kmat,pmat);
    auto exp = wvdw::tensor2<T,wvdw::index::l,wvdw::index::u>{
        {T(0),T(0)},{T(0),-T(1)},{T(0),T(1)},{T(0),T(0)}
    };
    check("momtens contract first oneone",abs(res.oneone-exp.oneone),10);
    check("momtens contract first twoone",abs(res.twoone-exp.twoone),10);
    check("momtens contract first onetwo",abs(res.onetwo-exp.onetwo),10);
    check("momtens contract first twotwo",abs(res.twotwo-exp.twotwo),10);
}

template <typename T>
void test_momtens_contract_first_random(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto k = wvdw::random_momentum<T>(gen);
        auto kmat = vec2tensor2(k);
        auto exp = (k*k) * wvdw::tensor2<T,wvdw::index::l,wvdw::index::u>{{T(1),T(0)},{T(0),T(0)},{T(0),T(0)},{T(1),T(0)}};
        auto res = contract_first(kmat,raise_first(raise_second(kmat)));
        check("momtens contract first random oneone",abs(res.oneone-exp.oneone),10);
        check("momtens contract first random twoone",abs(res.twoone-exp.twoone),10);
        check("momtens contract first random onetwo",abs(res.onetwo-exp.onetwo),10);
        check("momtens contract first random twotwo",abs(res.twotwo-exp.twotwo),10);
    }
}

template <typename T>
void test_momtens_contract_second() {
    auto k = wvdw::momentum<T>{T(1),T(0),T(0),T(0)};
    auto p = wvdw::momentum<T>{T(0),T(0),T(1),T(0)};
    auto kmat = vec2tensor2(k);
    auto pmat = raise_first(raise_second(vec2tensor2(p)));
    auto res = contract_second(kmat,pmat);
    auto exp = wvdw::tensor2<T,wvdw::index::ld,wvdw::index::ud>{
        {T(0),T(0)},{T(0),T(1)},{T(0),-T(1)},{T(0),T(0)}
    };
    check("momtens contract second oneone",abs(res.oneone-exp.oneone),10);
    check("momtens contract second twoone",abs(res.twoone-exp.twoone),10);
    check("momtens contract second onetwo",abs(res.onetwo-exp.onetwo),10);
    check("momtens contract second twotwo",abs(res.twotwo-exp.twotwo),10);
}

template <typename T>
void test_momtens_contract_second_random(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto k = wvdw::random_momentum<T>(gen);
        auto kmat = vec2tensor2(k);
        auto exp = (k*k) * wvdw::tensor2<T,wvdw::index::ld,wvdw::index::ud>{{T(1),T(0)},{T(0),T(0)},{T(0),T(0)},{T(1),T(0)}};
        auto res = contract_second(kmat,raise_first(raise_second(kmat)));
        check("momtens contract second random oneone",abs(res.oneone-exp.oneone),10);
        check("momtens contract second random twoone",abs(res.twoone-exp.twoone),10);
        check("momtens contract second random onetwo",abs(res.onetwo-exp.onetwo),10);
        check("momtens contract second random twotwo",abs(res.twotwo-exp.twotwo),10);
    }
}

template <typename T>
void set_special_test_mom(const int i, wvdw::momentum<T>& k){
    T eps = std::numeric_limits<T>::epsilon();
    switch (i) {
        case 0:
            k = wvdw::momentum<T>{T(0),T(0),T(0),T(1)};
            break;
        case 1:
            k = wvdw::momentum<T>{T(0),T(0),T(0),-T(1)};
            break;
        case 2:
            k = wvdw::momentum<T>{T(0),T(0),T(0),T(0)};
            break;
        case 3:
            k = wvdw::momentum<T>{T(0),eps*T(1),T(0),T(1)};
            break;
        case 4:
            k = wvdw::momentum<T>{T(0),eps*T(10),T(0),T(1)};
            break;
        case 5:
            k = wvdw::momentum<T>{T(0),eps*T(100),T(0),T(1)};
            break;
        case 6:
            k = wvdw::momentum<T>{T(0),eps*T(1000),T(0),T(1)};
            break;
        case 7:
            k = wvdw::momentum<T>{T(0),eps*T(1),T(0),-T(1)};
            break;
        case 8:
            k = wvdw::momentum<T>{T(0),eps*T(10),T(0),-T(1)};
            break;
        case 9:
            k = wvdw::momentum<T>{T(0),eps*T(100),T(0),-T(1)};
            break;
        case 10:
            k = wvdw::momentum<T>{T(0),eps*T(1000),T(0),-T(1)};
            break;
    }
}

template <typename T>
void set_special_test_mom_massless(const int i, wvdw::momentum<T>& k, T& m){
    T eps = std::numeric_limits<T>::epsilon();
    switch (i) {
        case 11:
            m=T(0);
            k = wvdw::momentum<T>{T(0),T(0),T(0),T(1)};
            break;
        case 12:
            m=T(0);
            k = wvdw::momentum<T>{T(0),T(0),T(0),-T(1)};
            break;
        //case 13:
        //    m=T(0);
        //    k = wvdw::momentum<T>{T(0),T(0),T(0),T(0)};
        //    break;
        case 14:
            m=T(0);
            k = wvdw::momentum<T>{T(0),eps*T(1),T(0),T(1)};
            break;
        case 15:
            m=T(0);
            k = wvdw::momentum<T>{T(0),eps*T(10),T(0),T(1)};
            break;
        case 16:
            m=T(0);
            k = wvdw::momentum<T>{T(0),eps*T(100),T(0),T(1)};
            break;
        case 17:
            m=T(0);
            k = wvdw::momentum<T>{T(0),eps*T(1000),T(0),T(1)};
            break;
        case 18:
            m=T(0);
            k = wvdw::momentum<T>{T(0),eps*T(1),T(0),-T(1)};
            break;
        case 19:
            m=T(0);
            k = wvdw::momentum<T>{T(0),eps*T(10),T(0),-T(1)};
            break;
        case 20:
            m=T(0);
            k = wvdw::momentum<T>{T(0),eps*T(100),T(0),-T(1)};
            break;
        case 21:
            m=T(0);
            k = wvdw::momentum<T>{T(0),eps*T(1000),T(0),-T(1)};
            break;
        case 22:
            m=T(0);
            break;
    }
}

template <typename T>
void test_momtens_eigensystem(std::mt19937& gen) {
    using std::sqrt;
    using std::abs;
    for (int i = 0; i < 100; ++i) {
        auto m = abs(wvdw::random_real<T>(gen));
        auto k = wvdw::random_momentum<T>(gen);
        set_special_test_mom(i, k);
        set_special_test_mom_massless(i, k, m);
        k.zero=sqrt(spatnorm2(k)+m*m);
        auto kmat = vec2tensor2(k);
        auto keig = vec2eigen(k,m);
        auto res = keig.lbd1*outer(conj(keig.n1),keig.n1) + keig.lbd2*outer(conj(keig.n2),keig.n2);
        auto keigkap = vec2eigenkap(k,m);
        auto reskap = outer(conj(keigkap.kap1),keigkap.kap1) + outer(conj(keigkap.kap2),keigkap.kap2);
        // check decomposition of tensor, n version
        check("momtens eigensystem n oneone; test " + std::to_string(i),abs(res.oneone-kmat.oneone),10);
        check("momtens eigensystem n twoone; test " + std::to_string(i),abs(res.twoone-kmat.twoone),10);
        check("momtens eigensystem n onetwo; test " + std::to_string(i),abs(res.onetwo-kmat.onetwo),10);
        check("momtens eigensystem n twotwo; test " + std::to_string(i),abs(res.twotwo-kmat.twotwo),10);
        // n1 n2 checks
        check("momtens eigensystem n n2*n1; test " + std::to_string(i),abs(keig.n2*keig.n1-wvdw::complex<T>{T(1),T(0)}),10);
        // lbd1 lbd2 checks
        check("momtens eigensystem n lbd1*lbd2; test " + std::to_string(i),abs(keig.lbd1*keig.lbd2-k*k),10);
        // check decomposition of tensor, kappa version
        check("momtens eigensystem kap oneone; test " + std::to_string(i),abs(reskap.oneone-kmat.oneone),10);
        check("momtens eigensystem kap twoone; test " + std::to_string(i),abs(reskap.twoone-kmat.twoone),10);
        check("momtens eigensystem kap onetwo; test " + std::to_string(i),abs(reskap.onetwo-kmat.onetwo),10);
        check("momtens eigensystem kap twotwo; test " + std::to_string(i),abs(reskap.twotwo-kmat.twotwo),10);
        // kap1 kap2 checks
        check("momtens eigensystem kap  kap2*kap1; test " + std::to_string(i),
            abs(keigkap.kap2*keigkap.kap1-wvdw::complex<T>{m,T(0)}),10);
    }
}

// dirac spinor wave functions

template <typename T, wvdw::diracsign S, wvdw::diracindex I>
void test_diracspinor_weyl(std::mt19937& gen) {
    using std::abs;
    using std::sqrt;
    for (int i = 0; i < 100; ++i) {
        auto m = abs(wvdw::random_real<T>(gen));
        auto k = wvdw::random_momentum<T>(gen);
        set_special_test_mom(i, k);
        set_special_test_mom_massless(i, k, m);
        k.zero=sqrt(spatnorm2(k)+m*m);
        auto kmat = vec2tensor2(k);
        auto dirac_psi = wvdw::get_diracspinor<T,S,I>(k,m);
        auto weqn1_lhs = contract_second(conj(kmat),dirac_psi.psi);
        auto weqn1_rhs = T(to_int(S))*m*dirac_psi.phi;
        auto weqn2_lhs = contract_second(raise_first(raise_second(kmat)),dirac_psi.phi);
        auto weqn2_rhs = T(to_int(S))*m*dirac_psi.psi;
        check("diracspinor weyl equation 1 component 1; test " + std::to_string(i),abs(weqn1_lhs.one-weqn1_rhs.one),10);
        check("diracspinor weyl equation 1 component 2; test " + std::to_string(i),abs(weqn1_lhs.two-weqn1_rhs.two),10);
        check("diracspinor weyl equation 2 component 1; test " + std::to_string(i),abs(weqn2_lhs.one-weqn2_rhs.one),10);
        check("diracspinor weyl equation 2 component 2; test " + std::to_string(i),abs(weqn2_lhs.two-weqn2_rhs.two),10);
    }
}

template <typename T>
void test_diracspinor_normalization(std::mt19937& gen) {
    using std::abs;
    using std::sqrt;
    for (int i = 0; i < 100; ++i) {
        auto m = abs(wvdw::random_real<T>(gen));
        auto k = wvdw::random_momentum<T>(gen);
        set_special_test_mom(i, k);
        set_special_test_mom_massless(i, k, m);
        k.zero=sqrt(spatnorm2(k)+m*m);
        std::array<wvdw::diracspinor<T>, 4> dirac_psi = {
            wvdw::get_diracspinor<T,wvdw::diracsign::p,wvdw::diracindex::one>(k,m),
            wvdw::get_diracspinor<T,wvdw::diracsign::m,wvdw::diracindex::one>(k,m),
            wvdw::get_diracspinor<T,wvdw::diracsign::p,wvdw::diracindex::two>(k,m),
            wvdw::get_diracspinor<T,wvdw::diracsign::m,wvdw::diracindex::two>(k,m)
        };
        std::array<wvdw::diracspinorbar<T>, 4> dirac_psibar = {
            wvdw::get_diracspinorbar<T,wvdw::diracsign::p,wvdw::diracindex::one>(k,m),
            wvdw::get_diracspinorbar<T,wvdw::diracsign::m,wvdw::diracindex::one>(k,m),
            wvdw::get_diracspinorbar<T,wvdw::diracsign::p,wvdw::diracindex::two>(k,m),
            wvdw::get_diracspinorbar<T,wvdw::diracsign::m,wvdw::diracindex::two>(k,m)
        };
        const int sgn[4] = {+1, -1, +1, -1};
        const int idx[4] = { 1,  1,  2,  2};
        wvdw::complex<T> exp, res;
        std::string msg;
        for (int a=0; a<4; ++a) {
            for (int b=0; b<4; ++b) {
                // dagger version - note: we are contracting dotted with undotted -> not Lorentz-invariant!
                // the paper (3.7) needs correction: for opposite signs, same indices, get 2*|k|
                if (a==b) { // same signs, same indices
                    exp = wvdw::complex<T>{T(2)*k.zero,T(0)};
                } else if (idx[a] == idx[b]) { // opposite signs, same indices
                    exp = wvdw::complex<T>{T(2)*spatnorm(k),T(0)};
                } else { // all other combinations
                    exp = wvdw::complex<T>{T(0),T(0)};
                }
                res =  conj(dirac_psi[a].phi.one)*dirac_psi[b].phi.one
                      +conj(dirac_psi[a].phi.two)*dirac_psi[b].phi.two
                      +conj(dirac_psi[a].psi.one)*dirac_psi[b].psi.one
                      +conj(dirac_psi[a].psi.two)*dirac_psi[b].psi.two;
                msg="dirac spinor normalization dagger "
                    + std::to_string(a) + " " + std::to_string(b) + "; test " + std::to_string(i);
                check(msg,abs(exp-res),10);
                // barred version
                exp = wvdw::complex<T>{(a==b ? sgn[a]*T(2)*m : T(0)), T(0)};
                res = contract(dirac_psibar[a].phi,dirac_psi[b].phi) + contract(dirac_psibar[a].psi,dirac_psi[b].psi);
                msg="dirac spinor normalization barred "
                    + std::to_string(a) + " " + std::to_string(b) + "; test " + std::to_string(i);
                check(msg,abs(exp - res),10);
            }
        }
    }
}

template <typename T>
void test_diracspinor_mf(std::mt19937& gen) {
    using std::abs;
    using std::sqrt;
    for (int i = 0; i < 100; ++i) {
        auto m = abs(wvdw::random_real<T>(gen));
        auto k = wvdw::random_momentum<T>(gen);
        set_special_test_mom(i, k);
        set_special_test_mom_massless(i, k, m);
        k.zero=sqrt(spatnorm2(k)+m*m);
        auto dirac_psibar_plsone = wvdw::get_diracspinorbar<T,wvdw::diracsign::p,wvdw::diracindex::one>(k,m);
        auto dirac_psibar_plstwo = wvdw::get_diracspinorbar<T,wvdw::diracsign::p,wvdw::diracindex::two>(k,m);
        auto dirac_psi_minone    = wvdw::get_diracspinor   <T,wvdw::diracsign::m,wvdw::diracindex::one>(k,m);
        auto dirac_psi_mintwo    = wvdw::get_diracspinor   <T,wvdw::diracsign::m,wvdw::diracindex::two>(k,m);
        check("diracspinor bar + 1 <phi,psi>=+mf",abs(contract(dirac_psibar_plsone.phi,conj(dirac_psibar_plsone.psi)) - wvdw::complex<T>{m,T(0)}),10);
        check("diracspinor bar + 2 <phi,psi>=+mf",abs(contract(dirac_psibar_plstwo.phi,conj(dirac_psibar_plstwo.psi)) - wvdw::complex<T>{m,T(0)}),10);
        check("diracspinor     - 1 <phi,psi>=-mf",abs(contract(dirac_psi_minone.phi,   conj(dirac_psi_minone.psi))    + wvdw::complex<T>{m,T(0)}),10);
        check("diracspinor     - 2 <phi,psi>=-mf",abs(contract(dirac_psi_mintwo.phi,   conj(dirac_psi_mintwo.psi))    + wvdw::complex<T>{m,T(0)}),10);
    }
}

// polarization vector wave functions

template <typename T, wvdw::polindex I, wvdw::polkin K>
void test_polarization_kg_massless(std::mt19937& gen) {
    using std::abs;
    using std::sqrt;
    using std::round;
    for (int i = 0; i < 100; ++i) {
        auto m = T(0);
        auto k = wvdw::random_momentum<T>(gen);
        set_special_test_mom_massless(i, k, m);
        k.zero=sqrt(spatnorm2(k)+m*m);
        auto g = wvdw::random_momentum<T>(gen);
        auto kmat = raise_first(raise_second(vec2tensor2(k)));
        auto kspin = vec2eigenkap(k, T(0)).kap1;
        auto gspin = vec2eigenkap(g, T(0)).kap1;
        auto pol = wvdw::get_polarization<T,I,K>(kspin, gspin);
        // in the calculation of the lhs, we expect cancellations of O(|k||g|/<k*g>)
        T kg2 = abs2(kspin*gspin);
        T kabs2 = abs2(kspin.one)+abs2(kspin.two);
        T gabs2 = abs2(gspin.one)+abs2(gspin.two);
        int fac = round(T(10)*sqrt(kabs2*gabs2/kg2));
        check("polarization kg massless "+std::to_string(i),abs(contract(kmat,pol)),fac);
    }
}

template <typename T>
void test_polarization_normalization_massless(std::mt19937& gen) {
    using std::abs;
    using std::sqrt;
    using std::round;
    for (int i = 0; i < 100; ++i) {
        auto m = T(0);
        auto k = wvdw::random_momentum<T>(gen);
        set_special_test_mom_massless(i, k, m);
        k.zero=sqrt(spatnorm2(k)+m*m);
        auto g = wvdw::random_momentum<T>(gen); // gauge vector does not need to be lightlike
        auto kspin = vec2eigenkap(k, T(0)).kap1;
        auto gspin = vec2eigenkap(g, T(0)).kap1;
        std::array<wvdw::polarization<T,wvdw::index::ld,wvdw::index::l>, 2> polin = {
            wvdw::get_polarization<T,wvdw::polindex::p,wvdw::polkin::in>(kspin, gspin),
            wvdw::get_polarization<T,wvdw::polindex::m,wvdw::polkin::in>(kspin, gspin)
        };
        std::array<wvdw::polarization<T,wvdw::index::ld,wvdw::index::l>, 2> polout = {
            wvdw::get_polarization<T,wvdw::polindex::p,wvdw::polkin::out>(kspin, gspin),
            wvdw::get_polarization<T,wvdw::polindex::m,wvdw::polkin::out>(kspin, gspin)
        };
        wvdw::complex<T> res;
        // in the calculation of the norm, we expect cancellations of O(|k|^2|g|^2/<k*g>^2)
        T kg2 = abs2(kspin*gspin);
        T kabs2 = abs2(kspin.one)+abs2(kspin.two);
        T gabs2 = abs2(gspin.one)+abs2(gspin.two);
        int fac = round(T(10)*kabs2*gabs2/kg2);
        for (int a=0; a<2; ++a) {
            for (int b=0; b<2; ++b) {  
                res = wvdw::complex<T>{a==b ? -T(2) : T(0),T(0)};
                std::string msg = "polarization normalization massless "
                    + std::to_string(a) + " " + std::to_string(b) + "; test " + std::to_string(i);
                check(msg,abs(contract(polin[a],raise_first(raise_second(polout[b]))) - res),fac);
            }
        }
    }
}

template <typename T, wvdw::polindex I, wvdw::polkin K>
void test_polarization_gaugeshift(std::mt19937& gen) {
    using std::abs;
    using std::sqrt;
    using std::round;
    using std::max;
    for (int i = 0; i < 100; ++i) {
        auto m = T(0);
        auto k = wvdw::random_momentum<T>(gen);
        set_special_test_mom_massless(i, k, m);
        k.zero=sqrt(spatnorm2(k)+m*m);
        auto kmat = vec2tensor2(k);
        auto kspin = vec2eigenkap(k, T(0)).kap1;
        auto g1 = wvdw::random_momentum<T>(gen);
        auto g2 = wvdw::random_momentum<T>(gen);
        auto g1spin = vec2eigenkap(g1, T(0)).kap1;
        auto g2spin = vec2eigenkap(g2, T(0)).kap1;
        auto pol1 = wvdw::get_polarization<T,I,K>(kspin, g1spin);
        auto pol2 = wvdw::get_polarization<T,I,K>(kspin, g2spin);
        auto poldiff = pol1-pol2;
        std::string msg;
        wvdw::complex<T> res;
        // in the difference of pol vectors, we expect cancellations of O(max(|k||g_i|/<k*g_i>))
        T kg12 = abs2(kspin*g1spin);
        T kg22 = abs2(kspin*g2spin);
        T kabs2 = abs2(kspin.one)+abs2(kspin.two);
        T g1abs2 = abs2(g1spin.one)+abs2(g1spin.two);
        T g2abs2 = abs2(g2spin.one)+abs2(g2spin.two);
        int fac = round(T(10)*sqrt(kabs2*max(g1abs2/kg12,g2abs2/kg22))*kabs2); // second kabs2 is from kmat
        for (int a=0; a<2; a++) {
            for (int b=0; b<2; b++) {
                for (int c=0; c<2; c++) {
                    for (int d=0; d<2; d++) {
                        msg = "polarization gaugeshift component "+ std::to_string(a) + " " + std::to_string(b) +
                            " " + std::to_string(c) + " " + std::to_string(d) + "; test " + std::to_string(i);
                        res = component(poldiff,a,b)*component(kmat,c,d) - component(poldiff,c,d)*component(kmat,a,b);
                        check(msg, abs(res), fac);
                    }
                }
            }
        }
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

    // tensor2

    test_dotdot<float,wvdw::index::l,wvdw::index::l>(gen);
    test_dotdot<double,wvdw::index::l,wvdw::index::l>(gen);
    test_dotdot<double,wvdw::index::ld,wvdw::index::ud>(gen);
    test_dotdot<double,wvdw::index::u,wvdw::index::ld>(gen);
    test_dotdot<double,wvdw::index::ud,wvdw::index::u>(gen);

    test_lowerraise_first<float,wvdw::index::l,wvdw::index::u>(gen);
    test_lowerraise_first<double,wvdw::index::l,wvdw::index::u>(gen);
    test_lowerraise_first<double,wvdw::index::ld,wvdw::index::u>(gen);
    
    test_raiselower_first<float,wvdw::index::u,wvdw::index::u>(gen);
    test_raiselower_first<double,wvdw::index::u,wvdw::index::u>(gen);
    test_raiselower_first<double,wvdw::index::ud,wvdw::index::u>(gen);

    test_lowerraise_second<float,wvdw::index::l,wvdw::index::l>(gen);
    test_lowerraise_second<double,wvdw::index::l,wvdw::index::l>(gen);
    test_lowerraise_second<double,wvdw::index::l,wvdw::index::ld>(gen);
    
    test_raiselower_second<float,wvdw::index::l,wvdw::index::u>(gen);
    test_raiselower_second<double,wvdw::index::l,wvdw::index::u>(gen);
    test_raiselower_second<double,wvdw::index::l,wvdw::index::ud>(gen);
    
    test_raiselower_all<float,wvdw::index::u,wvdw::index::u>(gen);
    test_raiselower_all<double,wvdw::index::u,wvdw::index::u>(gen);
    test_raiselower_all<double,wvdw::index::ud,wvdw::index::ud>(gen);
    test_raiselower_all<double,wvdw::index::u,wvdw::index::ud>(gen);
    test_raiselower_all<double,wvdw::index::ud,wvdw::index::u>(gen);

    // momentum

    test_unit_products<float>();
    test_unit_products<double>();

    test_momentum_commutes<float>(gen);
    test_momentum_commutes<double>(gen);

    test_momentum_associative<float>(gen);
    test_momentum_associative<double>(gen);

    test_momentum_div<float>(gen);
    test_momentum_div<double>(gen);

    test_spatnorm2<float>();
    test_spatnorm2<double>();

    test_lightlike<float>(gen);
    test_lightlike<double>(gen);

    test_mass<float>(gen);
    test_mass<double>(gen);

    test_momtens<float>();
    test_momtens<double>();

    test_momtens_contract<float>(gen);
    test_momtens_contract<double>(gen);

    test_momtens_contract_first<float>();
    test_momtens_contract_first<double>();
    
    test_momtens_contract_first_random<float>(gen);
    test_momtens_contract_first_random<double>(gen);
    
    test_momtens_contract_second<float>();
    test_momtens_contract_second<double>();
    
    test_momtens_contract_second_random<float>(gen);
    test_momtens_contract_second_random<double>(gen);

    test_momtens_eigensystem<float>(gen);
    test_momtens_eigensystem<double>(gen);

    test_diracspinor_weyl<float,wvdw::diracsign::p,wvdw::diracindex::one>(gen);
    test_diracspinor_weyl<float,wvdw::diracsign::m,wvdw::diracindex::one>(gen);
    test_diracspinor_weyl<float,wvdw::diracsign::p,wvdw::diracindex::two>(gen);
    test_diracspinor_weyl<float,wvdw::diracsign::m,wvdw::diracindex::two>(gen);
    test_diracspinor_weyl<double,wvdw::diracsign::p,wvdw::diracindex::one>(gen);
    test_diracspinor_weyl<double,wvdw::diracsign::m,wvdw::diracindex::one>(gen);
    test_diracspinor_weyl<double,wvdw::diracsign::p,wvdw::diracindex::two>(gen);
    test_diracspinor_weyl<double,wvdw::diracsign::m,wvdw::diracindex::two>(gen);

    test_diracspinor_normalization<float>(gen);
    test_diracspinor_normalization<double>(gen);

    test_polarization_kg_massless<float,wvdw::polindex::p,wvdw::polkin::in>(gen);
    test_polarization_kg_massless<float,wvdw::polindex::m,wvdw::polkin::in>(gen);
    test_polarization_kg_massless<float,wvdw::polindex::p,wvdw::polkin::out>(gen);
    test_polarization_kg_massless<float,wvdw::polindex::m,wvdw::polkin::out>(gen);
    test_polarization_kg_massless<double,wvdw::polindex::p,wvdw::polkin::in>(gen);
    test_polarization_kg_massless<double,wvdw::polindex::m,wvdw::polkin::in>(gen);
    test_polarization_kg_massless<double,wvdw::polindex::p,wvdw::polkin::out>(gen);
    test_polarization_kg_massless<double,wvdw::polindex::m,wvdw::polkin::out>(gen);

    test_polarization_normalization_massless<float>(gen);
    test_polarization_normalization_massless<double>(gen);

    test_polarization_gaugeshift<float,wvdw::polindex::p,wvdw::polkin::in>(gen);
    test_polarization_gaugeshift<float,wvdw::polindex::m,wvdw::polkin::in>(gen);
    test_polarization_gaugeshift<float,wvdw::polindex::p,wvdw::polkin::out>(gen);
    test_polarization_gaugeshift<float,wvdw::polindex::m,wvdw::polkin::out>(gen);
    test_polarization_gaugeshift<double,wvdw::polindex::p,wvdw::polkin::in>(gen);
    test_polarization_gaugeshift<double,wvdw::polindex::m,wvdw::polkin::in>(gen);
    test_polarization_gaugeshift<double,wvdw::polindex::p,wvdw::polkin::out>(gen);
    test_polarization_gaugeshift<double,wvdw::polindex::m,wvdw::polkin::out>(gen);

    test_diracspinor_mf<float>(gen);
    test_diracspinor_mf<double>(gen);

    // summarize unit tests
    std::cout << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}