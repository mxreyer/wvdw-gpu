// spinor_tests.cpp

#include <iostream>
#include <limits>
#include <random>
#include <wvdw/spinor.hpp>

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

template <typename T>
std::ostream& operator<<(std::ostream& os, const spinor<T>& phi) {
    os << "(" << phi.one << ", " << phi.two << ")";
    return os;
}

template <typename T>
complex<T> random_complex(std::mt19937& gen) {
    std::uniform_real_distribution<T> dist(T(-1),T(1));
    T re = dist(gen);
    T im = dist(gen);
    return {re, im};
}

template <typename T>
T random_real(std::mt19937& gen) {
    std::uniform_real_distribution<T> dist(T(-1),T(1));
    T x = dist(gen);
    return x;
}

template <typename T>
spinor<T> random_spinor(std::mt19937& gen) {
    auto a = wvdw::random_complex<T>(gen);
    auto b = wvdw::random_complex<T>(gen);
    return {a, b};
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

template <typename T>
void test_spinorprod_sign() {
    auto phi = wvdw::spinor<T>{{T(1),T(0)},{T(0),T(0)}};
    auto psi = wvdw::spinor<T>{{T(0),T(0)},{T(1),T(0)}};
    wvdw::complex<T> one{T(1), T(0)};
    check("spinorprod sign", abs(phi*psi - one),10);
}

template <typename T>
void test_spinorprod_antisymm(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto phi = wvdw::random_spinor<T>(gen);
        auto psi = wvdw::random_spinor<T>(gen);
        check("spinorprod antisymm", abs(phi*psi + psi*phi),10);
    }
}

template <typename T>
void test_schouten(std::mt19937& gen) {
    for (int i = 0; i < 100; ++i) {
        auto phi = wvdw::random_spinor<T>(gen);
        auto psi = wvdw::random_spinor<T>(gen);
        auto xi  = wvdw::random_spinor<T>(gen);
        auto eta = wvdw::random_spinor<T>(gen);
        check("schouten", abs((phi*psi)*(xi*eta) + (phi*xi)*(eta*psi) + (phi*eta)*(psi*xi)),20);
    }
}

int main() {

    // complex numbers
    double x(10.);
    wvdw::complex<double> z1{1.0, 1.0};
    wvdw::complex<double> z2{3.0, 5.0};
    std::cout << "x=" << x <<"\n";
    std::cout << "z1=" << z1 <<"\n";
    std::cout << "z2=" << z2 <<"\n";
    std::cout << "-z1=" << -z1 <<"\n";
    std::cout << "z1+z2=" << z1+z2 <<"\n";
    std::cout << "z1-z2=" << z1-z2 <<"\n";
    std::cout << "z1*z2=" << z1*z2 <<"\n";
    std::cout << "x*z1=" << x*z1 <<"\n";
    std::cout << "z1*x=" << z1*x <<"\n";
    std::cout << "z1/z2=" << z1/z2 <<"\n";
    std::cout << "z1/x=" << z1/x <<"\n";
    std::cout << "conj(z1)=" << conj(z1) <<"\n";
    std::cout << "|z1|^2=" << abs2(z1) <<"\n";
    std::cout << "|z1|=" << abs(z1) <<"\n";
    std::cout << "arg(z1)=" << arg(z1) <<"\n";
    std::cout << "arg(conj(-z1))=" << arg(conj(-z1)) <<"\n";
    std::cout << "arg(-z1)=" << arg(-z1) <<"\n";
    std::cout << "arg(conj(z1))=" << arg(conj(z1)) <<"\n";
    std::cout << "\n";

    // spinors
    double sqrt2(std::sqrt(2.));
    wvdw::complex<double> opi{1.,1.};
    wvdw::spinor<double> phi{{1., -1.}, { 1.,  1.}};
    wvdw::spinor<double> psi{{1.,  1.}, {-1., -1.}};
    phi=phi/sqrt2;
    psi=psi/sqrt2;
    std::cout << "phi=" << phi <<"\n";
    std::cout << "psi=" << psi <<"\n";
    std::cout << "<phi psi>=" << phi*psi <<"\n";
    std::cout << "phi*(1+i)=" << phi*opi <<"\n";
    std::cout << "(1+i)*phi=" << opi*phi <<"\n";
    std::cout << "phi*2=" << phi*2. <<"\n";
    std::cout << "2*phi=" << 2.*phi <<"\n";
    std::cout << "phi/(1+i)=" << phi/opi <<"\n";
    std::cout << "phi/2=" << phi/2. <<"\n";
    std::cout << "phi=" << phi <<"\n";
    std::cout << "phi=" << phi <<"\n";

    // unit tests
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
    test_spinorprod_sign<float>();
    test_spinorprod_sign<double>();
    test_spinorprod_antisymm<float>(gen);
    test_spinorprod_antisymm<double>(gen);
    test_schouten<float>(gen);
    test_schouten<double>(gen);
    std::cout << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}