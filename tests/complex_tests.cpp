// complex_tests.cpp

#include "test_harness.hpp"
#include "test_helpers.hpp"

template <typename T>
void test_complex_commutes(wvdw::complex<T> a, wvdw::complex<T> b) {
    check_precision("complex commutes", "", abs(a*b - b*a), 10);
}

template <typename T>
void test_imagi_square() {
    wvdw::complex<T> imagi{T(0), T(1)};
    wvdw::complex<T> one{T(1), T(0)};
    check_precision("imagi square", "", abs(imagi*imagi + one), 10);
}

template <typename T>
void test_abs_mult(wvdw::complex<T> a, wvdw::complex<T> b) {
    check_precision("abs mult", "", abs(abs(a)*abs(b) - abs(a*b)), 10);
}

template <typename T>
void test_mult_conj(wvdw::complex<T> a) {
    wvdw::complex<T> res{abs2(a), T(0)};
    check_precision("mult conj", "", abs(a*conj(a) - res), 10);
}

template <typename T>
void test_mult_div(wvdw::complex<T> a, wvdw::complex<T> b) {
    check_precision("mult div", "", abs((a*b)/b - a), 10);
}

template <typename T>
void test_realmult_div(wvdw::complex<T> a, T r) {
    check_precision("realmult div", "", abs((a*r)/r - a), 10);
}

template <typename T>
void test_mult_real_vs_complex(wvdw::complex<T> a, T r) {
    wvdw::complex<T> b{r, T(0)};
    check_precision("mult real vs complex", "", abs(r*a - b*a), 10);
}

template <typename T>
void test_unary_minus(wvdw::complex<T> a) {
    check_precision("unary minus", "", abs(a + (-a)), 10);
}

// run all tests
// because this takes gen by value, the RN generated for float and double
// are the same; we can compare the results of the two types one-to-one
template <typename T>
void run_all(std::mt19937 gen) {

    for (int i = 0; i < 100; ++i) {

        // we want the same random objects for double and float
        // thus: prepare in double precision ...
        auto a_dbl = wvdw::random_complex<double>(gen);
        auto b_dbl = wvdw::random_complex<double>(gen);
        T r_dbl = wvdw::random_real<double>(gen);
        // then convert to the desired type (double/float)
        auto a = wvdw::from_dbl_to_type<T>(a_dbl);
        auto b = wvdw::from_dbl_to_type<T>(b_dbl);
        T r = T(r_dbl);

        test_complex_commutes<T>(a, b);

        test_imagi_square<T>();

        test_abs_mult<T>(a, b);

        test_mult_conj<T>(a);

        test_mult_div<T>(a, b);

        test_realmult_div<T>(a, r);

        test_mult_real_vs_complex<T>(a, r);

        test_unary_minus<T>(a);

    }
}

int main() {

    std::mt19937 gen(12345);

    run_all<float>(gen);
    run_all<double>(gen);

    print_precision_table();

    std::cout << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
