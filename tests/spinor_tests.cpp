// spinor_tests.cpp

#include "test_harness.hpp"
#include "test_helpers.hpp"

template <typename T, wvdw::index I>
void test_spinorprod_sign() {
    auto phi = wvdw::spinor<T, I>{{T(1), T(0)}, {T(0), T(0)}};
    auto psi = wvdw::spinor<T, I>{{T(0), T(0)}, {T(1), T(0)}};
    wvdw::complex<T> one{T(1), T(0)};
    check_precision("spinorprod sign", "", abs((phi*psi) - one), 10);
}

template <typename T, wvdw::index I>
void test_spinorprod_antisymm(wvdw::spinor<T, I> phi, wvdw::spinor<T, I> psi) {
    check_precision("spinorprod antisymm", "", abs((phi*psi) + (psi*phi)), 10);
}

template <typename T, wvdw::index I>
void test_dotted_product(wvdw::spinor<T, I> phi, wvdw::spinor<T, I> psi) {
    check_precision("dotted product", "", abs(conj(phi*psi) + (conj(psi)*conj(phi))), 10);
}

template <typename T, wvdw::index I>
void test_raised_product(wvdw::spinor<T, I> phi, wvdw::spinor<T, I> psi) {
    static_assert(I == wvdw::index::l || I == wvdw::index::ld, "test_raised_product needs a lower index");
    check_precision("raised product", "", abs((phi*psi) - (raise(phi)*raise(psi))), 10);
}

template <typename T, wvdw::index I>
void test_spinorprod_vs_contract(wvdw::spinor<T, I> phi, wvdw::spinor<T, I> psi) {
    static_assert(I == wvdw::index::l || I == wvdw::index::ld, "test_raiselower needs a lower index");
    check_precision("spinorprod vs contract", "cpt 1", abs((phi*psi) - contract(phi, raise(psi))), 10);
    check_precision("spinorprod vs contract", "cpt 2", abs((phi*psi) + contract(raise(phi), psi)), 10);
    check_precision("spinorprod vs contract", "cpt 3", abs(conj(phi*psi) - contract(conj(phi), conj(raise(psi)))), 10);
    check_precision("spinorprod vs contract", "cpt 4", abs(conj(phi*psi) + contract(conj(raise(phi)), conj(psi))), 10);
}

template <typename T, wvdw::index I>
void test_schouten(wvdw::spinor<T, I> phi, wvdw::spinor<T, I> psi, wvdw::spinor<T, I> xi, wvdw::spinor<T, I> eta) {
    check_precision("schouten", "", abs((phi*psi)*(xi*eta) + (phi*xi)*(eta*psi) + (phi*eta)*(psi*xi)), 20);
}

template <typename T, wvdw::index I>
void test_dotdot(wvdw::spinor<T, I> phi) {
    auto res = conj(conj(phi));
    check_precision("dotdot", "cpt one", abs(res.one - phi.one), 10);
    check_precision("dotdot", "cpt two", abs(res.two - phi.two), 10);
}

template <typename T, wvdw::index I>
void test_raiselower(wvdw::spinor<T, I> phi) {
    static_assert(I == wvdw::index::u || I == wvdw::index::ud, "test_raiselower needs an upper index");
    auto res = raise(lower(phi));
    check_precision("raiselower", "cpt one", abs(res.one - phi.one), 10);
    check_precision("raiselower", "cpt two", abs(res.two - phi.two), 10);
}

template <typename T, wvdw::index I>
void test_lowerraise(wvdw::spinor<T, I> phi) {
    static_assert(I == wvdw::index::l || I == wvdw::index::ld, "test_raiselower needs a lower index");
    auto res = lower(raise(phi));
    check_precision("lowerraise", "cpt one", abs(res.one - phi.one), 10);
    check_precision("lowerraise", "cpt two", abs(res.two - phi.two), 10);
}

// run all tests
// because this takes gen by value, the RN generated for float and double
// are the same; we can compare the results of the two types one-to-one
template <typename T, wvdw::index I>
void run_all(std::mt19937 gen) {

    test_spinorprod_sign<T, I>();

    for (int i = 0; i < 100; ++i) {

        // we want the same random objects for double and float
        // thus: prepare in double precision ...
        auto phi_dbl = wvdw::random_spinor<double, I>(gen);
        auto psi_dbl = wvdw::random_spinor<double, I>(gen);
        auto xi_dbl  = wvdw::random_spinor<double, I>(gen);
        auto eta_dbl = wvdw::random_spinor<double, I>(gen);
        // then convert to the desired type (double/float)
        auto phi = wvdw::from_dbl_to_type<T>(phi_dbl);
        auto psi = wvdw::from_dbl_to_type<T>(psi_dbl);
        auto xi  = wvdw::from_dbl_to_type<T>(xi_dbl);
        auto eta = wvdw::from_dbl_to_type<T>(eta_dbl);

        test_spinorprod_antisymm<T, I>(phi, psi);

        test_dotted_product<T, I>(phi, psi);

        test_schouten<T, I>(phi, psi, xi, eta);

        test_dotdot<T, I>(phi);

        // tests that need lower indices
        if constexpr (I == wvdw::index::l || I == wvdw::index::ld) {

            test_raised_product<T, I>(phi, psi);

            test_spinorprod_vs_contract<T, I>(phi, psi);

            test_lowerraise<T, I>(phi);

        }

        // tests that need upper indices
        if constexpr (I == wvdw::index::u || I == wvdw::index::ud) {

            test_raiselower<T, I>(phi);

        }

    }
}

int main() {

    std::mt19937 gen(12345);

    run_all<float, wvdw::index::l>(gen);
    run_all<float, wvdw::index::ld>(gen);
    run_all<float, wvdw::index::u>(gen);
    run_all<float, wvdw::index::ud>(gen);
    run_all<double, wvdw::index::l>(gen);
    run_all<double, wvdw::index::ld>(gen);
    run_all<double, wvdw::index::u>(gen);
    run_all<double, wvdw::index::ud>(gen);

    print_precision_table();

    std::cout << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
