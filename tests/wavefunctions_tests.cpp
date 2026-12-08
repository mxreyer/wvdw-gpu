// wavefunctions_tests.cpp

#include "test_harness.hpp"
#include "test_helpers.hpp"
#include "special_cases.hpp"
#include <wvdw/wavefunctions.hpp>

/****************************************************/
/* dirac spinor wave functions                      */
/****************************************************/

template <typename T, wvdw::diracsign S, wvdw::diracindex I>
void test_diracspinor_weyl(wvdw::momentum<T> k, T m) {
    using std::abs;
    using std::sqrt;
    auto kmat      = vec2tensor(k);
    auto dirac_psi = wvdw::get_diracspinor<T, S, I>(k, m);
    auto weqn1_lhs = contract_second(conj(kmat), dirac_psi.psi);
    auto weqn1_rhs = T(to_int(S))*m*dirac_psi.phi;
    auto weqn2_lhs = contract_second(raise_first(raise_second(kmat)), dirac_psi.phi);
    auto weqn2_rhs = T(to_int(S))*m*dirac_psi.psi;
    check_precision("weyl equation", "eqn 1 cpt 1", abs(weqn1_lhs.one - weqn1_rhs.one), 10);
    check_precision("weyl equation", "eqn 1 cpt 2", abs(weqn1_lhs.two - weqn1_rhs.two), 10);
    check_precision("weyl equation", "eqn 2 cpt 1", abs(weqn2_lhs.one - weqn2_rhs.one), 10);
    check_precision("weyl equation", "eqn 2 cpt 2", abs(weqn2_lhs.two - weqn2_rhs.two), 10);
}

template <typename T>
void test_diracspinor_normalization(wvdw::momentum<T> k, T m) {
    using std::abs;
    using std::sqrt;
    std::array<wvdw::diracspinor<T>, 4> dirac_psi = {
        wvdw::get_diracspinor<T, wvdw::diracsign::p, wvdw::diracindex::one>(k, m),
        wvdw::get_diracspinor<T, wvdw::diracsign::m, wvdw::diracindex::one>(k, m),
        wvdw::get_diracspinor<T, wvdw::diracsign::p, wvdw::diracindex::two>(k, m),
        wvdw::get_diracspinor<T, wvdw::diracsign::m, wvdw::diracindex::two>(k, m)
    };
    std::array<wvdw::diracspinorbar<T>, 4> dirac_psibar = {
        wvdw::get_diracspinorbar<T, wvdw::diracsign::p, wvdw::diracindex::one>(k, m),
        wvdw::get_diracspinorbar<T, wvdw::diracsign::m, wvdw::diracindex::one>(k, m),
        wvdw::get_diracspinorbar<T, wvdw::diracsign::p, wvdw::diracindex::two>(k, m),
        wvdw::get_diracspinorbar<T, wvdw::diracsign::m, wvdw::diracindex::two>(k, m)
    };
    const int sgn[4] = {+1, -1, +1, -1};
    const int idx[4] = { 1,  1,  2,  2};
    wvdw::complex<T> exp, res;
    std::string nme, det;
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            // dagger version - note: we are contracting dotted with undotted -> not Lorentz-invariant!
            // the paper (3.7) needs correction: for opposite signs, same indices, get 2*|k|
            if (a == b) { // same signs, same indices
                exp = wvdw::complex<T>{T(2)*k.zero, T(0)};
            } else if (idx[a] == idx[b]) { // opposite signs, same indices
                exp = wvdw::complex<T>{T(2)*spatnorm(k), T(0)};
            } else { // all other combinations
                exp = wvdw::complex<T>{T(0), T(0)};
            }
            res =  conj(dirac_psi[a].phi.one)*dirac_psi[b].phi.one
                 + conj(dirac_psi[a].phi.two)*dirac_psi[b].phi.two
                 + conj(dirac_psi[a].psi.one)*dirac_psi[b].psi.one
                 + conj(dirac_psi[a].psi.two)*dirac_psi[b].psi.two;
            nme = "diracspinor normalization";
            det = "dagger, " + std::to_string(a) + ", " + std::to_string(b);
            check_precision(nme, det, abs(exp - res), 10);
            // barred version
            exp = wvdw::complex<T>{(a == b ? sgn[a]*T(2)*m : T(0)), T(0)};
            res = contract(dirac_psibar[a].phi, dirac_psi[b].phi) + contract(dirac_psibar[a].psi, dirac_psi[b].psi);
            nme = "dirac spinor normalization";
            det = "barred, " + std::to_string(a) + ", " + std::to_string(b);
            check_precision(nme, det, abs(exp - res), 10);
        }
    }
}

template <typename T>
void test_diracspinor_mf(wvdw::momentum<T> k, T m) {
    using std::abs;
    using std::sqrt;
    auto dirac_psibar_plsone = wvdw::get_diracspinorbar<T, wvdw::diracsign::p, wvdw::diracindex::one>(k, m);
    auto dirac_psibar_plstwo = wvdw::get_diracspinorbar<T, wvdw::diracsign::p, wvdw::diracindex::two>(k, m);
    auto dirac_psi_minone    = wvdw::get_diracspinor   <T, wvdw::diracsign::m, wvdw::diracindex::one>(k, m);
    auto dirac_psi_mintwo    = wvdw::get_diracspinor   <T, wvdw::diracsign::m, wvdw::diracindex::two>(k, m);
    // (4.8), (4.13): <phi,psi> = +m_f for the first pair, −m_f for the second pair
    check_precision("<phi,psi>=+-mf", "psibar+1", abs(contract(dirac_psibar_plsone.phi, conj(dirac_psibar_plsone.psi)) - wvdw::complex<T>{m, T(0)}), 10);
    check_precision("<phi,psi>=+-mf", "psibar+2", abs(contract(dirac_psibar_plstwo.phi, conj(dirac_psibar_plstwo.psi)) - wvdw::complex<T>{m, T(0)}), 10);
    check_precision("<phi,psi>=+-mf", "psi-1",    abs(contract(dirac_psi_minone.phi,    conj(dirac_psi_minone.psi))    + wvdw::complex<T>{m, T(0)}), 10);
    check_precision("<phi,psi>=+-mf", "psi-2",    abs(contract(dirac_psi_mintwo.phi,    conj(dirac_psi_mintwo.psi))    + wvdw::complex<T>{m, T(0)}), 10);
}

/****************************************************/
/* polarization vector wave functions               */
/****************************************************/

template <typename T, wvdw::polindex I, wvdw::polkin K>
void test_polarization_kg_massless(wvdw::momentum<T> k, wvdw::momentum<T> g) {
    using std::abs;
    using std::sqrt;
    using std::round;
    auto kmat  = raise_first(raise_second(vec2tensor(k)));
    auto kspin = vec2eigenkap(k, T(0)).kap1;
    auto gspin = vec2eigenkap(g, T(0)).kap1;
    auto pol = wvdw::get_polarization<T, I, K>(kspin, gspin);
    check_precision("klein-gordon", "massless", abs(contract(kmat, pol)), T(100));
}

template <typename T>
void test_polarization_normalization_massless(wvdw::momentum<T> k, wvdw::momentum<T> g) {
    using std::abs;
    using std::sqrt;
    using std::round;
    auto kspin = vec2eigenkap(k, T(0)).kap1;
    auto gspin = vec2eigenkap(g, T(0)).kap1;
    std::array<wvdw::polarization<T, wvdw::index::ld, wvdw::index::l>, 2> polin = {
        wvdw::get_polarization<T, wvdw::polindex::p, wvdw::polkin::in>(kspin, gspin),
        wvdw::get_polarization<T, wvdw::polindex::m, wvdw::polkin::in>(kspin, gspin)
    };
    std::array<wvdw::polarization<T, wvdw::index::ld, wvdw::index::l>, 2> polout = {
        wvdw::get_polarization<T, wvdw::polindex::p, wvdw::polkin::out>(kspin, gspin),
        wvdw::get_polarization<T, wvdw::polindex::m, wvdw::polkin::out>(kspin, gspin)
    };
    wvdw::complex<T> res;
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            res = wvdw::complex<T>{a == b ? -T(2) : T(0), T(0)};
            std::string nme = "polarization normalization";
            std::string det = "massless, " + std::to_string(a) + ", " + std::to_string(b);
            check_precision(nme, det, abs(contract(polin[a], raise_first(raise_second(polout[b]))) - res), T(100));
        }
    }
}

template <typename T, wvdw::polindex I, wvdw::polkin K>
void test_polarization_gaugeshift_massless(wvdw::momentum<T> k, wvdw::momentum<T> g1, wvdw::momentum<T> g2) {
    using std::abs;
    using std::sqrt;
    using std::round;
    using std::max;
    auto kmat = vec2tensor(k);
    auto kspin = vec2eigenkap(k, T(0)).kap1;
    auto g1spin = vec2eigenkap(g1, T(0)).kap1;
    auto g2spin = vec2eigenkap(g2, T(0)).kap1;
    auto pol1 = wvdw::get_polarization<T, I, K>(kspin, g1spin);
    auto pol2 = wvdw::get_polarization<T, I, K>(kspin, g2spin);
    auto poldiff = pol1 - pol2;
    std::string nme, det;
    wvdw::complex<T> res;
    for (int a = 0; a < 2; a++) {
        for (int b = 0; b < 2; b++) {
            for (int c = 0; c < 2; c++) {
                for (int d = 0; d < 2; d++) {
                    nme = "polarization gaugeshift";
                    det = "cpt " + std::to_string(a) + ", " + std::to_string(b) +
                        "; " + std::to_string(c) + ", " + std::to_string(d);
                    res = component(poldiff, a, b)*component(kmat, c, d) - component(poldiff, c, d)*component(kmat, a, b);
                    check_precision(nme, det, abs(res), T(100));
                }
            }
        }
    }
}

// run all tests
// because this takes gen by value, the RN generated for float and double
// are the same; we can compare the results of the two types one-to-one
template <typename T>
void run_all(std::mt19937 gen) {

    // massive + massless tests
    for (int i = 0; i < 100; ++i) {

        // we want the same random objects for double and float
        // thus: prepare in double precision ...
        auto m_dbl = abs(wvdw::random_real<double>(gen));
        auto k_dbl = wvdw::random_momentum<double>(gen);
        k_dbl.zero = sqrt(spatnorm2(k_dbl) + m_dbl*m_dbl);
        // then convert to the desired type (double/float)
        T m = T(m_dbl);
        auto k = wvdw::from_dbl_to_type<T>(k_dbl);
        // define special cases
        set_special_test_mom(i, k, m);
        set_special_test_mom_massless(i, k, m);

        test_diracspinor_weyl<T, wvdw::diracsign::p, wvdw::diracindex::one>(k, m);
        test_diracspinor_weyl<T, wvdw::diracsign::m, wvdw::diracindex::one>(k, m);
        test_diracspinor_weyl<T, wvdw::diracsign::p, wvdw::diracindex::two>(k, m);
        test_diracspinor_weyl<T, wvdw::diracsign::m, wvdw::diracindex::two>(k, m);

        test_diracspinor_normalization<T>(k, m);

        test_diracspinor_mf<T>(k, m);

    }

    // massless only tests
    for (int i = 0; i < 100; ++i) {

        // we want the same random objects for double and float
        // thus: prepare in double precision ...
        auto m_dbl = 0.;
        auto k_dbl = wvdw::random_momentum<double>(gen);
        k_dbl.zero = sqrt(spatnorm2(k_dbl) + m_dbl*m_dbl);
        auto g1_dbl = wvdw::random_momentum<double>(gen);
        auto g2_dbl = wvdw::random_momentum<double>(gen);
        // then convert to the desired type (double/float)
        T m = T(m_dbl);
        auto k  = wvdw::from_dbl_to_type<T>(k_dbl);
        auto g1 = wvdw::from_dbl_to_type<T>(g1_dbl);
        auto g2 = wvdw::from_dbl_to_type<T>(g2_dbl);
        // define special cases
        set_special_test_mom_massless(i, k, m);

        test_polarization_kg_massless<T, wvdw::polindex::p, wvdw::polkin::in>(k, g1);
        test_polarization_kg_massless<T, wvdw::polindex::m, wvdw::polkin::in>(k, g1);
        test_polarization_kg_massless<T, wvdw::polindex::p, wvdw::polkin::out>(k, g1);
        test_polarization_kg_massless<T, wvdw::polindex::m, wvdw::polkin::out>(k, g1);

        test_polarization_normalization_massless<T>(k, g1);

        test_polarization_gaugeshift_massless<T, wvdw::polindex::p, wvdw::polkin::in>(k, g1, g2);
        test_polarization_gaugeshift_massless<T, wvdw::polindex::m, wvdw::polkin::in>(k, g1, g2);
        test_polarization_gaugeshift_massless<T, wvdw::polindex::p, wvdw::polkin::out>(k, g1, g2);
        test_polarization_gaugeshift_massless<T, wvdw::polindex::m, wvdw::polkin::out>(k, g1, g2);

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
