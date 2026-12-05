// aa_ffbar_tests.cpp

#include "tests_common.hpp"
#include <wvdw/spinor.hpp>
#include <wvdw/momentum.hpp>
#include <wvdw/wavefunctions.hpp>
#include <mcps/twobody.hpp>
#include <procs/aa_ffbar.hpp>

//template <typename T>
//void test_() {
//    check("", "", abs(),10);
//}

template <typename T>
void test_lit_me2(wvdw::momentum<T> k1mu, wvdw::momentum<T> k2mu,
                 wvdw::momentum<T> pmu, wvdw::momentum<T> ppmu,
                 T mf, T Qf, T e) {
    auto res1 = me2_ss<T>(k1mu, k2mu, pmu, ppmu, mf, Qf, e);
    T mf2 = mf*mf;
    T a   = T(1)/(pmu*k1mu) + T(1)/(pmu*k2mu);
    T lit  = T(2)*Qf*Qf*Qf*Qf*e*e*e*e * (
        (pmu*k2mu)/(pmu*k1mu) + (pmu*k1mu)/(pmu*k2mu) + T(2)*mf2*a - mf2*mf2*a*a
    ) ;
    T scale = Qf*Qf*Qf*Qf*e*e*e*e; // natural size of |M|^2
    T denom = abs(res1) + abs(lit) + scale;
    check("lit me2", "", abs(res1-lit)/denom,30);
}

template <typename T, wvdw::polindex P1, wvdw::polindex P2, wvdw::polindex P3, wvdw::polindex P4>
void test_parity(wvdw::momentum<T> k1mu, wvdw::momentum<T> k2mu,
                 wvdw::momentum<T> pmu, wvdw::momentum<T> ppmu,
                 T mf, T Qf, T e) {
    T sgn = (P3 == P4 ? T(1) : -T(1));
    auto res1 = amp<T,P1,P2,P3,P4>(k1mu, k2mu, pmu, ppmu, mf, Qf, e);
    auto res2 = amp<T,flip(P1),flip(P2),flip(P3),flip(P4)>(k1mu, k2mu, pmu, ppmu, mf, Qf, e);
    T scale = Qf*Qf*e*e; // natural size of |M|
    T denom = abs(res1) + abs(res2) + scale;
    check("parity", "", abs(res1+sgn*conj(res2))/denom,10);
}

template <typename T, wvdw::polindex P1, wvdw::polindex P2, wvdw::polindex P3, wvdw::polindex P4>
void test_cp(wvdw::momentum<T> k1mu, wvdw::momentum<T> k2mu,
             wvdw::momentum<T> pmu, wvdw::momentum<T> ppmu,
             T mf, T Qf, T e) {
    T sgn = (P3 == P4 ? T(1) : -T(1));
    auto res1 = amp<T,P1,P2,P3,P4>(k1mu, k2mu, pmu, ppmu, mf, Qf, e);
    auto res2 = amp<T,flip(P1),flip(P2),flip(P4),flip(P3)>(k1mu, k2mu, ppmu, pmu, mf, Qf, e);
    T scale = Qf*Qf*e*e; // natural size of |M|
    T denom = abs(res1) + abs(res2) + scale;
    check("cp", "", abs(res1-sgn*conj(res2))/denom,10);
}

template <typename T, wvdw::polindex P1, wvdw::polindex P2, wvdw::polindex P3, wvdw::polindex P4>
void test_bose(wvdw::momentum<T> k1mu, wvdw::momentum<T> k2mu,
               wvdw::momentum<T> pmu, wvdw::momentum<T> ppmu,
               T mf, T Qf, T e) {
    auto res1 = amp<T,P1,P2,P3,P4>(k1mu, k2mu, pmu, ppmu, mf, Qf, e);
    auto res2 = amp<T,P2,P1,P3,P4>(k2mu, k1mu, pmu, ppmu, mf, Qf, e);
    T scale = Qf*Qf*e*e; // natural size of |M|
    T denom = abs(res1) + abs(res2) + scale;
    check("bose", "", abs(res1-res2)/denom,10);
}

template <typename T, wvdw::polindex P1, wvdw::polindex P2, wvdw::polindex P3, wvdw::polindex P4>
void test_rotation(wvdw::momentum<T> k1mu, wvdw::momentum<T> k2mu,
                   wvdw::momentum<T> pmu, wvdw::momentum<T> ppmu,
                   T mf, T Qf, T e, T phi) {
    auto res1 = abs2(amp<T,P1,P2,P3,P4>(k1mu, k2mu, pmu, ppmu, mf, Qf, e));
    auto res2 = abs2(amp<T,P1,P2,P3,P4>(k1mu, k2mu, rotate3(pmu,phi), rotate3(ppmu,phi), mf, Qf, e));
    T scale = Qf*Qf*Qf*Qf*e*e*e*e; // natural size of |M|^2
    T denom = abs(res1) + abs(res2) + scale;
    check("rotation", "", abs(res1-res2)/denom,20);
}

// run all tests
// because this takes gen by value, the RN generated for float and double
// are the same; we can compare the results of the two types one-two-one
template <typename T, wvdw::polindex P1, wvdw::polindex P2, wvdw::polindex P3, wvdw::polindex P4>
void run_all(std::mt19937 gen) {

    for (int i = 0; i < 100; ++i) {

        // we want the same random objects for double and float
        // thus: prepare in double precision ...
        double Qf_dbl     = 1.;
        double e_dbl      = 1.;
        double sqrts_dbl  = 1.;
        double mf_dbl     = abs(wvdw::random_real<double>(gen)) * sqrts_dbl/2.;
        double phi_dbl    = abs(wvdw::random_real<double>(gen)) * 2.*M_PI;
        double phirot_dbl = abs(wvdw::random_real<double>(gen)) * 2.*M_PI;
        double cth_dbl    = wvdw::random_real<double>(gen);
        // then convert to the desired type (double/float)
        auto Qf     = T(Qf_dbl);
        auto e      = T(e_dbl);
        auto sqrts  = T(sqrts_dbl);
        auto mf     = T(mf_dbl);
        auto phi    = T(phi_dbl);
        auto phirot = T(phirot_dbl);
        auto cth    = T(cth_dbl);
        // special cases
        T mtmp(0);
        set_special_test_psparam(i, sqrts, mf, mtmp, cth);

        // compute momenta and spinors
        wvdw::momentum<T> k1mu, k2mu, pmu, ppmu;
        mcps::set_is_momenta<T>(k1mu, k2mu, sqrts);
        mcps::set_fs_momenta<T>(pmu, ppmu, mf, mf, sqrts, phi, cth);

        test_lit_me2 <T>(k1mu, k2mu, pmu, ppmu, mf, Qf, e);

        test_parity  <T,P1,P2,P3,P4>(k1mu, k2mu, pmu, ppmu, mf, Qf, e);

        test_cp      <T,P1,P2,P3,P4>(k1mu, k2mu, pmu, ppmu, mf, Qf, e);

        test_bose    <T,P1,P2,P3,P4>(k1mu, k2mu, pmu, ppmu, mf, Qf, e);

        test_rotation<T,P1,P2,P3,P4>(k1mu, k2mu, pmu, ppmu, mf, Qf, e, phirot);

    }
}

int main() {

    std::mt19937 gen(12345);

    run_all<float,wvdw::polindex::p,wvdw::polindex::p,wvdw::polindex::p,wvdw::polindex::p>(gen);
    run_all<float,wvdw::polindex::p,wvdw::polindex::p,wvdw::polindex::p,wvdw::polindex::m>(gen);
    run_all<float,wvdw::polindex::p,wvdw::polindex::p,wvdw::polindex::m,wvdw::polindex::p>(gen);
    run_all<float,wvdw::polindex::p,wvdw::polindex::p,wvdw::polindex::m,wvdw::polindex::m>(gen);
    run_all<float,wvdw::polindex::p,wvdw::polindex::m,wvdw::polindex::p,wvdw::polindex::p>(gen);
    run_all<float,wvdw::polindex::p,wvdw::polindex::m,wvdw::polindex::p,wvdw::polindex::m>(gen);
    run_all<float,wvdw::polindex::p,wvdw::polindex::m,wvdw::polindex::m,wvdw::polindex::p>(gen);
    run_all<float,wvdw::polindex::p,wvdw::polindex::m,wvdw::polindex::m,wvdw::polindex::m>(gen);
    run_all<float,wvdw::polindex::m,wvdw::polindex::p,wvdw::polindex::p,wvdw::polindex::p>(gen);
    run_all<float,wvdw::polindex::m,wvdw::polindex::p,wvdw::polindex::p,wvdw::polindex::m>(gen);
    run_all<float,wvdw::polindex::m,wvdw::polindex::p,wvdw::polindex::m,wvdw::polindex::p>(gen);
    run_all<float,wvdw::polindex::m,wvdw::polindex::p,wvdw::polindex::m,wvdw::polindex::m>(gen);
    run_all<float,wvdw::polindex::m,wvdw::polindex::m,wvdw::polindex::p,wvdw::polindex::p>(gen);
    run_all<float,wvdw::polindex::m,wvdw::polindex::m,wvdw::polindex::p,wvdw::polindex::m>(gen);
    run_all<float,wvdw::polindex::m,wvdw::polindex::m,wvdw::polindex::m,wvdw::polindex::p>(gen);
    run_all<float,wvdw::polindex::m,wvdw::polindex::m,wvdw::polindex::m,wvdw::polindex::m>(gen);
    
    run_all<double,wvdw::polindex::p,wvdw::polindex::p,wvdw::polindex::p,wvdw::polindex::p>(gen);
    run_all<double,wvdw::polindex::p,wvdw::polindex::p,wvdw::polindex::p,wvdw::polindex::m>(gen);
    run_all<double,wvdw::polindex::p,wvdw::polindex::p,wvdw::polindex::m,wvdw::polindex::p>(gen);
    run_all<double,wvdw::polindex::p,wvdw::polindex::p,wvdw::polindex::m,wvdw::polindex::m>(gen);
    run_all<double,wvdw::polindex::p,wvdw::polindex::m,wvdw::polindex::p,wvdw::polindex::p>(gen);
    run_all<double,wvdw::polindex::p,wvdw::polindex::m,wvdw::polindex::p,wvdw::polindex::m>(gen);
    run_all<double,wvdw::polindex::p,wvdw::polindex::m,wvdw::polindex::m,wvdw::polindex::p>(gen);
    run_all<double,wvdw::polindex::p,wvdw::polindex::m,wvdw::polindex::m,wvdw::polindex::m>(gen);
    run_all<double,wvdw::polindex::m,wvdw::polindex::p,wvdw::polindex::p,wvdw::polindex::p>(gen);
    run_all<double,wvdw::polindex::m,wvdw::polindex::p,wvdw::polindex::p,wvdw::polindex::m>(gen);
    run_all<double,wvdw::polindex::m,wvdw::polindex::p,wvdw::polindex::m,wvdw::polindex::p>(gen);
    run_all<double,wvdw::polindex::m,wvdw::polindex::p,wvdw::polindex::m,wvdw::polindex::m>(gen);
    run_all<double,wvdw::polindex::m,wvdw::polindex::m,wvdw::polindex::p,wvdw::polindex::p>(gen);
    run_all<double,wvdw::polindex::m,wvdw::polindex::m,wvdw::polindex::p,wvdw::polindex::m>(gen);
    run_all<double,wvdw::polindex::m,wvdw::polindex::m,wvdw::polindex::m,wvdw::polindex::p>(gen);
    run_all<double,wvdw::polindex::m,wvdw::polindex::m,wvdw::polindex::m,wvdw::polindex::m>(gen);

    print_precision_table();
    
    std::cout << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}