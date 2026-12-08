// twobody_tests.cpp

#include "test_harness.hpp"
#include "test_helpers.hpp"
#include "special_cases.hpp"
#include <mcps/twobody.hpp>

//template <typename T>
//void test_() {
//    check_precision("", "", abs(),10);
//}

template <typename T>
void test_energy_cons(wvdw::momentum<T> p1mu, wvdw::momentum<T> p2mu, T sqrts) {
    check_precision("energy conservation", "", abs(p1mu.zero + p2mu.zero - sqrts)/sqrts,10);
}

template <typename T>
void test_onshell(wvdw::momentum<T>pmu, T m) {
    T denom = pmu.zero*pmu.zero;
    check_precision("onshell", "", abs(pmu*pmu - m*m)/denom,10);
}

// run all tests
// because this takes gen by value, the RN generated for float and double
// are the same; we can compare the results of the two types one-two-one
template <typename T>
void run_all(std::mt19937 gen) {

    for (int i = 0; i < 100; ++i) {

        // we want the same random objects for double and float
        // thus: prepare in double precision ...
        double sqrts_dbl  = 1.;
        double m1_dbl     = 1.*abs(wvdw::random_real<double>(gen)) * sqrts_dbl;
        double m2_dbl     = 1.*abs(wvdw::random_real<double>(gen)) * (sqrts_dbl-m1_dbl); // at m2_dbl=(sqrts_dbl-m1_dbl), p=0
        double phi_dbl    = abs(wvdw::random_real<double>(gen)) * 2.*M_PI;
        double cth_dbl    = wvdw::random_real<double>(gen);
        // then convert to the desired type (double/float)
        auto sqrts  = T(sqrts_dbl);
        auto m1     = T(m1_dbl);
        auto m2     = T(m2_dbl);
        auto phi    = T(phi_dbl);
        auto cth    = T(cth_dbl);
        // special cases
        set_special_test_psparam(i, sqrts, m1, m2, cth);

        // compute momenta and spinors
        wvdw::momentum<T> k1mu, k2mu, p1mu, p2mu;
        mcps::set_is_momenta<T>(k1mu, k2mu, sqrts);
        mcps::set_fs_momenta<T>(p1mu, p2mu, m1, m2, sqrts, phi, cth);

        test_energy_cons <T>(k1mu, k2mu, sqrts);
        test_energy_cons <T>(p1mu, p2mu, sqrts);
        
        test_onshell <T>(k1mu, T(0));
        test_onshell <T>(k2mu, T(0));
        test_onshell <T>(p1mu, m1);
        test_onshell <T>(p2mu, m2);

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