// momentum_tests.cpp

#include "test_harness.hpp"
#include "test_helpers.hpp"
#include "special_cases.hpp"

template <typename T>
void test_unit_products() {
    auto e0 = wvdw::momentum<T>{T(1), T(0), T(0), T(0)};
    auto e1 = wvdw::momentum<T>{T(0), T(1), T(0), T(0)};
    auto e2 = wvdw::momentum<T>{T(0), T(0), T(1), T(0)};
    auto e3 = wvdw::momentum<T>{T(0), T(0), T(0), T(1)};
    check_precision("unit vector product", "e0e0", abs((e0*e0) - 1), 10);
    check_precision("unit vector product", "e1e1", abs((e1*e1) + 1), 10);
    check_precision("unit vector product", "e2e2", abs((e2*e2) + 1), 10);
    check_precision("unit vector product", "e3e3", abs((e3*e3) + 1), 10);
    check_precision("unit vector product", "e0e1", abs(e0*e1), 10);
    check_precision("unit vector product", "e1e3", abs(e1*e3), 10);
}

template <typename T>
void test_momentum_commutes(wvdw::momentum<T> k, wvdw::momentum<T> p) {
    check_precision("momentum commutes", "", abs((k*p) - (p*k)), 10);
}

template <typename T>
void test_momentum_associative(T a, wvdw::momentum<T> k, wvdw::momentum<T> p) {
    check_precision("momentum associative", "left v1", abs(a*(k*p) - (k*(a*p))), 10);
    check_precision("momentum associative", "left v2", abs(a*(k*p) - ((a*k)*p)), 10);
    check_precision("momentum associative", "right v1", abs((k*p)*a - ((k*a)*p)), 10);
    check_precision("momentum associative", "right v2", abs((k*p)*a - (k*(p*a))), 10);
}

template <typename T>
void test_momentum_div(T a, wvdw::momentum<T> k) {
    auto res = (a*k)/a;
    check_precision("momentum div", "cpt 0", abs(res.zero - k.zero), 10);
    check_precision("momentum div", "cpt 1", abs(res.one - k.one), 10);
    check_precision("momentum div", "cpt 2", abs(res.two - k.two), 10);
    check_precision("momentum div", "cpt 3", abs(res.three - k.three), 10);
}

template <typename T>
void test_spatnorm2() {
    using std::sqrt;
    auto k = wvdw::momentum<T>{T(1), T(2), T(3), T(4)};
    check_precision("spatnorm2", "", abs(spatnorm2(k) - T(29)), 10);
}

template <typename T>
void test_lightlike(wvdw::momentum<T> k) {
    k.zero = spatnorm(k);
    check_precision("lightlike", "", abs(k*k), 10);
}

template <typename T>
void test_mass(T m_in, wvdw::momentum<T> k) {
    using std::sqrt;
    T m = m_in + 0.1; // make sure m2 is not tiny
    k.zero = sqrt(m*m + spatnorm2(k));
    check_precision("mass", "", abs(mass(k) - m), 10);
}

template <typename T>
void test_momtens() {
    auto k = wvdw::momentum<T>{T(7), T(1), T(2), T(3)};
    // lowering indices
    auto reslow = vec2tensor(k);
    auto explow = wvdw::tensor<T, wvdw::index::ld, wvdw::index::l>{
        {T(10), T(0)}, {T(1), -T(2)}, {T(1), T(2)}, {T(4), T(0)}
    };
    check_precision("momtens lower", "cpt oneone", abs(reslow.oneone - explow.oneone), 10);
    check_precision("momtens lower", "cpt twoone", abs(reslow.twoone - explow.twoone), 10);
    check_precision("momtens lower", "cpt onetwo", abs(reslow.onetwo - explow.onetwo), 10);
    check_precision("momtens lower", "cpt twotwo", abs(reslow.twotwo - explow.twotwo), 10);
    // raising indices
    auto resup = raise_second(raise_first(reslow));
    auto expup = wvdw::tensor<T, wvdw::index::ud, wvdw::index::u>{
        {T(4), T(0)}, {-T(1), -T(2)}, {-T(1), T(2)}, {T(10), T(0)}
    };
    check_precision("momtens upper", "cpt oneone", abs(resup.oneone - expup.oneone), 10);
    check_precision("momtens upper", "cpt twoone", abs(resup.twoone - expup.twoone), 10);
    check_precision("momtens upper", "cpt onetwo", abs(resup.onetwo - expup.onetwo), 10);
    check_precision("momtens upper", "cpt twotwo", abs(resup.twotwo - expup.twotwo), 10);
    // contraction of first components
    auto resfirst = contract_first(reslow, resup);
    auto expfirst = wvdw::tensor<T, wvdw::index::l, wvdw::index::u>{
        {T(35), T(0)}, {T(0), T(0)}, {T(0), T(0)}, {T(35), T(0)}
    };
    check_precision("momtens contract first", "same, cpt oneone", abs(resfirst.oneone - expfirst.oneone), 10);
    check_precision("momtens contract first", "same, cpt twoone", abs(resfirst.twoone - expfirst.twoone), 10);
    check_precision("momtens contract first", "same, cpt onetwo", abs(resfirst.onetwo - expfirst.onetwo), 10);
    check_precision("momtens contract first", "same, cpt twotwo", abs(resfirst.twotwo - expfirst.twotwo), 10);
    // contraction of second components
    auto ressecond = contract_second(reslow, resup);
    auto expsecond = wvdw::tensor<T, wvdw::index::ld, wvdw::index::ud>{
        {T(35), T(0)}, {T(0), T(0)}, {T(0), T(0)}, {T(35), T(0)}
    };
    check_precision("momtens contract second", "same, cpt oneone", abs(ressecond.oneone - expsecond.oneone), 10);
    check_precision("momtens contract second", "same, cpt twoone", abs(ressecond.twoone - expsecond.twoone), 10);
    check_precision("momtens contract second", "same, cpt onetwo", abs(ressecond.onetwo - expsecond.onetwo), 10);
    check_precision("momtens contract second", "same, cpt twotwo", abs(ressecond.twotwo - expsecond.twotwo), 10);
    // full contract
    auto rescontract = contract(reslow, resup);
    auto expcontract = wvdw::complex<T>{T(70), 0};
    check_precision("momtens contract full", "", abs(rescontract - expcontract), 10);
}

template <typename T>
void test_momtens_contract(wvdw::momentum<T> k, wvdw::momentum<T> p) {
    auto kmat = vec2tensor(k);
    auto pmat = raise_first(raise_second(vec2tensor(p)));
    auto exp = wvdw::complex<T>{T(2)*(k*p), T(0)};
    auto res = contract(kmat, pmat);
    check_precision("momtens contract", "", abs(exp - res), 10);
}

template <typename T>
void test_momtens_contract_first() {
    auto k = wvdw::momentum<T>{T(1), T(0), T(0), T(0)};
    auto p = wvdw::momentum<T>{T(0), T(0), T(1), T(0)};
    auto kmat = vec2tensor(k);
    auto pmat = raise_first(raise_second(vec2tensor(p)));
    auto res = contract_first(kmat, pmat);
    auto exp = wvdw::tensor<T, wvdw::index::l, wvdw::index::u>{
        {T(0), T(0)}, {T(0), -T(1)}, {T(0), T(1)}, {T(0), T(0)}
    };
    check_precision("momtens contract first", "cpt oneone", abs(res.oneone - exp.oneone), 10);
    check_precision("momtens contract first", "cpt twoone", abs(res.twoone - exp.twoone), 10);
    check_precision("momtens contract first", "cpt onetwo", abs(res.onetwo - exp.onetwo), 10);
    check_precision("momtens contract first", "cpt twotwo", abs(res.twotwo - exp.twotwo), 10);
}

template <typename T>
void test_momtens_contract_first_random(wvdw::momentum<T> k) {
    auto kmat = vec2tensor(k);
    auto exp = (k*k)*wvdw::tensor<T, wvdw::index::l, wvdw::index::u>{{T(1), T(0)}, {T(0), T(0)}, {T(0), T(0)}, {T(1), T(0)}};
    auto res = contract_first(kmat, raise_first(raise_second(kmat)));
    check_precision("momtens contract first", "random, cpt oneone", abs(res.oneone - exp.oneone), 10);
    check_precision("momtens contract first", "random, cpt twoone", abs(res.twoone - exp.twoone), 10);
    check_precision("momtens contract first", "random, cpt onetwo", abs(res.onetwo - exp.onetwo), 10);
    check_precision("momtens contract first", "random, cpt twotwo", abs(res.twotwo - exp.twotwo), 10);
}

template <typename T>
void test_momtens_contract_second() {
    auto k = wvdw::momentum<T>{T(1), T(0), T(0), T(0)};
    auto p = wvdw::momentum<T>{T(0), T(0), T(1), T(0)};
    auto kmat = vec2tensor(k);
    auto pmat = raise_first(raise_second(vec2tensor(p)));
    auto res = contract_second(kmat, pmat);
    auto exp = wvdw::tensor<T, wvdw::index::ld, wvdw::index::ud>{
        {T(0), T(0)}, {T(0), T(1)}, {T(0), -T(1)}, {T(0), T(0)}
    };
    check_precision("momtens contract second", "cpt oneone", abs(res.oneone - exp.oneone), 10);
    check_precision("momtens contract second", "cpt twoone", abs(res.twoone - exp.twoone), 10);
    check_precision("momtens contract second", "cpt onetwo", abs(res.onetwo - exp.onetwo), 10);
    check_precision("momtens contract second", "cpt twotwo", abs(res.twotwo - exp.twotwo), 10);
}

template <typename T>
void test_momtens_contract_second_random(wvdw::momentum<T> k) {
    auto kmat = vec2tensor(k);
    auto exp = (k*k)*wvdw::tensor<T, wvdw::index::ld, wvdw::index::ud>{{T(1), T(0)}, {T(0), T(0)}, {T(0), T(0)}, {T(1), T(0)}};
    auto res = contract_second(kmat, raise_first(raise_second(kmat)));
    check_precision("momtens contract second", "random, cpt oneone", abs(res.oneone - exp.oneone), 10);
    check_precision("momtens contract second", "random, cpt twoone", abs(res.twoone - exp.twoone), 10);
    check_precision("momtens contract second", "random, cpt onetwo", abs(res.onetwo - exp.onetwo), 10);
    check_precision("momtens contract second", "random, cpt twotwo", abs(res.twotwo - exp.twotwo), 10);
}

template <typename T>
void test_momtens_eigensystem(wvdw::momentum<T> k, T m) {
    using std::sqrt;
    using std::abs;
    auto kmat = vec2tensor(k);
    auto keig = vec2eigen(k, m);
    auto res = keig.lbd1*outer(conj(keig.n1), keig.n1) + keig.lbd2*outer(conj(keig.n2), keig.n2);
    auto keigkap = vec2eigenkap(k, m);
    auto reskap = outer(conj(keigkap.kap1), keigkap.kap1) + outer(conj(keigkap.kap2), keigkap.kap2);
    // check_precision decomposition of tensor, n version
    check_precision("momtens eigensystem", "n, cpt oneone", abs(res.oneone - kmat.oneone), 10);
    check_precision("momtens eigensystem", "n, cpt twoone", abs(res.twoone - kmat.twoone), 10);
    check_precision("momtens eigensystem", "n, cpt onetwo", abs(res.onetwo - kmat.onetwo), 10);
    check_precision("momtens eigensystem", "n, cpt twotwo", abs(res.twotwo - kmat.twotwo), 10);
    // n1 n2 check_precisions
    check_precision("momtens eigensystem", "n, n2*n1", abs((keig.n2*keig.n1) - wvdw::complex<T>{T(1), T(0)}), 10);
    // lbd1 lbd2 check_precisions
    check_precision("momtens eigensystem", "n, lbd1*lbd2", abs(keig.lbd1*keig.lbd2 - (k*k)), 10);
    // check_precision decomposition of tensor, kappa version
    check_precision("momtens eigensystem", "kap, cpt oneone", abs(reskap.oneone - kmat.oneone), 10);
    check_precision("momtens eigensystem", "kap, cpt twoone", abs(reskap.twoone - kmat.twoone), 10);
    check_precision("momtens eigensystem", "kap, cpt onetwo", abs(reskap.onetwo - kmat.onetwo), 10);
    check_precision("momtens eigensystem", "kap, cpt twotwo", abs(reskap.twotwo - kmat.twotwo), 10);
    // kap1 kap2 check_precisions
    check_precision("momtens eigensystem", "kap, kap2*kap1",
        abs((keigkap.kap2*keigkap.kap1) - wvdw::complex<T>{m, T(0)}), 10);
}

// run all tests
// because this takes gen by value, the RN generated for float and double
// are the same; we can compare the results of the two types one-to-one
template <typename T>
void run_all(std::mt19937 gen) {

    test_unit_products<T>();

    test_spatnorm2<T>();

    test_momtens<T>();

    test_momtens_contract_first<T>();

    test_momtens_contract_second<T>();

    for (int i = 0; i < 100; ++i) {

        // we want the same random objects for double and float
        // thus: prepare in double precision ...
        auto a_dbl = wvdw::random_real<double>(gen);
        auto m_dbl = abs(wvdw::random_real<double>(gen));
        auto k_dbl = wvdw::random_momentum<double>(gen);
        auto p_dbl = wvdw::random_momentum<double>(gen);
        k_dbl.zero = sqrt(spatnorm2(k_dbl) + m_dbl*m_dbl);
        // then convert to the desired type (double/float)
        T a = T(a_dbl);
        T m = T(m_dbl);
        auto k = wvdw::from_dbl_to_type<T>(k_dbl);
        auto p = wvdw::from_dbl_to_type<T>(p_dbl);
        // define special cases
        set_special_test_mom(i, k, m);
        set_special_test_mom_massless(i, k, m);

        test_momentum_commutes<T>(k, p);

        test_momentum_associative<T>(a, k, p);

        test_momentum_div<T>(a, k);

        test_lightlike<T>(k);

        test_mass<T>(m, k);

        test_momtens_contract<T>(k, p);

        test_momtens_contract_first_random<T>(k);

        test_momtens_contract_second_random<T>(k);

        test_momtens_eigensystem<T>(k, m);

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
