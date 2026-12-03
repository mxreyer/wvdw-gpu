// momentum_tests.cpp

#include "tests_common.cpp"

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
void test_momentum_commutes(wvdw::momentum<T> k, wvdw::momentum<T> p) {
    check("momentum commutes", abs(k*p - p*k),10);
}

template <typename T>
void test_momentum_associative(T a, wvdw::momentum<T> k, wvdw::momentum<T> p) {
    check("momentum associative left 1", abs(a*(k*p) - k*(a*p)),10);
    check("momentum associative left 2", abs(a*(k*p) - (a*k)*p),10);
    check("momentum associative right 1", abs((k*p)*a - (k*a)*p),10);
    check("momentum associative right 2", abs((k*p)*a - k*(p*a)),10);
}

template <typename T>
void test_momentum_div(T a, wvdw::momentum<T> k) {
    auto res = (a*k)/a;
    check("momentum div 0", abs(res.zero-k.zero),10);
    check("momentum div 1", abs(res.one-k.one),10);
    check("momentum div 2", abs(res.two-k.two),10);
    check("momentum div 3", abs(res.three-k.three),10);
}

template <typename T>
void test_spatnorm2() {
    using std::sqrt;
    auto k = wvdw::momentum<T>{T(1),T(2),T(3),T(4)};
    check("spatnorm2", abs(spatnorm2(k)-T(29)),10);
}

template <typename T>
void test_lightlike(wvdw::momentum<T> k) {
    k.zero = spatnorm(k) ;
    check("lightlike", abs(k*k),10);
}

template <typename T>
void test_mass(T m_in, wvdw::momentum<T> k) {
    using std::sqrt;
    T m = m_in+0.1; // make sure m2 is not tiny
    k.zero = sqrt(m*m + spatnorm2(k)) ;
    check("mass", abs(mass(k) - m),10);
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
void test_momtens_contract(wvdw::momentum<T> k, wvdw::momentum<T> p) {
    auto kmat = vec2tensor2(k);
    auto pmat = raise_first(raise_second(vec2tensor2(p)));
    auto exp = wvdw::complex<T>{T(2)*k*p,T(0)};
    auto res = contract(kmat,pmat);
    check("momtens contract", abs(exp - res),10);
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
void test_momtens_contract_first_random(wvdw::momentum<T> k) {
    auto kmat = vec2tensor2(k);
    auto exp = (k*k) * wvdw::tensor2<T,wvdw::index::l,wvdw::index::u>{{T(1),T(0)},{T(0),T(0)},{T(0),T(0)},{T(1),T(0)}};
    auto res = contract_first(kmat,raise_first(raise_second(kmat)));
    check("momtens contract first random oneone",abs(res.oneone-exp.oneone),10);
    check("momtens contract first random twoone",abs(res.twoone-exp.twoone),10);
    check("momtens contract first random onetwo",abs(res.onetwo-exp.onetwo),10);
    check("momtens contract first random twotwo",abs(res.twotwo-exp.twotwo),10);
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
void test_momtens_contract_second_random(wvdw::momentum<T> k) {
    auto kmat = vec2tensor2(k);
    auto exp = (k*k) * wvdw::tensor2<T,wvdw::index::ld,wvdw::index::ud>{{T(1),T(0)},{T(0),T(0)},{T(0),T(0)},{T(1),T(0)}};
    auto res = contract_second(kmat,raise_first(raise_second(kmat)));
    check("momtens contract second random oneone",abs(res.oneone-exp.oneone),10);
    check("momtens contract second random twoone",abs(res.twoone-exp.twoone),10);
    check("momtens contract second random onetwo",abs(res.onetwo-exp.onetwo),10);
    check("momtens contract second random twotwo",abs(res.twotwo-exp.twotwo),10);
}

template <typename T>
void test_momtens_eigensystem(wvdw::momentum<T> k, T m) {
    using std::sqrt;
    using std::abs;
    auto kmat = vec2tensor2(k);
    auto keig = vec2eigen(k,m);
    auto res = keig.lbd1*outer(conj(keig.n1),keig.n1) + keig.lbd2*outer(conj(keig.n2),keig.n2);
    auto keigkap = vec2eigenkap(k,m);
    auto reskap = outer(conj(keigkap.kap1),keigkap.kap1) + outer(conj(keigkap.kap2),keigkap.kap2);
    // check decomposition of tensor, n version
    check("momtens eigensystem n oneone",abs(res.oneone-kmat.oneone),10);
    check("momtens eigensystem n twoone",abs(res.twoone-kmat.twoone),10);
    check("momtens eigensystem n onetwo",abs(res.onetwo-kmat.onetwo),10);
    check("momtens eigensystem n twotwo",abs(res.twotwo-kmat.twotwo),10);
    // n1 n2 checks
    check("momtens eigensystem n n2*n1",abs(keig.n2*keig.n1-wvdw::complex<T>{T(1),T(0)}),10);
    // lbd1 lbd2 checks
    check("momtens eigensystem n lbd1*lbd2",abs(keig.lbd1*keig.lbd2-k*k),10);
    // check decomposition of tensor, kappa version
    check("momtens eigensystem kap oneone",abs(reskap.oneone-kmat.oneone),10);
    check("momtens eigensystem kap twoone",abs(reskap.twoone-kmat.twoone),10);
    check("momtens eigensystem kap onetwo",abs(reskap.onetwo-kmat.onetwo),10);
    check("momtens eigensystem kap twotwo",abs(reskap.twotwo-kmat.twotwo),10);
    // kap1 kap2 checks
    check("momtens eigensystem kap  kap2*kap1",
        abs(keigkap.kap2*keigkap.kap1-wvdw::complex<T>{m,T(0)}),10);
}

// run all tests
template <typename T>
void run_all(std::mt19937& gen) {
    
    test_unit_products<T>();

    test_spatnorm2<T>();

    test_momtens<T>();

    test_momtens_contract_first<float>();
    
    test_momtens_contract_second<float>();

    for (int i = 0; i < 100; ++i) {

        auto a = wvdw::random_real<T>(gen);
        auto m = abs(wvdw::random_real<T>(gen));
        auto k = wvdw::random_momentum<T>(gen);
        k.zero=sqrt(spatnorm2(k)+m*m);
        auto p = wvdw::random_momentum<T>(gen);
        set_special_test_mom(i, k, m);
        set_special_test_mom_massless(i, k, m);

        test_momentum_commutes<T>(k,p);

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

    std::cout << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}