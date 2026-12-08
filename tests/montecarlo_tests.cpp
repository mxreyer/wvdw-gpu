// twobody_tests.cpp

#include "test_harness.hpp"
#include "test_helpers.hpp"
#include <mcps/montecarlo.hpp>
#include <mcps/twobody.hpp>

//template <typename T>
//void test_() {
//    check_precision("", "", abs(),10);
//}

// results in T2, add in T1
template <typename T1, typename T2>
void test_add_onetwo() {
    auto res = mcps::mcres<T1>{T1(0),T1(0),0};
    for (int i = 0; i < 100; ++i) {
        add(res,T2(1));
        add(res,T2(2));
    }
    T1 exp_mean = T1(1.5);
    T1 exp_var = T1(2.5)-exp_mean*exp_mean;
    check_precision("sum 1+2", "mean", abs(meanw(res) - exp_mean),10);
    check_precision("sum 1+2", "var", abs(var(res)  - exp_var),10);
}

// results in T2, add in T1
template <typename T1, typename T2>
void test_merge_onetwo() {
    auto res = mcps::mcres<T1>{T1(0),T1(0),0};
    auto res2 = mcps::mcres<T1>{T1(0),T1(0),0};
    for (int i = 0; i < 50; ++i) {
        add(res,T2(1));
        add(res,T2(2));
        add(res2,T2(1));
        add(res2,T2(2));
    }
    merge(res,res2);
    T1 exp_mean = T1(1.5);
    T1 exp_var = T1(2.5)-exp_mean*exp_mean;
    check_precision("merge 1+2", "mean", abs(meanw(res) - exp_mean),10);
    check_precision("merge 1+2", "var", abs(var(res)  - exp_var),10);
}

template <typename T>
void test_mc_vol(T sqrts, T m1, T m2) {
    auto integrand = [](wvdw::momentum<T>, wvdw::momentum<T>,
                        wvdw::momentum<T>, wvdw::momentum<T>) {
        return T(1);
    };
    auto event_weight = mcps::mk_event_weight_function<T>(integrand, m1, m2, sqrts, 12345);
    // we only need one event, because all events have the same weight.
    // 100 evts test that the mc mean accumulates correctly.
    auto mcres = mcps::mcint<T>(event_weight, 100);
    double expected  = 1./M_PI/8./sqrts/sqrts*sqrt(mcps::kallenlbdfact(sqrts,m1,m2));
    check_precision("mc volume", "", T(abs(mcps::meanw(mcres) - expected)/expected), 10);
}

// run all tests
// because this takes gen by value, the RN generated for float and double
// are the same; we can compare the results of the two types one-two-one
template <typename T>
void run_all() {

    test_add_onetwo<double,T>();

    test_merge_onetwo<double,T>();

    test_mc_vol<float>(1000,123,394);
    test_mc_vol<double>(1000,123,394);

}

int main() {

    run_all<float>();
    run_all<double>();

    print_precision_table();
    
    std::cout << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}