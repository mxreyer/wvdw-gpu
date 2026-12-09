// montecarlo_tests.cpp

#include "test_harness.hpp"
#include "test_helpers.hpp"
#include <mcps/montecarlo.hpp>
#include <mcps/twobody.hpp>

// results in T2, accumulate in T1
template <typename T1, typename T2>
void test_add_onetwo() {
    auto res = mcps::mcres<T1>{T1(0), T1(0), 0};
    for (int i = 0; i < 100; ++i) {
        add(res, T2(1));
        add(res, T2(2));
    }
    T1 exp_mean = T1(1.5);
    T1 exp_var = T1(2.5) - exp_mean*exp_mean;
    check_precision("sum 1+2", "mean", abs(meanw(res) - exp_mean), 10);
    check_precision("sum 1+2", "var", abs(var(res)  - exp_var), 10);
}

// results in T2, accumulate in T1
template <typename T1, typename T2>
void test_merge_onetwo() {
    auto res = mcps::mcres<T1>{T1(0), T1(0), 0};
    auto res2 = mcps::mcres<T1>{T1(0), T1(0), 0};
    for (int i = 0; i < 50; ++i) {
        add(res, T2(1));
        add(res, T2(2));
        add(res2, T2(1));
        add(res2, T2(2));
    }
    merge(res, res2);
    T1 exp_mean = T1(1.5);
    T1 exp_var = T1(2.5) - exp_mean*exp_mean;
    check_precision("merge 1+2", "mean", abs(meanw(res) - exp_mean), 10);
    check_precision("merge 1+2", "var", abs(var(res)  - exp_var), 10);
}

template <typename T>
void test_philox_purity(unsigned long long seed) {
    const int ntest(1000);
    bool ok(true);
    T u1[ntest][5], u2[ntest][5];
    // go forward through the indices
    for (int n=0; n<ntest; n++) {
        mcps::uniform_random_vars(u1[n], seed, n);
    }
    // go backward through the indices
    for (int n=0; n<ntest; n++) {
        mcps::uniform_random_vars(u2[ntest-n-1], seed, ntest-n-1);
    }
    // compare
    for (int n=0; n<ntest; n++) {
        for (int i=0; i<5; i++) {
            if (u1[n][i] != u2[n][i]) {ok = false;}
        }
    }
    check_true<T>("philox purity", "", ok); // must hold exactly
}

void test_philox_flt_v_dbl(unsigned long long seed) {
    const int ntest(1000);
    bool ok(true);
    float u_flt[5];
    double u_dbl[5];
    for (int n=0; n<ntest; n++) {
        mcps::uniform_random_vars(u_flt , seed, n);
        mcps::uniform_random_vars(u_dbl , seed, n);
        for (int i=0; i<5; i++) {
            if (u_flt[i] != float(u_dbl[i])) {ok = false;}
        }
    }
    check_true<float>("philox float vs double", "", ok); // must hold exactly
}

template <typename T>
void test_philox_range(unsigned long long seed) {
    const int ntest(100000);
    T umin(1), umax(0);
    T u[5];
    for (int n=0; n<ntest; n++) {
        mcps::uniform_random_vars(u, seed, n);
        for (int i=0; i<5; i++) {
            umin = std::min(umin, u[i]);
            umax = std::max(umax, u[i]);
        }
    }
    bool ok(true);
    if constexpr (std::is_same_v<T, float>) {
        ok = (umin > T(0) && umax <= T(1));
    } else {
        ok = (umin > T(0) && umax < T(1));
    }
    check_true<T>("philox range", "", ok);
}

template <typename T>
void test_mc_vol(T sqrts, T m1, T m2) {
    auto integrand = [](wvdw::momentum<T>, wvdw::momentum<T>,
                        wvdw::momentum<T>, wvdw::momentum<T>) {
        return T(1);
    };
    mcps::event_weight ew{integrand, sqrts, m1, m2, 12345};
    // we only need one event, because all events have the same weight.
    // 100 evts test that the mc mean accumulates correctly.
    auto mcres = mcps::mcint(ew, 100);
    double expected  = 1./M_PI/8./sqrts/sqrts*sqrt(mcps::kallenlbdfact(sqrts, m1, m2));
    // this is not check_stat_pull because the mc error is zero
    check_precision("mc volume", "", T(abs(mcps::meanw(mcres) - expected)/expected), 10);
}

// run all tests
template <typename T>
void run_all() {

    test_add_onetwo<double, T>();

    test_merge_onetwo<double, T>();

    test_philox_purity<T>(1234);

    test_philox_range<T>(1234);

    test_mc_vol<T>(1000, 123, 394);

}

int main() {

    run_all<float>();
    run_all<double>();

    test_philox_flt_v_dbl(1234);

    print_precision_table();
    //print_stat_pull_table();
    print_bool_table();

    std::cout << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
