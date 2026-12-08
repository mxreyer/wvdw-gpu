// tensor_tests.cpp

#include "test_harness.hpp"
#include "test_helpers.hpp"

template <typename T, wvdw::index I, wvdw::index J>
void test_dotdot(wvdw::tensor<T, I, J> k) {
    auto res = conj(conj(k));
    check_precision("dotdot", "cpt oneone", abs(res.oneone - k.oneone), 10);
    check_precision("dotdot", "cpt twoone", abs(res.twoone - k.twoone), 10);
    check_precision("dotdot", "cpt onetwo", abs(res.onetwo - k.onetwo), 10);
    check_precision("dotdot", "cpt twotwo", abs(res.twotwo - k.twotwo), 10);
}

template <typename T, wvdw::index I, wvdw::index J>
void test_lowerraise_first(wvdw::tensor<T, I, J> k) {
    static_assert(I == wvdw::index::l || I == wvdw::index::ld, "test_lowerraise_first needs a lower index");
    auto res = lower_first(raise_first(k));
    check_precision("lowerraise first", "cpt oneone", abs(res.oneone - k.oneone), 10);
    check_precision("lowerraise first", "cpt twoone", abs(res.twoone - k.twoone), 10);
    check_precision("lowerraise first", "cpt onetwo", abs(res.onetwo - k.onetwo), 10);
    check_precision("lowerraise first", "cpt twotwo", abs(res.twotwo - k.twotwo), 10);
}

template <typename T, wvdw::index I, wvdw::index J>
void test_raiselower_first(wvdw::tensor<T, I, J> k) {
    static_assert(I == wvdw::index::u || I == wvdw::index::ud, "test_raiselower_first needs an upper index");
    auto res = raise_first(lower_first(k));
    check_precision("raiselower first", "cpt oneone", abs(res.oneone - k.oneone), 10);
    check_precision("raiselower first", "cpt twoone", abs(res.twoone - k.twoone), 10);
    check_precision("raiselower first", "cpt onetwo", abs(res.onetwo - k.onetwo), 10);
    check_precision("raiselower first", "cpt twotwo", abs(res.twotwo - k.twotwo), 10);
}

template <typename T, wvdw::index I, wvdw::index J>
void test_lowerraise_second(wvdw::tensor<T, I, J> k) {
    static_assert(J == wvdw::index::l || J == wvdw::index::ld, "test_lowerraise_second needs a lower index");
    auto res = lower_second(raise_second(k));
    check_precision("lowerraise second", "cpt oneone", abs(res.oneone - k.oneone), 10);
    check_precision("lowerraise second", "cpt twoone", abs(res.twoone - k.twoone), 10);
    check_precision("lowerraise second", "cpt onetwo", abs(res.onetwo - k.onetwo), 10);
    check_precision("lowerraise second", "cpt twotwo", abs(res.twotwo - k.twotwo), 10);
}

template <typename T, wvdw::index I, wvdw::index J>
void test_raiselower_second(wvdw::tensor<T, I, J> k) {
    static_assert(J == wvdw::index::u || J == wvdw::index::ud, "test_raiselower_second needs an upper index");
    auto res = raise_second(lower_second(k));
    check_precision("raiselower second", "cpt oneone", abs(res.oneone - k.oneone), 10);
    check_precision("raiselower second", "cpt twoone", abs(res.twoone - k.twoone), 10);
    check_precision("raiselower second", "cpt onetwo", abs(res.onetwo - k.onetwo), 10);
    check_precision("raiselower second", "cpt twotwo", abs(res.twotwo - k.twotwo), 10);
}

template <typename T, wvdw::index I, wvdw::index J>
void test_raiselower_all(wvdw::tensor<T, I, J> k) {
    static_assert(
        (I == wvdw::index::u || I == wvdw::index::ud) && (J == wvdw::index::u || J == wvdw::index::ud),
        "test_raiselower_all needs upper indices");
    auto res = raise_second(raise_first(lower_second(lower_first(k))));
    check_precision("raiselower all", "cpt oneone", abs(res.oneone - k.oneone), 10);
    check_precision("raiselower all", "cpt twoone", abs(res.twoone - k.twoone), 10);
    check_precision("raiselower all", "cpt onetwo", abs(res.onetwo - k.onetwo), 10);
    check_precision("raiselower all", "cpt twotwo", abs(res.twotwo - k.twotwo), 10);
}

// run all tests
// because this takes gen by value, the RN generated for float and double
// are the same; we can compare the results of the two types one-to-one
template <typename T, wvdw::index I, wvdw::index J>
void run_all(std::mt19937 gen) {

    for (int i = 0; i < 100; ++i) {

        // we want the same random objects for double and float
        // thus: prepare in double precision ...
        auto k_dbl = wvdw::random_tensor<double, I, J>(gen);
        // then convert to the desired type (double/float)
        auto k = wvdw::from_dbl_to_type<T>(k_dbl);

        test_dotdot<T, I, J>(k);

        // tests that need a lower first index
        if constexpr (I == wvdw::index::l || I == wvdw::index::ld) {
            test_lowerraise_first<T, I, J>(k);
        }

        // tests that need an upper first index
        if constexpr (I == wvdw::index::u || I == wvdw::index::ud) {
            test_raiselower_first<T, I, J>(k);
        }

        // tests that need a lower second index
        if constexpr (J == wvdw::index::l || J == wvdw::index::ld) {
            test_lowerraise_second<T, I, J>(k);
        }

        // tests that need an upper second index
        if constexpr (J == wvdw::index::u || J == wvdw::index::ud) {
            test_raiselower_second<T, I, J>(k);
        }

        // tests that need all upper indices
        if constexpr ((I == wvdw::index::u || I == wvdw::index::ud) && (J == wvdw::index::u || J == wvdw::index::ud)) {
            test_raiselower_all<T, I, J>(k);
        }

    }
}

int main() {

    std::mt19937 gen(12345);

    run_all<float, wvdw::index::l , wvdw::index::l >(gen);
    run_all<float, wvdw::index::l , wvdw::index::ld>(gen);
    run_all<float, wvdw::index::l , wvdw::index::u >(gen);
    run_all<float, wvdw::index::l , wvdw::index::ud>(gen);
    run_all<float, wvdw::index::ld, wvdw::index::l >(gen);
    run_all<float, wvdw::index::ld, wvdw::index::ld>(gen);
    run_all<float, wvdw::index::ld, wvdw::index::u >(gen);
    run_all<float, wvdw::index::ld, wvdw::index::ud>(gen);
    run_all<float, wvdw::index::u , wvdw::index::l >(gen);
    run_all<float, wvdw::index::u , wvdw::index::ld>(gen);
    run_all<float, wvdw::index::u , wvdw::index::u >(gen);
    run_all<float, wvdw::index::u , wvdw::index::ud>(gen);
    run_all<float, wvdw::index::ud, wvdw::index::l >(gen);
    run_all<float, wvdw::index::ud, wvdw::index::ld>(gen);
    run_all<float, wvdw::index::ud, wvdw::index::u >(gen);
    run_all<float, wvdw::index::ud, wvdw::index::ud>(gen);

    run_all<double, wvdw::index::l , wvdw::index::l >(gen);
    run_all<double, wvdw::index::l , wvdw::index::ld>(gen);
    run_all<double, wvdw::index::l , wvdw::index::u >(gen);
    run_all<double, wvdw::index::l , wvdw::index::ud>(gen);
    run_all<double, wvdw::index::ld, wvdw::index::l >(gen);
    run_all<double, wvdw::index::ld, wvdw::index::ld>(gen);
    run_all<double, wvdw::index::ld, wvdw::index::u >(gen);
    run_all<double, wvdw::index::ld, wvdw::index::ud>(gen);
    run_all<double, wvdw::index::u , wvdw::index::l >(gen);
    run_all<double, wvdw::index::u , wvdw::index::ld>(gen);
    run_all<double, wvdw::index::u , wvdw::index::u >(gen);
    run_all<double, wvdw::index::u , wvdw::index::ud>(gen);
    run_all<double, wvdw::index::ud, wvdw::index::l >(gen);
    run_all<double, wvdw::index::ud, wvdw::index::ld>(gen);
    run_all<double, wvdw::index::ud, wvdw::index::u >(gen);
    run_all<double, wvdw::index::ud, wvdw::index::ud>(gen);

    print_precision_table();

    std::cout << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
