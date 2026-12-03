// tensor2_tests.cpp

#include "tests_common.cpp"

template <typename T, wvdw::index I, wvdw::index J>
void test_dotdot(wvdw::tensor2<T,I,J> k) {
    auto res = conj(conj(k));
    check("dotdot oneone",abs(res.oneone-k.oneone),10);
    check("dotdot twoone",abs(res.twoone-k.twoone),10);
    check("dotdot onetwo",abs(res.onetwo-k.onetwo),10);
    check("dotdot twotwo",abs(res.twotwo-k.twotwo),10);
}

template <typename T, wvdw::index I, wvdw::index J>
void test_lowerraise_first(wvdw::tensor2<T,I,J> k) {
    static_assert(I == wvdw::index::l || I == wvdw::index::ld, "test_lowerraise_first needs a lower index");
    auto res = lower_first(raise_first(k));
    check("lowerraise first oneone",abs(res.oneone-k.oneone),10);
    check("lowerraise first twoone",abs(res.twoone-k.twoone),10);
    check("lowerraise first onetwo",abs(res.onetwo-k.onetwo),10);
    check("lowerraise first twotwo",abs(res.twotwo-k.twotwo),10);
}

template <typename T, wvdw::index I, wvdw::index J>
void test_raiselower_first(wvdw::tensor2<T,I,J> k) {
    static_assert(I == wvdw::index::u || I == wvdw::index::ud, "test_raiselower_first needs an upper index");
    auto res = raise_first(lower_first(k));
    check("raiselower first oneone",abs(res.oneone-k.oneone),10);
    check("raiselower first twoone",abs(res.twoone-k.twoone),10);
    check("raiselower first onetwo",abs(res.onetwo-k.onetwo),10);
    check("raiselower first twotwo",abs(res.twotwo-k.twotwo),10);
}

template <typename T, wvdw::index I, wvdw::index J>
void test_lowerraise_second(wvdw::tensor2<T,I,J> k) {
    static_assert(J == wvdw::index::l || J == wvdw::index::ld, "test_lowerraise_second needs a lower index");
    auto res = lower_second(raise_second(k));
    check("lowerraise second oneone",abs(res.oneone-k.oneone),10);
    check("lowerraise second twoone",abs(res.twoone-k.twoone),10);
    check("lowerraise second onetwo",abs(res.onetwo-k.onetwo),10);
    check("lowerraise second twotwo",abs(res.twotwo-k.twotwo),10);
}

template <typename T, wvdw::index I, wvdw::index J>
void test_raiselower_second(wvdw::tensor2<T,I,J> k) {
    static_assert(J == wvdw::index::u || J == wvdw::index::ud, "test_raiselower_second needs an upper index");
    auto res = raise_second(lower_second(k));
    check("raiselower second oneone",abs(res.oneone-k.oneone),10);
    check("raiselower second twoone",abs(res.twoone-k.twoone),10);
    check("raiselower second onetwo",abs(res.onetwo-k.onetwo),10);
    check("raiselower second twotwo",abs(res.twotwo-k.twotwo),10);
}

template <typename T, wvdw::index I, wvdw::index J>
void test_raiselower_all(wvdw::tensor2<T,I,J> k) {
    static_assert(
        (I == wvdw::index::u || I == wvdw::index::ud) && (J == wvdw::index::u || J == wvdw::index::ud),
        "test_raiselower_all needs upper indices");
    auto res = raise_second(raise_first(lower_second(lower_first(k))));
    check("raiselower second oneone",abs(res.oneone-k.oneone),10);
    check("raiselower second twoone",abs(res.twoone-k.twoone),10);
    check("raiselower second onetwo",abs(res.onetwo-k.onetwo),10);
    check("raiselower second twotwo",abs(res.twotwo-k.twotwo),10);
}

// run all tests
template <typename T, wvdw::index I, wvdw::index J>
void run_all(std::mt19937& gen) {

    for (int i = 0; i < 100; ++i) {

        auto k = wvdw::random_tensor2<T,I,J>(gen);
        
        test_dotdot<T,I,J>(k);

        // tests that need a lower first index
        if constexpr (I==wvdw::index::l || I==wvdw::index::ld) {
            test_lowerraise_first<T,I,J>(k);
        }

        // tests that need a upper first index
        if constexpr (I==wvdw::index::u || I==wvdw::index::ud) {
            test_raiselower_first<T,I,J>(k);
        }

        // tests that need a lower second index
        if constexpr (J==wvdw::index::l || J==wvdw::index::ld) {
            test_lowerraise_second<T,I,J>(k);
        }

        // tests that need a upper second index
        if constexpr (J==wvdw::index::u || J==wvdw::index::ud) {
            test_raiselower_second<T,I,J>(k);
        }

        // tests that need all upper indices
        if constexpr ((I==wvdw::index::u || I==wvdw::index::ud) && (J==wvdw::index::u || J==wvdw::index::ud)) {
            test_raiselower_all<T,I,J>(k);
        }
    }
}

int main() {

    std::mt19937 gen(12345);

    run_all<float,wvdw::index::l ,wvdw::index::l >(gen);
    run_all<float,wvdw::index::l ,wvdw::index::ld>(gen);
    run_all<float,wvdw::index::l ,wvdw::index::u >(gen);
    run_all<float,wvdw::index::l ,wvdw::index::ud>(gen);
    run_all<float,wvdw::index::ld,wvdw::index::l >(gen);
    run_all<float,wvdw::index::ld,wvdw::index::ld>(gen);
    run_all<float,wvdw::index::ld,wvdw::index::u >(gen);
    run_all<float,wvdw::index::ld,wvdw::index::ud>(gen);
    run_all<float,wvdw::index::u ,wvdw::index::l >(gen);
    run_all<float,wvdw::index::u ,wvdw::index::ld>(gen);
    run_all<float,wvdw::index::u ,wvdw::index::u >(gen);
    run_all<float,wvdw::index::u ,wvdw::index::ud>(gen);
    run_all<float,wvdw::index::ud,wvdw::index::l >(gen);
    run_all<float,wvdw::index::ud,wvdw::index::ld>(gen);
    run_all<float,wvdw::index::ud,wvdw::index::u >(gen);
    run_all<float,wvdw::index::ud,wvdw::index::ud>(gen);

    run_all<double,wvdw::index::l ,wvdw::index::l >(gen);
    run_all<double,wvdw::index::l ,wvdw::index::ld>(gen);
    run_all<double,wvdw::index::l ,wvdw::index::u >(gen);
    run_all<double,wvdw::index::l ,wvdw::index::ud>(gen);
    run_all<double,wvdw::index::ld,wvdw::index::l >(gen);
    run_all<double,wvdw::index::ld,wvdw::index::ld>(gen);
    run_all<double,wvdw::index::ld,wvdw::index::u >(gen);
    run_all<double,wvdw::index::ld,wvdw::index::ud>(gen);
    run_all<double,wvdw::index::u ,wvdw::index::l >(gen);
    run_all<double,wvdw::index::u ,wvdw::index::ld>(gen);
    run_all<double,wvdw::index::u ,wvdw::index::u >(gen);
    run_all<double,wvdw::index::u ,wvdw::index::ud>(gen);
    run_all<double,wvdw::index::ud,wvdw::index::l >(gen);
    run_all<double,wvdw::index::ud,wvdw::index::ld>(gen);
    run_all<double,wvdw::index::ud,wvdw::index::u >(gen);
    run_all<double,wvdw::index::ud,wvdw::index::ud>(gen);

    std::cout << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}