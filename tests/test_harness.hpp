// test_harness.hpp
#pragma once

#include <iostream>
#include <iomanip>
#include <string>
#include <limits>
#include <map>
#include <algorithm>
#include <type_traits>

/****************************************************/
/* test recording data structures                   */
/****************************************************/

// failure counter
inline int failures(0);

// type to store test results in (for precision/stat_pull tables)
struct test_record_max {
    double max_float  = 0.0;
    double max_double = 0.0;
    int    factor     = 0;
};

// type to store test results in (for boolean tables)
struct test_record_ctr {
    int ctr_float  = 0;
    int ctr_double = 0;
    int tot_float  = 0;
    int tot_double = 0;
};

// test result tables, per test file (inline)
inline std::map<std::string, test_record_max>  precision_table;
inline std::map<std::string, test_record_max>  stat_pull_table;
inline std::map<std::string, test_record_ctr>  bool_table;

/****************************************************/
/* test record printing                             */
/****************************************************/

// print test result table for max-based tables
inline void print_test_table(const std::map<std::string, test_record_max>& table, const std::string& unit_name) {

    // precompute first column width
    std::size_t w = 4;
    for (const auto& [name, rec] : table) {
        w = std::max(w, name.size());
    }

    // compute unit_name width
    std::size_t uw = unit_name.size();

    // print table
    std::cout << std::fixed << std::setprecision(2);
    std::cout << std::left << std::setw(w) << "test" << " | " << std::right
              << "max float err (x " << unit_name << ") | max double err (x " << unit_name << ") | allowed error (x " << unit_name << ")\n";
    std::cout << std::string(w + 18 + 19 + 18 + 3*uw + 9, '-') << "\n";
    for (const auto& [name, rec] : table) {
        std::cout << std::left  << std::setw(w)  << name           << " | "
                  << std::right << std::setw(18 + uw) << rec.max_float  << " | "
                                << std::setw(19 + uw) << rec.max_double << " | "
                                << std::setw(18 + uw) << rec.factor     << "\n";
    }
    std::cout << std::defaultfloat << std::setprecision(6);
}

// print test result table for counter-based tables
inline void print_test_table(const std::map<std::string, test_record_ctr>& table) {

    // precompute first column width
    std::size_t w = 4;
    for (const auto& [name, rec] : table) {
        w = std::max(w, name.size());
    }

    // print table
    std::cout << std::left << std::setw(w) << "test" << " | " << std::right
              << "float passed | double passed\n";
    std::cout << std::string(w + 12 + 13 + 6, '-') << "\n";
    for (const auto& [name, rec] : table) {
        std::cout << std::left  << std::setw(w)  << name           << " | "
                  << std::right << std::setw(12) << (std::to_string(rec.ctr_float)  + "/" + std::to_string(rec.tot_float))  << " | "
                                << std::setw(13) << (std::to_string(rec.ctr_double) + "/" + std::to_string(rec.tot_double)) << "\n";
    }
}

// print precision table
inline void print_precision_table() {
    print_test_table(precision_table, "eps");
}

// print stat_pull table
inline void print_stat_pull_table() {
    print_test_table(stat_pull_table, "sig");
}

// print bool table
inline void print_bool_table() {
    print_test_table(bool_table);
}

/****************************************************/
/* test recording functions                         */
/****************************************************/

// record test result to results table for max-based tables
template <typename T>
inline void record(test_record_max& rec, T error, T unit, int factor) {
    double err_rat = error/unit;
    if constexpr (std::is_same_v<T, float>) {
        rec.max_float = std::max(rec.max_float, err_rat);
    } else {
        rec.max_double = std::max(rec.max_double, err_rat);
    }
    rec.factor = std::max(rec.factor, factor);
}

// record test result to results table for counter-based tables
template <typename T>
inline void record(test_record_ctr& rec, bool ok) {
    if constexpr (std::is_same_v<T, float>) {
        if (ok) {rec.ctr_float ++;}
        rec.tot_float ++;
    } else {
        if (ok) {rec.ctr_double ++;}
        rec.tot_double ++;
    }
}

// check error vs tolerance, record failure if outside
template <typename T>
inline void record_failure(const std::string& name, const std::string& detail, T error, T unit, T tol) {
    if (!(error <= tol)) { // in contrast to error>tol, this makes NaN fail
        std::cout << "FAIL " << name << " detail= " << detail << " error/unit=" << error/unit << "\n";
        ++failures;
    }
}

// check bool, record failure if false
inline void record_failure(const std::string& name, const std::string& detail, bool ok) {
    if (!ok) {
        std::cout << "FAIL " << name << " detail= " << detail << " failed" << "\n";
        ++failures;
    }
}

/****************************************************/
/* test harnesses                                   */
/****************************************************/

// test harness for precision tests
template <typename T>
inline void check_precision(const std::string& name, const std::string& detail, T error, int factor) {

    // compute tolerance
    T eps = std::numeric_limits<T>::epsilon();
    T tol = factor*eps;

    // record error
    record<T>(precision_table[name], error, eps, factor);

    // check error vs tolerance
    record_failure(name, detail, error, eps, tol);
}

// test harness for tests with statistical results
template <typename T>
inline void check_stat_pull(const std::string& name, const std::string& detail, T error, T sigma, int factor) {

    // compute tolerance
    T tol = factor*sigma;

    // record error
    record<T>(stat_pull_table[name], error, sigma, factor);

    // record failures
    record_failure(name, detail, error, sigma, tol);
}

// test harness for tests with boolean results
template <typename T>
inline void check_true(const std::string& name, const std::string& detail, bool ok) {

    // record error
    record<T>(bool_table[name], ok);

    // record failures
    record_failure(name, detail, ok);
}
