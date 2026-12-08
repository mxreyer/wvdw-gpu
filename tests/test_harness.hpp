// test_harness.hpp
#pragma once

#include <iostream>
#include <iomanip>
#include <string>
#include <limits>
#include <map>
#include <algorithm>
#include <type_traits>

// failure counter. inline -> independent counting for each test program
inline int failures(0);

// type to store test results in (for precision/stat_pull tables)
struct test_record {
    double max_float  = 0.0;
    double max_double = 0.0;
    int    factor     = 0;
};

// test result tables, per test file (inline)
inline std::map<std::string, test_record> precision_table;
inline std::map<std::string, test_record> stat_pull_table;

// print test result table
inline void print_test_table(const std::map<std::string, test_record>& table, const std::string& unit_name) {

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

// print precision table
inline void print_precision_table() {
    print_test_table(precision_table, "eps");
}

// print stat_pull table
inline void print_stat_pull_table() {
    print_test_table(stat_pull_table, "sig");
}

// record test result to results table
template <typename T>
inline void record(test_record& rec, T error, T unit, int factor) {
    double err_rat = error/unit;
    if constexpr (std::is_same_v<T, float>) {
        rec.max_float = std::max(rec.max_float, err_rat);
    } else {
        rec.max_double = std::max(rec.max_double, err_rat);
    }
    rec.factor = std::max(rec.factor, factor);
}

// check error vs tolerance, record failure if outside
template <typename T>
inline void err_vs_tol(const std::string& name, const std::string& detail, T error, T unit, T tol) {
    if (!(error <= tol)) { // in contrast to error>tol, this makes NaN fail
        std::cout << "FAIL " << name << " detail= " << detail << " error/unit=" << error/unit << "\n";
        ++failures;
    }
}

// test harness for precision tests
template <typename T>
inline void check_precision(const std::string& name, const std::string& detail, T error, int factor) {

    // compute tolerance
    T eps = std::numeric_limits<T>::epsilon();
    T tol = factor*eps;

    // record error
    record<T>(precision_table[name], error, eps, factor);

    // check error vs tolerance
    err_vs_tol(name, detail, error, eps, tol);
}

// test harness for tests with statistical results
template <typename T>
inline void check_stat_pull(const std::string& name, const std::string& detail, T error, T sigma, int factor) {

    // compute tolerance
    T tol = factor*sigma;

    // record error
    record<T>(stat_pull_table[name], error, sigma, factor);

    // check error vs tolerance
    err_vs_tol(name, detail, error, sigma, tol);
}
