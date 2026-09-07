#include "heston.hpp"

#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void rejects(const std::function<void()>& action, const char* message) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

}  // namespace

int main() {
    try {
        qfr::Parameters p;
        for (const auto invalid_paths : {0ULL, 2ULL, 5ULL}) {
            p.paths = invalid_paths;
            rejects([&] { qfr::simulate(p); }, "invalid paths accepted");
        }
        p = {};
        p.steps = 0;
        rejects([&] { qfr::simulate(p); }, "zero steps accepted");
        p = {};
        p.rho = 1.01;
        rejects([&] { qfr::simulate(p); }, "invalid rho accepted");
        p = {};
        p.v0 = -0.1;
        rejects([&] { qfr::simulate(p); }, "negative variance accepted");
        p = {};
        p.rate = std::numeric_limits<double>::quiet_NaN();
        rejects([&] { qfr::simulate(p); }, "nonfinite rate accepted");

        const double bs = qfr::black_scholes_call(100, 100, 0.05, 1, 0.2);
        check(std::abs(bs - 10.450583572185565) < 1e-11, "Black-Scholes reference mismatch");
        const double zero_vol = qfr::black_scholes_call(100, 100, 0.05, 1, 0);
        check(std::abs(zero_vol - (100 - 100 * std::exp(-0.05))) < 1e-12,
              "zero volatility formula mismatch");

        qfr::OnlineMoments moments;
        moments.add(1);
        moments.add(2);
        moments.add(3);
        check(moments.count() == 3, "Welford count mismatch");
        check(moments.mean() == 2 && moments.sample_variance() == 1,
              "Welford centered moments mismatch");
        check(std::abs(moments.standard_error() - std::sqrt(1.0 / 3)) < 1e-15,
              "Welford standard error mismatch");

        p = {};
        p.xi = 0;
        p.rate = 0.05;
        p.paths = 100000;
        p.steps = 8;
        const auto a = qfr::simulate(p);
        const auto b = qfr::simulate(p);
        check(a.price == b.price && a.standard_error == b.standard_error,
              "same seed did not reproduce the estimate");
        check(a.independent_pairs == p.paths / 2, "SE did not use pair sample count");
        check(a.standard_error > 0, "nondegenerate call must have positive uncertainty");
        check(std::abs(a.price - bs) < 5 * a.standard_error,
              "constant-variance MC inconsistent with analytic call at five SE");
        check(std::abs(a.discounted_stock_mean - p.spot)
                  < 5 * a.discounted_stock_standard_error,
              "constant-variance discounted stock inconsistent with initial spot");
        check(std::abs(qfr::deterministic_call(p) - bs) < 1e-11,
              "xi=0 constant-variance analytic benchmark mismatch");

        p.v0 = 0.09;
        p.theta = 0.04;
        p.kappa = 1.5;
        const double expected_integral = 0.04 + 0.05 * (1 - std::exp(-1.5)) / 1.5;
        check(std::abs(qfr::deterministic_integrated_variance(p) - expected_integral) < 1e-15,
              "mean-reverting deterministic integrated variance mismatch");
        p.kappa = 0;
        check(qfr::deterministic_integrated_variance(p) == p.v0 * p.maturity,
              "kappa=0 limit mismatch");

        p = {};
        p.v0 = 0;
        p.theta = 0;
        p.paths = 4;
        p.steps = 4;
        const auto zero = qfr::simulate(p);
        check(zero.standard_error == 0, "deterministic paths have nonzero SE");
        check(zero.independent_pairs == 2, "minimum sample pair count mismatch");
        check(std::abs(zero.price - (100 - 100 * std::exp(-0.03))) < 1e-12,
              "deterministic path price mismatch");
        std::cout << "All C++ Heston tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "test failure: " << error.what() << '\n';
        return 1;
    }
}
