#include "qflab/monte_carlo.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

bool approximately_equal(
    const double left,
    const double right,
    const double tolerance
) {
    return std::abs(left - right) <= tolerance;
}

void require(const bool condition, const std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string{"test failure: "} + std::string{message});
    }
}

}  // namespace

int main() {
    const qflab::EuropeanOption option{
        .spot = 100.0,
        .strike = 100.0,
        .risk_free_rate = 0.05,
        .dividend_yield = 0.0,
        .volatility = 0.20,
        .maturity = 1.0,
    };

    const double analytic_call = qflab::black_scholes_call(option);
    const double analytic_put = qflab::black_scholes_put(option);
    require(approximately_equal(analytic_call, 10.4505835722, 1e-9), "analytic call");
    require(approximately_equal(analytic_put, 5.5735260223, 1e-9), "analytic put");

    const qflab::MonteCarloConfig config{
        .paths = 250'000,
        .seed = 20260714,
        .confidence_level = 0.95,
        .antithetic = true,
    };
    const auto first = qflab::monte_carlo_call(option, config);
    const auto second = qflab::monte_carlo_call(option, config);
    require(first.estimate == second.estimate, "deterministic estimate");
    require(first.standard_error == second.standard_error, "deterministic standard error");
    require(first.effective_paths == config.paths, "effective path count");
    require(
        std::abs(first.estimate - analytic_call) < 4.0 * first.standard_error,
        "Monte Carlo estimate agrees with Black-Scholes"
    );
    require(first.confidence_lower < first.estimate, "lower confidence bound");
    require(first.estimate < first.confidence_upper, "upper confidence bound");

    const qflab::EuropeanOption expired{
        .spot = 120.0,
        .strike = 100.0,
        .risk_free_rate = 0.05,
        .dividend_yield = 0.0,
        .volatility = 0.20,
        .maturity = 0.0,
    };
    require(qflab::black_scholes_call(expired) == 20.0, "expired call payoff");
    require(qflab::black_scholes_put(expired) == 0.0, "expired put payoff");

    bool rejected_invalid = false;
    try {
        auto invalid = option;
        invalid.volatility = -0.1;
        static_cast<void>(qflab::black_scholes_call(invalid));
    } catch (const std::invalid_argument&) {
        rejected_invalid = true;
    }
    require(rejected_invalid, "invalid volatility rejected");

    std::cout << "All C++ quantitative tests passed.\n";
    return 0;
}
