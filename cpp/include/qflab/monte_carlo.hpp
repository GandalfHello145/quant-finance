#pragma once

#include <cstddef>
#include <cstdint>

namespace qflab {

struct EuropeanOption {
    double spot{100.0};
    double strike{100.0};
    double risk_free_rate{0.05};
    double dividend_yield{0.0};
    double volatility{0.20};
    double maturity{1.0};
};

struct MonteCarloConfig {
    std::size_t paths{100'000};
    std::uint64_t seed{42};
    double confidence_level{0.95};
    bool antithetic{true};
};

struct MonteCarloResult {
    double estimate{};
    double standard_error{};
    double confidence_lower{};
    double confidence_upper{};
    std::size_t effective_paths{};
};

[[nodiscard]] double normal_cdf(double value) noexcept;

[[nodiscard]] double black_scholes_call(const EuropeanOption& option);

[[nodiscard]] double black_scholes_put(const EuropeanOption& option);

[[nodiscard]] MonteCarloResult monte_carlo_call(
    const EuropeanOption& option,
    const MonteCarloConfig& config
);

[[nodiscard]] MonteCarloResult monte_carlo_put(
    const EuropeanOption& option,
    const MonteCarloConfig& config
);

}  // namespace qflab
