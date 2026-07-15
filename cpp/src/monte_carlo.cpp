#include "qflab/monte_carlo.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numbers>
#include <random>
#include <stdexcept>

namespace qflab {
namespace {

void validate_option(const EuropeanOption& option) {
    const auto finite = [](const double value) { return std::isfinite(value); };
    if (!finite(option.spot) || option.spot <= 0.0) {
        throw std::invalid_argument("spot must be finite and positive");
    }
    if (!finite(option.strike) || option.strike <= 0.0) {
        throw std::invalid_argument("strike must be finite and positive");
    }
    if (!finite(option.risk_free_rate) || !finite(option.dividend_yield)) {
        throw std::invalid_argument("rates must be finite");
    }
    if (!finite(option.volatility) || option.volatility < 0.0) {
        throw std::invalid_argument("volatility must be finite and nonnegative");
    }
    if (!finite(option.maturity) || option.maturity < 0.0) {
        throw std::invalid_argument("maturity must be finite and nonnegative");
    }
}

double inverse_normal_cdf(const double probability) {
    if (!(probability > 0.0 && probability < 1.0)) {
        throw std::invalid_argument("probability must lie in (0, 1)");
    }

    // Peter J. Acklam's rational approximation.
    constexpr double a1 = -3.969683028665376e+01;
    constexpr double a2 = 2.209460984245205e+02;
    constexpr double a3 = -2.759285104469687e+02;
    constexpr double a4 = 1.383577518672690e+02;
    constexpr double a5 = -3.066479806614716e+01;
    constexpr double a6 = 2.506628277459239e+00;
    constexpr double b1 = -5.447609879822406e+01;
    constexpr double b2 = 1.615858368580409e+02;
    constexpr double b3 = -1.556989798598866e+02;
    constexpr double b4 = 6.680131188771972e+01;
    constexpr double b5 = -1.328068155288572e+01;
    constexpr double c1 = -7.784894002430293e-03;
    constexpr double c2 = -3.223964580411365e-01;
    constexpr double c3 = -2.400758277161838e+00;
    constexpr double c4 = -2.549732539343734e+00;
    constexpr double c5 = 4.374664141464968e+00;
    constexpr double c6 = 2.938163982698783e+00;
    constexpr double d1 = 7.784695709041462e-03;
    constexpr double d2 = 3.224671290700398e-01;
    constexpr double d3 = 2.445134137142996e+00;
    constexpr double d4 = 3.754408661907416e+00;
    constexpr double low = 0.02425;
    constexpr double high = 1.0 - low;

    if (probability < low) {
        const double q = std::sqrt(-2.0 * std::log(probability));
        return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6)
             / ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }
    if (probability <= high) {
        const double q = probability - 0.5;
        const double r = q * q;
        return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q
             / (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
    }
    const double q = std::sqrt(-2.0 * std::log(1.0 - probability));
    return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6)
           / ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
}

class OnlineMoments {
public:
    void add(const double value) noexcept {
        ++count_;
        const double delta = value - mean_;
        mean_ += delta / static_cast<double>(count_);
        const double delta_two = value - mean_;
        sum_squared_deviations_ += delta * delta_two;
    }

    [[nodiscard]] std::size_t count() const noexcept { return count_; }
    [[nodiscard]] double mean() const noexcept { return mean_; }

    [[nodiscard]] double sample_variance() const noexcept {
        if (count_ < 2) {
            return 0.0;
        }
        return sum_squared_deviations_ / static_cast<double>(count_ - 1);
    }

private:
    std::size_t count_{};
    double mean_{};
    double sum_squared_deviations_{};
};

using Payoff = std::function<double(double)>;

MonteCarloResult simulate(
    const EuropeanOption& option,
    const MonteCarloConfig& config,
    const Payoff& payoff
) {
    validate_option(option);
    if (config.paths < 2) {
        throw std::invalid_argument("paths must be at least two");
    }
    if (config.antithetic && config.paths % 2 != 0) {
        throw std::invalid_argument("antithetic simulation requires an even path count");
    }
    if (!(config.confidence_level > 0.0 && config.confidence_level < 1.0)) {
        throw std::invalid_argument("confidence level must lie in (0, 1)");
    }

    if (option.maturity == 0.0 || option.volatility == 0.0) {
        const double terminal =
            option.spot * std::exp((option.risk_free_rate - option.dividend_yield) * option.maturity);
        const double value = std::exp(-option.risk_free_rate * option.maturity) * payoff(terminal);
        return MonteCarloResult{value, 0.0, value, value, config.paths};
    }

    std::mt19937_64 generator(config.seed);
    std::normal_distribution<double> standard_normal(0.0, 1.0);
    const double drift =
        (option.risk_free_rate - option.dividend_yield
         - 0.5 * option.volatility * option.volatility)
        * option.maturity;
    const double diffusion = option.volatility * std::sqrt(option.maturity);
    const double discount = std::exp(-option.risk_free_rate * option.maturity);

    OnlineMoments moments;
    const std::size_t independent_draws =
        config.antithetic ? config.paths / 2 : config.paths;
    for (std::size_t draw = 0; draw < independent_draws; ++draw) {
        const double z = standard_normal(generator);
        const double terminal_positive = option.spot * std::exp(drift + diffusion * z);
        const double payoff_positive = discount * payoff(terminal_positive);
        if (config.antithetic) {
            const double terminal_negative = option.spot * std::exp(drift - diffusion * z);
            const double payoff_negative = discount * payoff(terminal_negative);
            // One pair-average is one independent Monte Carlo observation.
            // Treating both negatively correlated legs as IID would give an
            // incorrect standard error.
            moments.add(0.5 * (payoff_positive + payoff_negative));
        } else {
            moments.add(payoff_positive);
        }
    }

    const double standard_error =
        std::sqrt(moments.sample_variance() / static_cast<double>(moments.count()));
    const double alpha = 1.0 - config.confidence_level;
    const double critical = inverse_normal_cdf(1.0 - 0.5 * alpha);
    return MonteCarloResult{
        moments.mean(),
        standard_error,
        moments.mean() - critical * standard_error,
        moments.mean() + critical * standard_error,
        config.paths,
    };
}

}  // namespace

double normal_cdf(const double value) noexcept {
    return 0.5 * std::erfc(-value / std::numbers::sqrt2);
}

double black_scholes_call(const EuropeanOption& option) {
    validate_option(option);
    if (option.maturity == 0.0) {
        return std::max(option.spot - option.strike, 0.0);
    }
    if (option.volatility == 0.0) {
        const double discounted_spot =
            option.spot * std::exp(-option.dividend_yield * option.maturity);
        const double discounted_strike =
            option.strike * std::exp(-option.risk_free_rate * option.maturity);
        return std::max(discounted_spot - discounted_strike, 0.0);
    }
    const double denominator = option.volatility * std::sqrt(option.maturity);
    const double d1 =
        (std::log(option.spot / option.strike)
         + (option.risk_free_rate - option.dividend_yield
            + 0.5 * option.volatility * option.volatility)
               * option.maturity)
        / denominator;
    const double d2 = d1 - denominator;
    return option.spot * std::exp(-option.dividend_yield * option.maturity) * normal_cdf(d1)
         - option.strike * std::exp(-option.risk_free_rate * option.maturity) * normal_cdf(d2);
}

double black_scholes_put(const EuropeanOption& option) {
    validate_option(option);
    const double call = black_scholes_call(option);
    return call
         - option.spot * std::exp(-option.dividend_yield * option.maturity)
         + option.strike * std::exp(-option.risk_free_rate * option.maturity);
}

MonteCarloResult monte_carlo_call(
    const EuropeanOption& option,
    const MonteCarloConfig& config
) {
    return simulate(
        option,
        config,
        [strike = option.strike](const double terminal) {
            return std::max(terminal - strike, 0.0);
        }
    );
}

MonteCarloResult monte_carlo_put(
    const EuropeanOption& option,
    const MonteCarloConfig& config
) {
    return simulate(
        option,
        config,
        [strike = option.strike](const double terminal) {
            return std::max(strike - terminal, 0.0);
        }
    );
}

}  // namespace qflab
