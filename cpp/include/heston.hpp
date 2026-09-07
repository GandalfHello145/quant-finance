#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace qfr {

struct Parameters {
    std::uint64_t paths = 100000;
    std::uint64_t steps = 256;
    std::uint64_t seed = 20260907;
    double kappa = 2.0;
    double theta = 0.04;
    double xi = 0.3;
    double rho = -0.7;
    double v0 = 0.04;
    double spot = 100.0;
    double strike = 100.0;
    double rate = 0.03;
    double maturity = 1.0;
};

inline void require_finite(double value, const std::string& name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(name + " must be finite");
    }
}

inline void validate(const Parameters& p) {
    if (p.paths < 4 || p.paths % 2 != 0) {
        throw std::invalid_argument("paths must be even and at least 4 (two independent pairs)");
    }
    if (p.steps == 0) {
        throw std::invalid_argument("steps must be positive");
    }
    require_finite(p.kappa, "kappa");
    require_finite(p.theta, "theta");
    require_finite(p.xi, "xi");
    require_finite(p.rho, "rho");
    require_finite(p.v0, "v0");
    require_finite(p.spot, "spot");
    require_finite(p.strike, "strike");
    require_finite(p.rate, "rate");
    require_finite(p.maturity, "maturity");
    if (p.kappa < 0 || p.theta < 0 || p.xi < 0 || p.v0 < 0) {
        throw std::invalid_argument("kappa, theta, xi and v0 must be nonnegative");
    }
    if (p.rho < -1 || p.rho > 1) {
        throw std::invalid_argument("rho must lie in [-1, 1]");
    }
    if (p.spot <= 0 || p.strike <= 0 || p.maturity <= 0) {
        throw std::invalid_argument("spot, strike and maturity must be positive");
    }
    const double dt = p.maturity / static_cast<double>(p.steps);
    if (!std::isfinite(dt) || dt <= 0) {
        throw std::invalid_argument("maturity / steps must be finite and positive");
    }
}

// Welford's algorithm stores centered second moments, avoiding E[X^2]-E[X]^2.
class OnlineMoments {
public:
    void add(double x) {
        if (!std::isfinite(x)) {
            throw std::runtime_error("nonfinite sample; reduce extreme model parameters");
        }
        ++count_;
        const long double delta = static_cast<long double>(x) - mean_;
        mean_ += delta / static_cast<long double>(count_);
        m2_ += delta * (static_cast<long double>(x) - mean_);
    }

    [[nodiscard]] std::uint64_t count() const { return count_; }
    [[nodiscard]] double mean() const { return static_cast<double>(mean_); }
    [[nodiscard]] double sample_variance() const {
        if (count_ < 2) {
            throw std::logic_error("sample variance requires at least two observations");
        }
        return static_cast<double>(m2_ / static_cast<long double>(count_ - 1));
    }
    [[nodiscard]] double standard_error() const {
        return std::sqrt(sample_variance() / static_cast<double>(count_));
    }

private:
    std::uint64_t count_ = 0;
    long double mean_ = 0;
    long double m2_ = 0;
};

inline double normal_cdf(double x) {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

// risk-neutral European call, q=0; integrated_variance = integral_0^T v(t) dt.
inline double call_from_integrated_variance(double spot, double strike, double rate,
                                           double maturity, double integrated_variance) {
    require_finite(spot, "spot");
    require_finite(strike, "strike");
    require_finite(rate, "rate");
    require_finite(maturity, "maturity");
    require_finite(integrated_variance, "integrated variance");
    if (spot <= 0 || strike <= 0 || maturity <= 0 || integrated_variance < 0) {
        throw std::invalid_argument("invalid analytic call arguments");
    }
    const double discounted_strike = strike * std::exp(-rate * maturity);
    if (!std::isfinite(discounted_strike)) {
        throw std::runtime_error("discounted strike overflow");
    }
    if (integrated_variance == 0) {
        return std::max(spot - discounted_strike, 0.0);
    }
    const double root_variance = std::sqrt(integrated_variance);
    const double d1 = (std::log(spot) - std::log(strike) + rate * maturity
                       + 0.5 * integrated_variance) / root_variance;
    const double d2 = d1 - root_variance;
    const double result = spot * normal_cdf(d1) - discounted_strike * normal_cdf(d2);
    if (!std::isfinite(result)) {
        throw std::runtime_error("analytic call overflow");
    }
    return std::max(result, 0.0);
}

inline double black_scholes_call(double spot, double strike, double rate,
                                 double maturity, double volatility) {
    require_finite(volatility, "volatility");
    if (volatility < 0) {
        throw std::invalid_argument("volatility must be nonnegative");
    }
    return call_from_integrated_variance(spot, strike, rate, maturity,
                                        volatility * volatility * maturity);
}

inline double deterministic_integrated_variance(const Parameters& p) {
    validate(p);
    if (p.xi != 0) {
        throw std::invalid_argument("deterministic variance benchmark requires xi=0");
    }
    const double kappa_t = p.kappa * p.maturity;
    // g = (1-exp(-kappa*T))/(kappa*T), with its continuous extension at zero.
    const double g = kappa_t == 0 ? 1.0 : -std::expm1(-kappa_t) / kappa_t;
    const double integrated = p.maturity * (p.v0 * g + p.theta * (1.0 - g));
    require_finite(integrated, "integrated variance");
    return integrated;
}

inline double deterministic_call(const Parameters& p) {
    return call_from_integrated_variance(p.spot, p.strike, p.rate, p.maturity,
                                        deterministic_integrated_variance(p));
}

struct Estimate {
    double price;
    double standard_error;
    double confidence_low;
    double confidence_high;
    double discounted_stock_mean;
    double discounted_stock_standard_error;
    std::uint64_t independent_pairs;
};

inline Estimate simulate(const Parameters& p) {
    validate(p);
    std::mt19937_64 generator(p.seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    const double dt = p.maturity / static_cast<double>(p.steps);
    const double sqrt_dt = std::sqrt(dt);
    const double rho_complement = std::sqrt(std::max(0.0, 1.0 - p.rho * p.rho));
    const double discount = std::exp(-p.rate * p.maturity);
    if (!std::isfinite(discount) || discount == 0) {
        throw std::runtime_error("discount factor overflow or underflow");
    }
    OnlineMoments payoffs;
    OnlineMoments discounted_stock;
    for (std::uint64_t pair = 0; pair < p.paths / 2; ++pair) {
        double log_spot[2] = {std::log(p.spot), std::log(p.spot)};
        double variance[2] = {p.v0, p.v0};
        for (std::uint64_t step = 0; step < p.steps; ++step) {
            const double z_variance = normal(generator);
            const double z_independent = normal(generator);
            const double z_spot = p.rho * z_variance + rho_complement * z_independent;
            for (int branch = 0; branch < 2; ++branch) {
                const double sign = branch == 0 ? 1.0 : -1.0;
                const double positive_variance = std::max(variance[branch], 0.0);
                const double diffusion = std::sqrt(positive_variance) * sqrt_dt;
                // Both updates use the variance from the beginning of the step.
                log_spot[branch] += (p.rate - 0.5 * positive_variance) * dt
                                   + diffusion * sign * z_spot;
                variance[branch] += p.kappa * (p.theta - positive_variance) * dt
                                    + p.xi * diffusion * sign * z_variance;
                if (!std::isfinite(log_spot[branch]) || !std::isfinite(variance[branch])) {
                    throw std::runtime_error("nonfinite simulated state; refine steps or parameters");
                }
            }
        }
        const double terminal_positive = std::exp(log_spot[0]);
        const double terminal_negative = std::exp(log_spot[1]);
        const double payoff_positive = discount * std::max(terminal_positive - p.strike, 0.0);
        const double payoff_negative = discount * std::max(terminal_negative - p.strike, 0.0);
        // Independent observations are PAIRS, not individual dependent paths.
        payoffs.add(0.5 * payoff_positive + 0.5 * payoff_negative);
        discounted_stock.add((0.5 * terminal_positive + 0.5 * terminal_negative) * discount);
    }
    const double standard_error = payoffs.standard_error();
    const double margin = 1.959963984540054 * standard_error;
    return {payoffs.mean(), standard_error, payoffs.mean() - margin, payoffs.mean() + margin,
            discounted_stock.mean(), discounted_stock.standard_error(), payoffs.count()};
}

}  // namespace qfr
