#include "qflab/monte_carlo.hpp"

#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

void print_usage() {
    std::cout
        << "qflab_mc [--paths N] [--seed N] [--spot X] [--strike X]\n"
        << "          [--rate X] [--dividend X] [--volatility X] [--maturity X]\n";
}

template <typename Number>
Number parse_number(const char* value);

template <>
double parse_number<double>(const char* value) {
    std::size_t consumed{};
    const double parsed = std::stod(value, &consumed);
    if (value[consumed] != '\0') {
        throw std::invalid_argument("invalid floating-point argument");
    }
    return parsed;
}

template <>
std::size_t parse_number<std::size_t>(const char* value) {
    if (value[0] == '-') {
        throw std::invalid_argument("integer argument cannot be negative");
    }
    std::size_t consumed{};
    const auto parsed = std::stoull(value, &consumed);
    if (value[consumed] != '\0') {
        throw std::invalid_argument("invalid integer argument");
    }
    if (parsed > std::numeric_limits<std::size_t>::max()) {
        throw std::out_of_range("integer argument exceeds platform size limit");
    }
    return static_cast<std::size_t>(parsed);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        qflab::EuropeanOption option{};
        qflab::MonteCarloConfig config{};

        for (int index = 1; index < argc; ++index) {
            const std::string_view argument{argv[index]};
            if (argument == "--help" || argument == "-h") {
                print_usage();
                return EXIT_SUCCESS;
            }
            if (index + 1 >= argc) {
                throw std::invalid_argument("missing value after " + std::string(argument));
            }
            const char* value = argv[++index];
            if (argument == "--paths") {
                config.paths = parse_number<std::size_t>(value);
            } else if (argument == "--seed") {
                config.seed = parse_number<std::size_t>(value);
            } else if (argument == "--spot") {
                option.spot = parse_number<double>(value);
            } else if (argument == "--strike") {
                option.strike = parse_number<double>(value);
            } else if (argument == "--rate") {
                option.risk_free_rate = parse_number<double>(value);
            } else if (argument == "--dividend") {
                option.dividend_yield = parse_number<double>(value);
            } else if (argument == "--volatility") {
                option.volatility = parse_number<double>(value);
            } else if (argument == "--maturity") {
                option.maturity = parse_number<double>(value);
            } else {
                throw std::invalid_argument("unknown argument: " + std::string(argument));
            }
        }

        const auto call = qflab::monte_carlo_call(option, config);
        const auto put = qflab::monte_carlo_put(option, config);

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Quant Finance Lab — European option benchmark\n";
        std::cout << "paths:              " << call.effective_paths << '\n';
        std::cout << "call Monte Carlo:   " << call.estimate << '\n';
        std::cout << "call standard error:" << call.standard_error << '\n';
        std::cout << "call 95% interval:  [" << call.confidence_lower << ", "
                  << call.confidence_upper << "]\n";
        std::cout << "call Black-Scholes: " << qflab::black_scholes_call(option) << '\n';
        std::cout << "put Monte Carlo:    " << put.estimate << '\n';
        std::cout << "put Black-Scholes:  " << qflab::black_scholes_put(option) << '\n';
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        print_usage();
        return EXIT_FAILURE;
    }
}
