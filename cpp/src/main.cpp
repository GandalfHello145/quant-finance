#include "heston.hpp"

#include <charconv>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>

namespace {

std::uint64_t parse_integer(std::string_view value, const std::string& name) {
    std::uint64_t result = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) {
        throw std::invalid_argument(name + " must be an unsigned integer");
    }
    return result;
}

double parse_double(const std::string& value, const std::string& name) {
    std::size_t used = 0;
    double result;
    try {
        result = std::stod(value, &used);
    } catch (const std::exception&) {
        throw std::invalid_argument(name + " must be a finite number");
    }
    if (used != value.size()) {
        throw std::invalid_argument(name + " must be a number without trailing characters");
    }
    qfr::require_finite(result, name);
    return result;
}

void help() {
    std::cout << "Heston European call Monte Carlo (C++20)\n"
              << "Usage: heston_mc [--paths N] [--steps N] [--seed N]\n"
              << "                 [--kappa X] [--theta X] [--xi X] [--rho X] [--v0 X]\n"
              << "                 [--spot X] [--strike X] [--rate X] [--maturity X]\n"
              << "paths must be even and >=4; standard errors use independent antithetic pairs.\n"
              << "Defaults: paths=100000 steps=256 seed=20260907 kappa=2 theta=.04\n"
              << "          xi=.3 rho=-.7 v0=.04 spot=100 strike=100 rate=.03 maturity=1.\n"
              << "Rates are continuously compounded; maturity is in years; dividend yield is zero.\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        qfr::Parameters p;
        for (int i = 1; i < argc; ++i) {
            const std::string name = argv[i];
            if (name == "--help" || name == "-h") {
                help();
                return 0;
            }
            if (i + 1 >= argc) {
                throw std::invalid_argument("missing value for " + name);
            }
            const std::string value = argv[++i];
            if (name == "--paths") p.paths = parse_integer(value, name);
            else if (name == "--steps") p.steps = parse_integer(value, name);
            else if (name == "--seed") p.seed = parse_integer(value, name);
            else if (name == "--kappa") p.kappa = parse_double(value, name);
            else if (name == "--theta") p.theta = parse_double(value, name);
            else if (name == "--xi") p.xi = parse_double(value, name);
            else if (name == "--rho") p.rho = parse_double(value, name);
            else if (name == "--v0") p.v0 = parse_double(value, name);
            else if (name == "--spot") p.spot = parse_double(value, name);
            else if (name == "--strike") p.strike = parse_double(value, name);
            else if (name == "--rate") p.rate = parse_double(value, name);
            else if (name == "--maturity") p.maturity = parse_double(value, name);
            else throw std::invalid_argument("unknown option " + name);
        }
        const auto result = qfr::simulate(p);
        // Evaluate every possibly failing calculation before emitting JSON.
        const double benchmark = p.xi == 0 ? qfr::deterministic_call(p) : 0.0;
        for (const double output : {result.price, result.standard_error, result.confidence_low,
                                    result.confidence_high, result.discounted_stock_mean,
                                    result.discounted_stock_standard_error}) {
            if (!std::isfinite(output)) {
                throw std::runtime_error("nonfinite estimator output; reduce extreme parameters");
            }
        }
        std::cout << std::setprecision(17)
                  << "{\n  \"method\": \"heston_log_full_truncation_euler_antithetic\",\n"
                  << "  \"paths\": " << p.paths << ",\n"
                  << "  \"steps\": " << p.steps << ",\n"
                  << "  \"seed\": " << p.seed << ",\n"
                  << "  \"independent_pairs\": " << result.independent_pairs << ",\n"
                  << "  \"price\": " << result.price << ",\n"
                  << "  \"standard_error\": " << result.standard_error << ",\n"
                  << "  \"confidence_95\": [" << result.confidence_low << ", "
                  << result.confidence_high << "],\n"
                  << "  \"discounted_stock_mean\": " << result.discounted_stock_mean << ",\n"
                  << "  \"discounted_stock_standard_error\": "
                  << result.discounted_stock_standard_error << ",\n"
                  << "  \"parameters\": {\"kappa\": " << p.kappa << ", \"theta\": " << p.theta
                  << ", \"xi\": " << p.xi << ", \"rho\": " << p.rho << ", \"v0\": " << p.v0
                  << ", \"spot\": " << p.spot << ", \"strike\": " << p.strike
                  << ", \"rate\": " << p.rate << ", \"maturity\": " << p.maturity << "},\n"
                  << "  \"deterministic_variance_exact_call\": ";
        if (p.xi == 0) std::cout << benchmark;
        else std::cout << "null";
        std::cout << "\n}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 2;
    }
}
