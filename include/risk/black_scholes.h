#pragma once
// Black-Scholes-Merton prices and Greeks for European options on an asset
// with a continuous dividend yield.

#include <cmath>
#include <numbers>

namespace risk {

enum class OptionType { Call, Put };

struct Greeks {
    double price = 0;
    double delta = 0;  // d price / d spot
    double gamma = 0;  // d delta / d spot
    double vega = 0;   // d price / d vol, per 1.00 of vol (divide by 100 for per vol point)
    double theta = 0;  // d price / d time, per year, as calendar time passes
    double rho = 0;    // d price / d rate, per 1.00 of rate

    Greeks& operator+=(const Greeks& o) {
        price += o.price, delta += o.delta, gamma += o.gamma, vega += o.vega, theta += o.theta, rho += o.rho;
        return *this;
    }
    Greeks operator*(double k) const { return {price * k, delta * k, gamma * k, vega * k, theta * k, rho * k}; }
};

inline double norm_pdf(double x) { return std::exp(-0.5 * x * x) * (0.5 * std::numbers::inv_sqrtpi * std::numbers::sqrt2); }
inline double norm_cdf(double x) { return 0.5 * std::erfc(-x * (0.5 * std::numbers::sqrt2)); }

// spot S, strike K, years to expiry T, rate r, dividend yield q, volatility v.
inline Greeks black_scholes(OptionType type, double S, double K, double T, double r, double q, double v) {
    if (T <= 0 || v <= 0) {
        // At or past expiry (or no volatility): intrinsic value on the forward.
        double fwd = S * std::exp(-q * std::max(T, 0.0)), disc = std::exp(-r * std::max(T, 0.0));
        double itm = type == OptionType::Call ? fwd - K * disc : K * disc - fwd;
        Greeks g;
        g.price = std::max(itm, 0.0);
        if (itm > 0) {
            const double sign = type == OptionType::Call ? 1 : -1;
            g.delta = sign * std::exp(-q * std::max(T, 0.0));
            if (T > 0) g.theta = sign * (q * fwd - r * K * disc), g.rho = sign * K * T * disc;
        }
        return g;
    }
    const double sqrtT = std::sqrt(T);
    const double d1 = (std::log(S / K) + (r - q + 0.5 * v * v) * T) / (v * sqrtT);
    const double d2 = d1 - v * sqrtT;
    const double dq = std::exp(-q * T), dr = std::exp(-r * T);
    const double pdf1 = norm_pdf(d1);
    Greeks g;
    g.gamma = dq * pdf1 / (S * v * sqrtT);
    g.vega = S * dq * pdf1 * sqrtT;
    const double decay = -S * dq * pdf1 * v / (2 * sqrtT);
    if (type == OptionType::Call) {
        const double n1 = norm_cdf(d1), n2 = norm_cdf(d2);
        g.price = S * dq * n1 - K * dr * n2;
        g.delta = dq * n1;
        g.theta = decay - r * K * dr * n2 + q * S * dq * n1;
        g.rho = K * T * dr * n2;
    } else {
        const double n1 = norm_cdf(-d1), n2 = norm_cdf(-d2);
        g.price = K * dr * n2 - S * dq * n1;
        g.delta = -dq * n1;
        g.theta = decay + r * K * dr * n2 - q * S * dq * n1;
        g.rho = -K * T * dr * n2;
    }
    return g;
}

}  // namespace risk
