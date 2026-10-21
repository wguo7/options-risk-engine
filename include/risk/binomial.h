#pragma once
// Cox-Ross-Rubinstein binomial tree for American (or European) options.
// Delta, gamma and theta come from the tree's first nodes; vega and rho by
// re-pricing with the volatility or rate bumped up and down.

#include <algorithm>
#include <cmath>
#include <vector>

#include "risk/black_scholes.h"

namespace risk {

struct TreeResult {
    double price, delta, gamma, theta;
};

inline TreeResult binomial_tree(OptionType type, bool american, double S, double K, double T, double r, double q,
                                double v, int steps) {
    const double dt = T / steps, u = std::exp(v * std::sqrt(dt)), d = 1 / u;
    const double p = (std::exp((r - q) * dt) - d) / (u - d), disc = std::exp(-r * dt);
    const double sign = type == OptionType::Call ? 1 : -1;
    // Values at expiry, node j has spot S * u^j * d^(steps - j).
    thread_local std::vector<double> val;
    val.resize(static_cast<std::size_t>(steps) + 1);
    const double u2 = u * u;
    double s = S * std::pow(d, steps);
    for (int j = 0; j <= steps; ++j, s *= u2) val[static_cast<std::size_t>(j)] = std::max(sign * (s - K), 0.0);
    double g1[2] = {0, 0}, g2[3] = {0, 0, 0};
    for (int i = steps - 1; i >= 0; --i) {
        double si = S * std::pow(d, i);
        for (int j = 0; j <= i; ++j, si *= u2) {
            const std::size_t k = static_cast<std::size_t>(j);
            double cont = disc * (p * val[k + 1] + (1 - p) * val[k]);
            val[k] = american ? std::max(cont, sign * (si - K)) : cont;
        }
        if (i == 2) std::copy(val.begin(), val.begin() + 3, g2);
        if (i == 1) std::copy(val.begin(), val.begin() + 2, g1);
    }
    TreeResult t;
    t.price = val[0];
    const double su = S * u, sd = S * d, suu = S * u * u, sdd = S * d * d;
    t.delta = (g1[1] - g1[0]) / (su - sd);
    t.gamma = ((g2[2] - g2[1]) / (suu - S) - (g2[1] - g2[0]) / (S - sdd)) / (0.5 * (suu - sdd));
    t.theta = (g2[1] - t.price) / (2 * dt);
    return t;
}

// Price and all Greeks: 5 trees (base, vol up/down, rate up/down).
inline Greeks binomial_greeks(OptionType type, bool american, double S, double K, double T, double r, double q,
                              double v, int steps) {
    if (T <= 0) return black_scholes(type, S, K, 0, r, q, v);
    const TreeResult base = binomial_tree(type, american, S, K, T, r, q, v, steps);
    const double hv = 0.01, hr = 0.0001;
    Greeks g;
    g.price = base.price;
    g.delta = base.delta;
    g.gamma = base.gamma;
    g.theta = base.theta;
    g.vega = (binomial_tree(type, american, S, K, T, r, q, v + hv, steps).price -
              binomial_tree(type, american, S, K, T, r, q, std::max(v - hv, 1e-4), steps).price) /
             (v + hv - std::max(v - hv, 1e-4));
    g.rho = (binomial_tree(type, american, S, K, T, r + hr, q, v, steps).price -
             binomial_tree(type, american, S, K, T, r - hr, q, v, steps).price) /
            (2 * hr);
    return g;
}

}  // namespace risk
