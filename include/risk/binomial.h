#pragma once
// Cox-Ross-Rubinstein binomial tree for American (or European) options.
// Delta, gamma and theta come from the tree's first nodes; vega and rho by
// re-pricing with the volatility or rate bumped up and down.
//
// The standard tree is centred on the spot (u = 1/d). Its one-step variance is
// v^2 dt (1 - x^2), where x is the drift over one step divided by the volatility
// over one step. As x grows the tree underprices, and past 1 its up probability
// leaves [0, 1]. Once x^2 passes 1% the tree is centred on the forward instead,
// which has a valid probability at any volatility.

#include <algorithm>
#include <cmath>
#include <vector>

#include "risk/black_scholes.h"

namespace risk {

struct TreeResult {
    double price, delta, gamma, theta;
};

inline constexpr double kMinVol = 1e-4;  // a tree needs its nodes apart; lower volatilities are raised to this

enum class Centre { Spot, Forward };

// The one rule for which tree prices an option. Callers that bump an input
// choose once, before bumping: the two trees have different discretization
// error, so a difference between them would swamp the bump.
inline Centre tree_centre(double T, double r, double q, double v, int steps) {
    const double x = (r - q) * std::sqrt(std::max(T, 0.0) / steps) / std::max(v, kMinVol);
    return x * x > 0.01 ? Centre::Forward : Centre::Spot;
}

inline TreeResult binomial_tree(OptionType type, bool american, double S, double K, double T, double r, double q,
                                double v, int steps, Centre centre) {
    if (T <= 0) {
        const Greeks g = black_scholes(type, S, K, 0, r, q, v);
        return {g.price, g.delta, 0, 0};
    }
    v = std::max(v, kMinVol);
    const bool forward = centre == Centre::Forward;
    const double dt = T / steps, up = std::exp(v * std::sqrt(dt)), growth = std::exp((r - q) * dt);
    const double u = forward ? growth * up : up, d = forward ? growth / up : 1 / up;
    const double p = forward ? 1 / (1 + up) : (growth - d) / (u - d), disc = std::exp(-r * dt);
    const double sign = type == OptionType::Call ? 1 : -1;
    // Values at expiry, node j has spot S * u^j * d^(steps - j).
    thread_local std::vector<double> val;
    val.resize(static_cast<std::size_t>(steps) + 1);
    const double u2 = up * up;  // u / d in either tree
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
    // Exercised now, the option is its payoff. Spot-centred nodes show that by
    // themselves; forward-centred ones may already have drifted past the strike.
    if (forward && american && t.price > 0 && t.price <= sign * (S - K)) {
        t.delta = sign, t.gamma = 0, t.theta = 0;
        return t;
    }
    const double su = S * u, sd = S * d, suu = S * u * u, sdd = S * d * d;
    const double mid = forward ? S * growth * growth : S;  // spot at the middle node after two steps
    t.delta = (g1[1] - g1[0]) / (su - sd);
    t.gamma = ((g2[2] - g2[1]) / (suu - mid) - (g2[1] - g2[0]) / (mid - sdd)) / (0.5 * (suu - sdd));
    // The middle node is at a later time and, in the forward-centred tree, also
    // at a different spot, so take delta times that move out of theta. Delta
    // itself needs no correction: along the forward path it stays the same (up
    // to the dividend discount over one step), so there is no gamma term.
    t.theta = (g2[1] - t.price - t.delta * (mid - S)) / (2 * dt);
    return t;
}

inline TreeResult binomial_tree(OptionType type, bool american, double S, double K, double T, double r, double q,
                                double v, int steps) {
    return binomial_tree(type, american, S, K, T, r, q, v, steps, tree_centre(T, r, q, v, steps));
}

// Price and all Greeks: 5 trees (base, vol up/down, rate up/down).
inline Greeks binomial_greeks(OptionType type, bool american, double S, double K, double T, double r, double q,
                              double v, int steps) {
    if (T <= 0) return black_scholes(type, S, K, 0, r, q, v);
    v = std::max(v, kMinVol);
    const double hv = 0.01, hr = 0.0001, v_dn = std::max(v - hv, kMinVol);
    const Centre c = tree_centre(T, r, q, v, steps);
    const TreeResult base = binomial_tree(type, american, S, K, T, r, q, v, steps, c);
    Greeks g;
    g.price = base.price;
    g.delta = base.delta;
    g.gamma = base.gamma;
    g.theta = base.theta;
    g.vega = (binomial_tree(type, american, S, K, T, r, q, v + hv, steps, c).price -
              binomial_tree(type, american, S, K, T, r, q, v_dn, steps, c).price) /
             (v + hv - v_dn);
    g.rho = (binomial_tree(type, american, S, K, T, r + hr, q, v, steps, c).price -
             binomial_tree(type, american, S, K, T, r - hr, q, v, steps, c).price) /
            (2 * hr);
    return g;
}

}  // namespace risk
