#pragma once
// Cox-Ross-Rubinstein binomial tree for American (or European) options.
// Delta, gamma and theta come from the tree's first nodes; vega and rho by
// re-pricing with the volatility or rate bumped up and down.
//
// The standard tree is centred on the spot (u = 1/d). When volatility is small
// against the drift over one step, its up probability leaves [0, 1] and the
// prices are meaningless. There the tree is centred on the forward instead,
// which keeps the probability valid at any volatility.

#include <algorithm>
#include <cmath>
#include <vector>

#include "risk/black_scholes.h"

namespace risk {

struct TreeResult {
    double price, delta, gamma, theta;
};

inline constexpr double kMinVol = 1e-4;  // a tree needs its nodes apart; lower volatilities are raised to this

// Whether the spot-centred tree has an up probability in [0, 1].
inline bool spot_centred_ok(double T, double r, double q, double v, int steps) {
    const double dt = T / steps, up = v * std::sqrt(dt);
    return std::abs((r - q) * dt) <= up;
}

enum class Centre { Auto, Forward };

inline TreeResult binomial_tree(OptionType type, bool american, double S, double K, double T, double r, double q,
                                double v, int steps, Centre centre = Centre::Auto) {
    if (T <= 0) {
        const Greeks g = black_scholes(type, S, K, 0, r, q, v);
        return {g.price, g.delta, 0, 0};
    }
    v = std::max(v, kMinVol);
    const bool forward = centre == Centre::Forward || !spot_centred_ok(T, r, q, v, steps);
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

// Price and all Greeks: 5 trees (base, vol up/down, rate up/down).
inline Greeks binomial_greeks(OptionType type, bool american, double S, double K, double T, double r, double q,
                              double v, int steps) {
    if (T <= 0) return black_scholes(type, S, K, 0, r, q, v);
    v = std::max(v, kMinVol);
    const double hv = 0.01, hr = 0.0001, v_dn = std::max(v - hv, kMinVol);
    // The two trees have different discretization error, so a bump must not
    // switch between them: if any of the five needs the forward one, all use it.
    const bool ok = spot_centred_ok(T, r, q, v_dn, steps) && spot_centred_ok(T, r + hr, q, v, steps) &&
                    spot_centred_ok(T, r - hr, q, v, steps);
    const Centre c = ok ? Centre::Auto : Centre::Forward;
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
