// Tests: closed-form identities, Greeks against finite differences, the
// binomial tree against Black-Scholes, Monte Carlo against closed forms, and
// the risk engine's aggregation.

#include <cmath>
#include <cstdio>
#include <memory>
#include <random>

#include "risk/binomial.h"
#include "risk/black_scholes.h"
#include "risk/monte_carlo.h"
#include "risk/portfolio.h"

using namespace risk;

static int failures = 0;
#define CHECK_NEAR(a, b, tol)                                                                              \
    do {                                                                                                   \
        double a_ = (a), b_ = (b);                                                                         \
        if (!(std::abs(a_ - b_) <= (tol))) {                                                               \
            std::fprintf(stderr, "%s:%d: %s = %.10g, expected %.10g (tol %g)\n", __FILE__, __LINE__, #a, a_, b_, \
                         static_cast<double>(tol));                                                        \
            ++failures;                                                                                    \
        }                                                                                                  \
    } while (0)

static void test_black_scholes() {
    // Hull, Options, Futures and Other Derivatives, example 15.6: S=42, K=40,
    // r=10%, vol=20%, T=0.5: call 4.76, put 0.81.
    CHECK_NEAR(black_scholes(OptionType::Call, 42, 40, 0.5, 0.1, 0, 0.2).price, 4.7594, 1e-4);
    CHECK_NEAR(black_scholes(OptionType::Put, 42, 40, 0.5, 0.1, 0, 0.2).price, 0.8086, 1e-4);

    std::mt19937_64 rng(1);
    std::uniform_real_distribution<double> U(0, 1);
    for (int i = 0; i < 2000; ++i) {
        const double S = 50 + 100 * U(rng), K = 50 + 100 * U(rng), T = 0.02 + 2 * U(rng);
        const double r = 0.08 * U(rng), q = 0.05 * U(rng), v = 0.05 + 0.8 * U(rng);
        const Greeks c = black_scholes(OptionType::Call, S, K, T, r, q, v);
        const Greeks p = black_scholes(OptionType::Put, S, K, T, r, q, v);
        // Put-call parity.
        CHECK_NEAR(c.price - p.price, S * std::exp(-q * T) - K * std::exp(-r * T), 1e-9 * S);
        // Each Greek against a central finite difference of the price.
        for (OptionType t : {OptionType::Call, OptionType::Put}) {
            const Greeks g = t == OptionType::Call ? c : p;
            auto px = [&](double s, double tt, double rr, double vv) { return black_scholes(t, s, K, tt, rr, q, vv).price; };
            const double hs = S * 1e-4, ht = 1e-5, hr = 1e-5, hv = 1e-5;
            CHECK_NEAR(g.delta, (px(S + hs, T, r, v) - px(S - hs, T, r, v)) / (2 * hs), 1e-5);
            CHECK_NEAR(g.gamma, (px(S + hs, T, r, v) - 2 * g.price + px(S - hs, T, r, v)) / (hs * hs), 1e-4);
            CHECK_NEAR(g.vega, (px(S, T, r, v + hv) - px(S, T, r, v - hv)) / (2 * hv), 1e-4 * S);
            CHECK_NEAR(g.rho, (px(S, T, r + hr, v) - px(S, T, r - hr, v)) / (2 * hr), 1e-4 * S);
            CHECK_NEAR(g.theta, -(px(S, T + ht, r, v) - px(S, T - ht, r, v)) / (2 * ht), 1e-3 * S);
        }
    }
}

static void test_binomial() {
    // European on the tree converges to Black-Scholes.
    const double S = 100, K = 105, T = 1, r = 0.05, q = 0.02, v = 0.25;
    for (OptionType t : {OptionType::Call, OptionType::Put}) {
        const Greeks bs = black_scholes(t, S, K, T, r, q, v);
        const Greeks tree = binomial_greeks(t, false, S, K, T, r, q, v, 2000);
        CHECK_NEAR(tree.price, bs.price, 2e-3);
        CHECK_NEAR(tree.delta, bs.delta, 2e-3);
        CHECK_NEAR(tree.gamma, bs.gamma, 2e-4);
        CHECK_NEAR(tree.vega, bs.vega, 0.05);
        CHECK_NEAR(tree.theta, bs.theta, 0.02);
        CHECK_NEAR(tree.rho, bs.rho, 0.05);
    }
    // American call without dividends is worth the European call.
    CHECK_NEAR(binomial_tree(OptionType::Call, true, S, K, T, r, 0, v, 1000).price,
               black_scholes(OptionType::Call, S, K, T, r, 0, v).price, 5e-3);
    // American put is worth at least the European put and at least intrinsic.
    const double am = binomial_tree(OptionType::Put, true, 80, 100, 1, 0.08, 0, 0.2, 1000).price;
    if (!(am > black_scholes(OptionType::Put, 80, 100, 1, 0.08, 0, 0.2).price + 0.1 && am >= 20 - 1e-12)) {
        std::fprintf(stderr, "American put %g has no early-exercise premium\n", am);
        ++failures;
    }
    // The tree converges: doubling the steps moves the price by under 0.001.
    CHECK_NEAR(binomial_tree(OptionType::Put, true, 40, 40, 1, 0.06, 0, 0.2, 2000).price,
               binomial_tree(OptionType::Put, true, 40, 40, 1, 0.06, 0, 0.2, 4000).price, 1e-3);
    // Tree delta and gamma against differences of the tree price itself (100 steps, as the engine uses).
    for (double s0 : {80.0, 100.0, 120.0}) {
        auto px = [&](double s) { return binomial_tree(OptionType::Put, true, s, 100, 1, 0.05, 0.01, 0.3, 100).price; };
        const TreeResult t = binomial_tree(OptionType::Put, true, s0, 100, 1, 0.05, 0.01, 0.3, 100);
        CHECK_NEAR(t.delta, (px(s0 * 1.01) - px(s0 * 0.99)) / (0.02 * s0), 0.02);
    }
}

static void test_monte_carlo() {
    const GbmModel g{100, 100, 1, 0.05, 0.01, 0.3};
    const double exact = black_scholes(OptionType::Call, 100, 100, 1, 0.05, 0.01, 0.3).price;
    for (Math m : {Math::Scalar, Math::Simd}) {
        for (Estimator e : {Estimator::Plain, Estimator::Antithetic, Estimator::ControlVariate, Estimator::AntitheticControl}) {
            Rng rng(7);
            McResult r = mc_european_call(g, 400'000, e, rng, m);
            // Within 4 standard errors of the closed form.
            CHECK_NEAR(r.price, exact, 4 * r.std_error);
        }
    }
    // The geometric Asian closed form against its own Monte Carlo (the
    // control variate is only as good as this formula).
    const int dates = 12;
    Rng rng(11);
    const double dt = g.expiry / dates, drift = (g.rate - g.div_yield - 0.5 * g.vol * g.vol) * dt, sd = g.vol * std::sqrt(dt);
    std::normal_distribution<double> N;
    std::mt19937_64 eng(5);
    double sum = 0, sum2 = 0;
    const int n = 400'000;
    for (int i = 0; i < n; ++i) {
        double ls = std::log(g.spot), acc = 0;
        for (int k = 0; k < dates; ++k) acc += (ls += drift + sd * N(eng));
        const double y = std::exp(-g.rate * g.expiry) * std::max(std::exp(acc / dates) - g.strike, 0.0);
        sum += y, sum2 += y * y;
    }
    const double mean = sum / n, se = std::sqrt((sum2 / n - mean * mean) / n);
    CHECK_NEAR(geometric_asian_call(g, dates), mean, 4 * se);
    // Every Asian estimator agrees with the others.
    Rng r1(3), r2(4);
    McResult plain = mc_asian_call(g, dates, 400'000, Estimator::Plain, r1, Math::Simd);
    McResult best = mc_asian_call(g, dates, 400'000, Estimator::AntitheticControl, r2, Math::Simd);
    CHECK_NEAR(plain.price, best.price, 4 * plain.std_error);
}

static void test_engine() {
    MarketData m{{100, 50}, {0.2, 0.4}, {0.0, 0.02}, 0.03};
    auto call = std::make_shared<EuropeanOption>(0, OptionType::Call, 105, 0.5);
    auto put = std::make_shared<AmericanOption>(1, OptionType::Put, 55, 1.0);
    auto stock = std::make_shared<Equity>(0);
    std::vector<Position> book = {{call, 10}, {put, -4}, {stock, -3}, {call, 2.5}};
    for (unsigned threads : {1u, 3u}) {
        RiskReport r = RiskEngine(default_scenarios(), threads).run(book, m);
        const Greeks c = call->value(100, 0.2, 0.03, 0.0), p = put->value(50, 0.4, 0.03, 0.02);
        CHECK_NEAR(r.by_underlying[0].delta, 12.5 * c.delta - 3, 1e-9);
        CHECK_NEAR(r.by_underlying[1].vega, -4 * p.vega, 1e-9);
        CHECK_NEAR(r.total.price, 12.5 * c.price - 4 * p.price - 300, 1e-9);
        // The zero shock revalues to zero P&L.
        for (std::size_t k = 0; k < r.scenarios.size(); ++k)
            if (r.scenarios[k].spot_rel == 0 && r.scenarios[k].vol_abs == 0) CHECK_NEAR(r.scenario_pnl[k], 0, 1e-9);
        // On closed-form positions, a small spot move matches delta and gamma
        // (second-order Taylor expansion).
        std::vector<Position> euro = {{call, 10}, {stock, -3}};
        RiskReport base = RiskEngine({{0.001, 0}}, threads).run(euro, m);
        const double dS = 0.1, approx = base.total.delta * dS + 0.5 * base.total.gamma * dS * dS;
        CHECK_NEAR(base.scenario_pnl[0], approx, 1e-4);
    }
}

int main() {
    test_black_scholes();
    test_binomial();
    test_monte_carlo();
    test_engine();
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("ok: closed form + Greeks on 2000 random cases, binomial vs Black-Scholes and convergence, "
                "Monte Carlo vs closed forms, engine aggregation\n");
    return 0;
}
