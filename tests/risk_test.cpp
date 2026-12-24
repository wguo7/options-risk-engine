// GoogleTest suite: closed-form identities, Greeks against finite
// differences, the binomial tree and Monte Carlo converging to closed-form
// Black-Scholes prices, and the risk engine's aggregation.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <tuple>
#include <vector>

#include "risk/binomial.h"
#include "risk/black_scholes.h"
#include "risk/monte_carlo.h"
#include "risk/portfolio.h"

using namespace risk;

TEST(BlackScholes, TextbookExample) {
    // Hull, Options, Futures and Other Derivatives: S=42, K=40, r=10%,
    // vol=20%, T=0.5 gives call 4.76, put 0.81.
    EXPECT_NEAR(black_scholes(OptionType::Call, 42, 40, 0.5, 0.1, 0, 0.2).price, 4.7594, 1e-4);
    EXPECT_NEAR(black_scholes(OptionType::Put, 42, 40, 0.5, 0.1, 0, 0.2).price, 0.8086, 1e-4);
}

TEST(BlackScholes, AtExpiryIsIntrinsic) {
    EXPECT_DOUBLE_EQ(black_scholes(OptionType::Call, 110, 100, 0, 0.05, 0, 0.2).price, 10);
    EXPECT_DOUBLE_EQ(black_scholes(OptionType::Put, 110, 100, 0, 0.05, 0, 0.2).price, 0);
}

// Random contracts: spot and strike 50 to 150, 1 week to 2 years, rates to
// 8%, dividend yields to 5%, volatility 5% to 85%.
class RandomContracts : public ::testing::TestWithParam<int> {
protected:
    struct C {
        double S, K, T, r, q, v;
    };
    std::vector<C> contracts() const {
        std::mt19937_64 rng(static_cast<std::uint64_t>(GetParam()));
        std::uniform_real_distribution<double> U(0, 1);
        std::vector<C> out;
        for (int i = 0; i < 500; ++i)
            out.push_back({50 + 100 * U(rng), 50 + 100 * U(rng), 0.02 + 2 * U(rng), 0.08 * U(rng), 0.05 * U(rng),
                           0.05 + 0.8 * U(rng)});
        return out;
    }
};

TEST_P(RandomContracts, PutCallParity) {
    for (const C& c : contracts()) {
        const double call = black_scholes(OptionType::Call, c.S, c.K, c.T, c.r, c.q, c.v).price;
        const double put = black_scholes(OptionType::Put, c.S, c.K, c.T, c.r, c.q, c.v).price;
        EXPECT_NEAR(call - put, c.S * std::exp(-c.q * c.T) - c.K * std::exp(-c.r * c.T), 1e-9 * c.S);
    }
}

TEST_P(RandomContracts, GreeksMatchFiniteDifferences) {
    for (const C& c : contracts()) {
        for (OptionType t : {OptionType::Call, OptionType::Put}) {
            const Greeks g = black_scholes(t, c.S, c.K, c.T, c.r, c.q, c.v);
            auto px = [&](double s, double tt, double rr, double vv) { return black_scholes(t, s, c.K, tt, rr, c.q, vv).price; };
            const double hs = c.S * 1e-4, h = 1e-5;
            EXPECT_NEAR(g.delta, (px(c.S + hs, c.T, c.r, c.v) - px(c.S - hs, c.T, c.r, c.v)) / (2 * hs), 1e-5);
            EXPECT_NEAR(g.gamma, (px(c.S + hs, c.T, c.r, c.v) - 2 * g.price + px(c.S - hs, c.T, c.r, c.v)) / (hs * hs), 1e-4);
            EXPECT_NEAR(g.vega, (px(c.S, c.T, c.r, c.v + h) - px(c.S, c.T, c.r, c.v - h)) / (2 * h), 1e-4 * c.S);
            EXPECT_NEAR(g.rho, (px(c.S, c.T, c.r + h, c.v) - px(c.S, c.T, c.r - h, c.v)) / (2 * h), 1e-4 * c.S);
            EXPECT_NEAR(g.theta, -(px(c.S, c.T + h, c.r, c.v) - px(c.S, c.T - h, c.r, c.v)) / (2 * h), 1e-3 * c.S);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Seeds, RandomContracts, ::testing::Range(1, 5));

// European options on the tree converge to Black-Scholes, price and Greeks.
class TreeVsBlackScholes : public ::testing::TestWithParam<std::tuple<OptionType, double>> {};

TEST_P(TreeVsBlackScholes, Converges) {
    const auto [t, K] = GetParam();
    const double S = 100, T = 1, r = 0.05, q = 0.02, v = 0.25;
    const Greeks bs = black_scholes(t, S, K, T, r, q, v);
    const Greeks tree = binomial_greeks(t, false, S, K, T, r, q, v, 2000);
    EXPECT_NEAR(tree.price, bs.price, 2e-3);
    EXPECT_NEAR(tree.delta, bs.delta, 2e-3);
    EXPECT_NEAR(tree.gamma, bs.gamma, 2e-4);
    // Bumped vega and rho on a CRR tree are noisy (the nodes move relative to
    // the strike), so these get a relative tolerance of 0.5%.
    EXPECT_NEAR(tree.vega, bs.vega, 5e-3 * std::abs(bs.vega));
    EXPECT_NEAR(tree.theta, bs.theta, 5e-3 * std::abs(bs.theta) + 1e-3);
    EXPECT_NEAR(tree.rho, bs.rho, 5e-3 * std::abs(bs.rho));
}

INSTANTIATE_TEST_SUITE_P(Strikes, TreeVsBlackScholes,
                         ::testing::Combine(::testing::Values(OptionType::Call, OptionType::Put),
                                            ::testing::Values(80.0, 100.0, 105.0, 120.0)));

TEST(Binomial, ErrorShrinksWithSteps) {
    const double bs = black_scholes(OptionType::Put, 100, 100, 1, 0.05, 0, 0.3).price;
    double prev = 1e9;
    for (int steps : {50, 200, 800, 3200}) {
        const double err = std::abs(binomial_tree(OptionType::Put, false, 100, 100, 1, 0.05, 0, 0.3, steps).price - bs);
        EXPECT_LT(err, prev);
        prev = err;
    }
    EXPECT_LT(prev, 2e-3);
}

TEST(Binomial, AmericanCallWithoutDividendsEqualsEuropean) {
    EXPECT_NEAR(binomial_tree(OptionType::Call, true, 100, 105, 1, 0.05, 0, 0.25, 1000).price,
                black_scholes(OptionType::Call, 100, 105, 1, 0.05, 0, 0.25).price, 5e-3);
}

TEST(Binomial, AmericanPutHasEarlyExercisePremium) {
    const double am = binomial_tree(OptionType::Put, true, 80, 100, 1, 0.08, 0, 0.2, 1000).price;
    EXPECT_GT(am, black_scholes(OptionType::Put, 80, 100, 1, 0.08, 0, 0.2).price + 0.1);
    EXPECT_GE(am, 20 - 1e-12);
}

TEST(Binomial, AmericanPriceStableWhenStepsDouble) {
    EXPECT_NEAR(binomial_tree(OptionType::Put, true, 40, 40, 1, 0.06, 0, 0.2, 2000).price,
                binomial_tree(OptionType::Put, true, 40, 40, 1, 0.06, 0, 0.2, 4000).price, 1e-3);
}

TEST(Binomial, TreeDeltaMatchesDifferencesAt100Steps) {
    for (double s0 : {80.0, 100.0, 120.0}) {
        auto px = [&](double s) { return binomial_tree(OptionType::Put, true, s, 100, 1, 0.05, 0.01, 0.3, 100).price; };
        const TreeResult t = binomial_tree(OptionType::Put, true, s0, 100, 1, 0.05, 0.01, 0.3, 100);
        EXPECT_NEAR(t.delta, (px(s0 * 1.01) - px(s0 * 0.99)) / (0.02 * s0), 0.02);
    }
}

// Every Monte Carlo estimator, scalar and SIMD, lands within 4 standard
// errors of Black-Scholes.
class McVsBlackScholes : public ::testing::TestWithParam<std::tuple<Math, Estimator, double>> {};

TEST_P(McVsBlackScholes, WithinFourStandardErrors) {
    const auto [m, e, K] = GetParam();
    const GbmModel g{100, K, 1, 0.05, 0.01, 0.3};
    Rng rng(7);
    const McResult r = mc_european_call(g, 400'000, e, rng, m);
    EXPECT_NEAR(r.price, black_scholes(OptionType::Call, 100, K, 1, 0.05, 0.01, 0.3).price, 4 * r.std_error);
}

INSTANTIATE_TEST_SUITE_P(All, McVsBlackScholes,
                         ::testing::Combine(::testing::Values(Math::Scalar, Math::Simd),
                                            ::testing::Values(Estimator::Plain, Estimator::Antithetic,
                                                              Estimator::ControlVariate, Estimator::AntitheticControl),
                                            ::testing::Values(90.0, 100.0, 130.0)));

TEST(MonteCarlo, ScalarAndSimdNormalsAgree) {
    Rng a(5), b(5);
    std::vector<double> za(1000), zb(1000), tmp;
    normals(a, za.data(), 1000, Math::Scalar, tmp);
    normals(b, zb.data(), 1000, Math::Simd, tmp);
    for (int i = 0; i < 1000; ++i) EXPECT_NEAR(za[static_cast<std::size_t>(i)], zb[static_cast<std::size_t>(i)], 1e-12);
}

TEST(MonteCarlo, GeometricAsianClosedFormMatchesSimulation) {
    // The Asian control variate is only as good as this formula.
    const GbmModel g{100, 100, 1, 0.05, 0.01, 0.3};
    const int dates = 12, n = 400'000;
    const double dt = g.expiry / dates, drift = (g.rate - g.div_yield - 0.5 * g.vol * g.vol) * dt, sd = g.vol * std::sqrt(dt);
    std::normal_distribution<double> N;
    std::mt19937_64 eng(5);
    double sum = 0, sum2 = 0;
    for (int i = 0; i < n; ++i) {
        double ls = std::log(g.spot), acc = 0;
        for (int k = 0; k < dates; ++k) acc += (ls += drift + sd * N(eng));
        const double y = std::exp(-g.rate * g.expiry) * std::max(std::exp(acc / dates) - g.strike, 0.0);
        sum += y, sum2 += y * y;
    }
    const double mean = sum / n, se = std::sqrt((sum2 / n - mean * mean) / n);
    EXPECT_NEAR(geometric_asian_call(g, dates), mean, 4 * se);
}

TEST(MonteCarlo, AsianEstimatorsAgree) {
    const GbmModel g{100, 100, 1, 0.05, 0.01, 0.3};
    Rng r1(3), r2(4);
    const McResult plain = mc_asian_call(g, 12, 400'000, Estimator::Plain, r1, Math::Simd);
    const McResult best = mc_asian_call(g, 12, 400'000, Estimator::AntitheticControl, r2, Math::Simd);
    EXPECT_NEAR(plain.price, best.price, 4 * plain.std_error);
    EXPECT_LT(best.std_error, plain.std_error / 10);
}

class Engine : public ::testing::TestWithParam<unsigned> {
protected:
    MarketData m{{100, 50}, {0.2, 0.4}, {0.0, 0.02}, 0.03};
    std::shared_ptr<EuropeanOption> call = std::make_shared<EuropeanOption>(0, OptionType::Call, 105, 0.5);
    std::shared_ptr<AmericanOption> put = std::make_shared<AmericanOption>(1, OptionType::Put, 55, 1.0);
    std::shared_ptr<Equity> stock = std::make_shared<Equity>(0);
};

TEST_P(Engine, SumsPositionsPerUnderlying) {
    std::vector<Position> book = {{call, 10}, {put, -4}, {stock, -3}, {call, 2.5}};
    const RiskReport r = RiskEngine(default_scenarios(), GetParam()).run(book, m);
    const Greeks c = call->value(100, 0.2, 0.03, 0.0), p = put->value(50, 0.4, 0.03, 0.02);
    EXPECT_NEAR(r.by_underlying[0].delta, 12.5 * c.delta - 3, 1e-9);
    EXPECT_NEAR(r.by_underlying[1].vega, -4 * p.vega, 1e-9);
    EXPECT_NEAR(r.total.price, 12.5 * c.price - 4 * p.price - 300, 1e-9);
}

TEST_P(Engine, ZeroShockHasZeroPnl) {
    std::vector<Position> book = {{call, 10}, {put, -4}, {stock, -3}};
    const RiskReport r = RiskEngine(default_scenarios(), GetParam()).run(book, m);
    ASSERT_EQ(r.scenarios.size(), 21u);
    for (std::size_t k = 0; k < r.scenarios.size(); ++k)
        if (r.scenarios[k].spot_rel == 0 && r.scenarios[k].vol_abs == 0) {
            EXPECT_NEAR(r.scenario_pnl[k], 0, 1e-9);
        }
}

TEST_P(Engine, SmallSpotShockMatchesDeltaGamma) {
    // Second-order Taylor expansion, on closed-form positions.
    std::vector<Position> book = {{call, 10}, {stock, -3}};
    const RiskReport r = RiskEngine({{0.001, 0}}, GetParam()).run(book, m);
    const double dS = 0.1;
    EXPECT_NEAR(r.scenario_pnl[0], r.total.delta * dS + 0.5 * r.total.gamma * dS * dS, 1e-4);
}

INSTANTIATE_TEST_SUITE_P(Threads, Engine, ::testing::Values(1u, 3u, 8u));

// An option at or past expiry is worth its exercise value, by every route.
TEST(Binomial, ExpiredOptionIsWorthItsExerciseValue) {
    for (double T : {0.0, -0.1}) {
        AmericanOption put(0, OptionType::Put, 100, T), call(0, OptionType::Call, 100, T);
        for (double S : {80.0, 100.0, 125.0}) {
            EXPECT_DOUBLE_EQ(put.price(S, 0.3, 0.05, 0.01), std::max(100 - S, 0.0));
            EXPECT_DOUBLE_EQ(call.price(S, 0.3, 0.05, 0.01), std::max(S - 100, 0.0));
            EXPECT_DOUBLE_EQ(put.value(S, 0.3, 0.05, 0.01).price, put.price(S, 0.3, 0.05, 0.01));
        }
    }
    MarketData m{{90}, {0.3}, {0.01}, 0.05};
    std::vector<Position> book{{std::make_shared<AmericanOption>(0, OptionType::Put, 100, 0.0), 2}};
    const RiskReport r = RiskEngine().run(book, m);
    ASSERT_EQ(r.scenarios.size(), r.scenario_pnl.size());
    for (std::size_t k = 0; k < r.scenarios.size(); ++k)
        EXPECT_NEAR(r.scenario_pnl[k], 2 * (std::max(100 - 90 * (1 + r.scenarios[k].spot_rel), 0.0) - 10), 1e-9);
}

// When volatility is small against the drift per step, the usual up
// probability leaves [0, 1] and the tree's values are meaningless.
TEST(Binomial, LowVolatilityStaysArbitrageFree) {
    for (double v : {1e-4, 1e-3, 0.005, 0.02})
        for (double r : {0.02, 0.10})
            for (double q : {0.0, 0.06})
                for (double K : {80.0, 97.0, 100.0, 103.0, 120.0}) {
                    SCOPED_TRACE(testing::Message() << "v " << v << " r " << r << " q " << q << " K " << K);
                    const double S = 100, T = 1;
                    for (OptionType t : {OptionType::Call, OptionType::Put}) {
                        const double euro = binomial_tree(t, false, S, K, T, r, q, v, 100).price;
                        EXPECT_NEAR(euro, black_scholes(t, S, K, T, r, q, v).price, 0.02);
                        const Greeks g = binomial_greeks(t, true, S, K, T, r, q, v, 100);
                        const double sign = t == OptionType::Call ? 1 : -1;
                        EXPECT_GE(g.price, std::max(sign * (S - K), 0.0) - 1e-9);
                        EXPECT_GE(g.price, euro - 1e-9);
                        EXPECT_LE(g.price, t == OptionType::Call ? S : K);
                        EXPECT_GE(sign * g.delta, -1e-6);
                        EXPECT_LE(sign * g.delta, 1 + 1e-6);
                        for (double x : {g.gamma, g.vega, g.theta, g.rho}) EXPECT_TRUE(std::isfinite(x));
                    }
                }
}

// Where the tree switches to its low-volatility form, the European Greeks still match the closed form.
TEST(Binomial, LowVolatilityGreeksMatchBlackScholes) {
    const double S = 100, T = 1, r = 0.10, q = 0, v = 0.02;
    const int steps = 20;  // drift per step 0.005 against 0.0045 of volatility
    for (double K : {107.0, 110.0, 113.0}) {
        const TreeResult t = binomial_tree(OptionType::Call, false, S, K, T, r, q, v, steps);
        const Greeks b = black_scholes(OptionType::Call, S, K, T, r, q, v);
        EXPECT_NEAR(t.price, b.price, 0.05) << K;
        EXPECT_NEAR(t.delta, b.delta, 0.05) << K;
        EXPECT_NEAR(t.gamma, b.gamma, 0.1 * b.gamma + 0.01) << K;
        EXPECT_NEAR(t.theta, b.theta, 0.1 * std::abs(b.theta)) << K;
    }
}

// value() and price() must be the same number at every volatility, and near the closed form where one exists.
TEST(Binomial, ValueAndPriceAgreeAcrossVolatilities) {
    const double S = 100, T = 1, q = 0;
    for (double r : {0.0, 0.02, 0.05, 0.10})
        for (double v = 0; v < 0.6; v += v < 0.05 ? 0.0005 : 0.01)
            for (double m : {-1.0, 0.0, 1.0}) {
                const double K = S * std::exp(r * T + m * v);
                SCOPED_TRACE(testing::Message() << "r " << r << " v " << v << " K " << K);
                for (OptionType t : {OptionType::Call, OptionType::Put}) {
                    const AmericanOption o(0, t, K, T);
                    EXPECT_DOUBLE_EQ(o.value(S, v, r, q).price, o.price(S, v, r, q));
                }
                // Without dividends the American call equals the European one.
                const double bs = black_scholes(OptionType::Call, S, K, T, r, q, v).price;
                EXPECT_NEAR(AmericanOption(0, OptionType::Call, K, T).price(S, v, r, q), bs, 0.02 * bs + 0.011);
            }
}

// An unchanged market is zero profit and loss, at volatilities down to zero.
TEST(RiskEngineLowVolatility, ZeroShockHasZeroPnl) {
    for (double v : {0.0, 0.0005, 0.005, 0.01, 0.012, 0.02, 0.05}) {
        const double K = 100 * std::exp(0.05);
        std::vector<Position> book{{std::make_shared<AmericanOption>(0, OptionType::Call, K, 1.0), 10},
                                   {std::make_shared<AmericanOption>(0, OptionType::Put, K, 1.0), 10},
                                   {std::make_shared<EuropeanOption>(0, OptionType::Call, K, 1.0), 10}};
        EXPECT_NEAR(RiskEngine({{0, 0}}).run(book, {{100}, {v}, {0}, 0.05}).scenario_pnl[0], 0, 1e-9) << v;
    }
}

// Exercised at once, a put is K - S: delta -1, no gamma, no theta.
TEST(Binomial, ImmediatelyExercisedPutAtLowVolatility) {
    for (double v : {0.0, 1e-4, 0.001, 0.003}) {
        const Greeks g = binomial_greeks(OptionType::Put, true, 99.95, 100, 1, 0.10, 0, v, 100);
        EXPECT_NEAR(g.price, 0.05, 1e-9) << v;
        EXPECT_NEAR(g.delta, -1, 1e-9) << v;
        EXPECT_NEAR(g.gamma, 0, 1e-9) << v;
        EXPECT_NEAR(g.theta, 0, 1e-9) << v;
    }
}

// Finite-difference values from Longstaff and Schwartz (2001), Table 1: K = 40, r = 6%, T = 1.
TEST(Binomial, AmericanPutMatchesPublishedValues) {
    const double cases[][3] = {{36, 0.2, 4.478}, {38, 0.2, 3.250}, {40, 0.2, 2.314}, {42, 0.2, 1.617}, {44, 0.2, 1.110},
                               {36, 0.4, 7.101}, {38, 0.4, 6.148}, {40, 0.4, 5.312}, {42, 0.4, 4.582}, {44, 0.4, 3.948}};
    for (const auto& c : cases)
        EXPECT_NEAR(binomial_tree(OptionType::Put, true, c[0], 40, 1, 0.06, 0, c[1], 2000).price, c[2], 0.01)
            << "S " << c[0] << " v " << c[1];
}

// With no volatility the closed form's Greeks are the limits of the formula.
TEST(BlackScholes, ZeroVolatilityGreeks) {
    for (OptionType t : {OptionType::Call, OptionType::Put})
        for (double K : {80.0, 120.0}) {
            const Greeks a = black_scholes(t, 100, K, 1.5, 0.05, 0.02, 0), b = black_scholes(t, 100, K, 1.5, 0.05, 0.02, 1e-5);
            EXPECT_NEAR(a.price, b.price, 1e-9);
            EXPECT_NEAR(a.delta, b.delta, 1e-9);
            EXPECT_NEAR(a.theta, b.theta, 1e-9);
            EXPECT_NEAR(a.rho, b.rho, 1e-9);
        }
}

// No budget is silently cut: antithetic runs round an odd one up to a whole pair.
TEST(MonteCarlo, UsesTheWholePathBudget) {
    const GbmModel g{100, 100, 1, 0.05, 0.01, 0.3};
    for (int paths : {1, 2, 3, 999, 1025, 10002, 10007})
        for (Estimator e : {Estimator::Plain, Estimator::Antithetic, Estimator::ControlVariate, Estimator::AntitheticControl}) {
            const bool anti = e == Estimator::Antithetic || e == Estimator::AntitheticControl;
            Rng a(1), b(1);
            const McResult x = mc_european_call(g, paths, e, a, Math::Simd), y = mc_asian_call(g, 12, paths, e, b, Math::Simd);
            EXPECT_EQ(x.paths, paths + (anti ? paths % 2 : 0));
            EXPECT_EQ(y.paths, x.paths);
            EXPECT_TRUE(std::isfinite(x.price) && std::isfinite(y.price));
        }
}
