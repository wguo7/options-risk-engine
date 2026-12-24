// Risk engine timing: price and full Greeks for every position, with and
// without a 21-scenario full revaluation, on random portfolios.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <thread>

#include "risk/portfolio.h"

using namespace risk;

// n positions over 100 underlyings: 10% stock, the rest options with random
// strikes (70% to 130% of spot) and expiries (1 week to 2 years and 1 week), of which
// `american_share` are American (binomial, 100 steps) and the rest European.
static std::vector<Position> make_book(std::size_t n, double american_share, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(0, 1);
    std::vector<Position> book;
    for (std::size_t i = 0; i < n; ++i) {
        const int u = static_cast<int>(rng() % 100);
        const double qty = std::round((U(rng) - 0.5) * 200);
        const double spot = 50 + u, strike = spot * (0.7 + 0.6 * U(rng)), expiry = 1.0 / 52 + 2 * U(rng);
        const OptionType t = U(rng) < 0.5 ? OptionType::Call : OptionType::Put;
        const double kind = U(rng);
        if (kind < 0.1) book.push_back({std::make_shared<Equity>(u), qty});
        else if (kind < 0.1 + 0.9 * american_share) book.push_back({std::make_shared<AmericanOption>(u, t, strike, expiry), qty});
        else book.push_back({std::make_shared<EuropeanOption>(u, t, strike, expiry), qty});
    }
    return book;
}

static MarketData make_market() {
    MarketData m;
    for (int u = 0; u < 100; ++u) {
        m.spot.push_back(50 + u);
        m.vol.push_back(0.15 + 0.005 * u);
        m.div_yield.push_back(0.01 * (u % 4));
    }
    m.rate = 0.04;
    return m;
}

static void time_it(const char* label, const std::vector<Position>& book, const MarketData& m, bool scenarios,
                    unsigned threads) {
    RiskEngine engine(scenarios ? default_scenarios() : std::vector<Shock>{}, threads);
    std::vector<double> ms;
    double checksum = 0;
    for (int rep = 0; rep < 21; ++rep) {
        auto t0 = std::chrono::steady_clock::now();
        RiskReport r = engine.run(book, m);
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        checksum += r.total.delta;
    }
    ms.erase(ms.begin());  // first run warms caches
    std::sort(ms.begin(), ms.end());
    std::printf("%-44s %7zu positions  %u thr  median %8.2f ms  max %8.2f ms  (delta %.1f)\n", label, book.size(),
                threads, ms[ms.size() / 2], ms.back(), checksum / 21);
}

// Accuracy of the 100-step tree the engine uses, against a 2,000-step tree,
// on the American options of a benchmark book.
static void tree_accuracy(const std::vector<Position>& book, const MarketData& m) {
    std::vector<double> dp, dpr, dd, dg, dv;
    for (const Position& pos : book) {
        auto* am = dynamic_cast<const AmericanOption*>(pos.instrument.get());
        if (!am || dp.size() >= 1000) continue;
        const int u = am->underlying();
        const auto uu = static_cast<std::size_t>(u);
        AmericanOption fine(u, am->type(), am->strike(), am->expiry(), 2000);
        const Greeks a = am->value(m.spot[uu], m.vol[uu], m.rate, m.div_yield[uu]);
        const Greeks b = fine.value(m.spot[uu], m.vol[uu], m.rate, m.div_yield[uu]);
        dp.push_back(std::abs(a.price - b.price));
        if (b.price > 0.05) dpr.push_back(std::abs(a.price - b.price) / b.price);
        dd.push_back(std::abs(a.delta - b.delta));
        dg.push_back(std::abs(a.gamma - b.gamma) / std::max(std::abs(b.gamma), 1e-3));
        dv.push_back(std::abs(a.vega - b.vega) / std::max(std::abs(b.vega), 1.0));
    }
    auto q = [](std::vector<double> v, double p) {
        std::sort(v.begin(), v.end());
        return v[static_cast<std::size_t>(p * static_cast<double>(v.size() - 1))];
    };
    std::printf("100-step vs 2000-step tree, %zu American options from the book: median / p95 / max abs error\n", dp.size());
    std::printf("  price            %.4f / %.4f / %.4f (spot 50 to 149)\n", q(dp, .5), q(dp, .95), q(dp, 1));
    std::printf("  price, relative  %.3f%% / %.3f%% / %.3f%% (options worth over 0.05, n=%zu)\n", 100 * q(dpr, .5),
                100 * q(dpr, .95), 100 * q(dpr, 1), dpr.size());
    std::printf("  delta            %.4f / %.4f / %.4f\n", q(dd, .5), q(dd, .95), q(dd, 1));
    std::printf("  gamma, relative  %.2f%% / %.2f%% / %.2f%%\n", 100 * q(dg, .5), 100 * q(dg, .95), 100 * q(dg, 1));
    std::printf("  vega, relative   %.2f%% / %.2f%% / %.2f%%\n", 100 * q(dv, .5), 100 * q(dv, .95), 100 * q(dv, 1));
}

int main() {
    const MarketData m = make_market();
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    std::printf("hardware threads: %u\n", hw);
    for (std::size_t n : {10'000ul, 100'000ul}) {
        const auto euro = make_book(n, 0.0, 1);
        for (unsigned th : {1u, hw}) {
            time_it("European + stock: price and Greeks", euro, m, false, th);
            time_it("European + stock: Greeks + 21 scenarios", euro, m, true, th);
        }
    }
    const auto mixed = make_book(10'000, 0.1, 2);
    const auto amer = make_book(10'000, 1.0, 3);
    tree_accuracy(amer, m);
    for (unsigned th : {1u, hw}) {
        time_it("10% of options American: Greeks", mixed, m, false, th);
        time_it("10% of options American: Greeks + 21 scen.", mixed, m, true, th);
        time_it("all options American: Greeks", amer, m, false, th);
        time_it("all options American: Greeks + 21 scen.", amer, m, true, th);
    }
}
