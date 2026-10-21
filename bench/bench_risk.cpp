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
// strikes (70% to 130% of spot) and expiries (1 week to 2 years), of which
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
    for (unsigned th : {1u, hw}) {
        time_it("10% of options American: Greeks", mixed, m, false, th);
        time_it("10% of options American: Greeks + 21 scen.", mixed, m, true, th);
        time_it("all options American: Greeks", amer, m, false, th);
        time_it("all options American: Greeks + 21 scen.", amer, m, true, th);
    }
}
