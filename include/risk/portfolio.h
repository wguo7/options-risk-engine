#pragma once
// Instruments, positions, market data, and the risk engine that values a
// portfolio, aggregates its Greeks per underlying, and fully revalues it under
// a grid of spot and volatility shocks.

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "risk/binomial.h"
#include "risk/black_scholes.h"

namespace risk {

// Market state for each underlying, indexed by underlying id.
struct MarketData {
    std::vector<double> spot, vol, div_yield;
    double rate = 0;
};

// A shock applied to every underlying at once: relative spot move and an
// absolute change in volatility.
struct Shock {
    double spot_rel = 0;
    double vol_abs = 0;
};

// Something that can value itself, with Greeks, from the state of its one
// underlying.
class Instrument {
public:
    explicit Instrument(int underlying) : underlying_(underlying) {}
    virtual ~Instrument() = default;
    int underlying() const { return underlying_; }
    // Price and Greeks.
    virtual Greeks value(double spot, double vol, double rate, double div_yield) const = 0;
    // Price only, for scenario revaluation; instruments override it when that is cheaper.
    virtual double price(double spot, double vol, double rate, double div_yield) const {
        return value(spot, vol, rate, div_yield).price;
    }
    virtual std::string describe() const = 0;

private:
    int underlying_;
};

class Equity final : public Instrument {
public:
    using Instrument::Instrument;
    Greeks value(double spot, double, double, double) const override {
        Greeks g;
        g.price = spot;
        g.delta = 1;
        return g;
    }
    std::string describe() const override { return "equity #" + std::to_string(underlying()); }
};

class EuropeanOption final : public Instrument {
public:
    EuropeanOption(int underlying, OptionType type, double strike, double expiry_years)
        : Instrument(underlying), type_(type), strike_(strike), expiry_(expiry_years) {}
    Greeks value(double spot, double vol, double rate, double div_yield) const override {
        return black_scholes(type_, spot, strike_, expiry_, rate, div_yield, vol);
    }
    std::string describe() const override {
        return std::string(type_ == OptionType::Call ? "call" : "put") + " #" + std::to_string(underlying()) + " K=" +
               std::to_string(strike_) + " T=" + std::to_string(expiry_);
    }

private:
    OptionType type_;
    double strike_, expiry_;
};

// Early exercise allowed: priced on a binomial tree.
class AmericanOption final : public Instrument {
public:
    AmericanOption(int underlying, OptionType type, double strike, double expiry_years, int steps = 100)
        : Instrument(underlying), type_(type), strike_(strike), expiry_(expiry_years), steps_(steps) {}
    Greeks value(double spot, double vol, double rate, double div_yield) const override {
        return binomial_greeks(type_, true, spot, strike_, expiry_, rate, div_yield, vol, steps_);
    }
    double price(double spot, double vol, double rate, double div_yield) const override {
        return binomial_tree(type_, true, spot, strike_, expiry_, rate, div_yield, vol, steps_).price;
    }
    OptionType type() const { return type_; }
    double strike() const { return strike_; }
    double expiry() const { return expiry_; }
    std::string describe() const override {
        return std::string("American ") + (type_ == OptionType::Call ? "call" : "put") + " #" +
               std::to_string(underlying()) + " K=" + std::to_string(strike_) + " T=" + std::to_string(expiry_);
    }

private:
    OptionType type_;
    double strike_, expiry_;
    int steps_;
};

struct Position {
    std::shared_ptr<const Instrument> instrument;
    double quantity;  // signed: negative is short
};

struct RiskReport {
    Greeks total;                      // portfolio value and Greeks, summed over positions
    std::vector<Greeks> by_underlying;  // the same, per underlying
    std::vector<Shock> scenarios;
    std::vector<double> scenario_pnl;  // full revaluation P&L for each scenario
    double worst_pnl() const { return scenario_pnl.empty() ? 0 : *std::min_element(scenario_pnl.begin(), scenario_pnl.end()); }
};

// The default grid: spot -10% to +10% times vol -5 to +5 points (21 scenarios).
inline std::vector<Shock> default_scenarios() {
    std::vector<Shock> out;
    for (double s : {-0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10})
        for (double v : {-0.05, 0.0, 0.05}) out.push_back({s, v});
    return out;
}

class RiskEngine {
public:
    explicit RiskEngine(std::vector<Shock> scenarios = default_scenarios(), unsigned threads = 1)
        : scenarios_(std::move(scenarios)), threads_(std::max(1u, threads)) {}

    RiskReport run(const std::vector<Position>& book, const MarketData& m) const {
        const std::size_t nu = m.spot.size(), ns = scenarios_.size();
        // Each worker fills its own partial sums over a contiguous slice of
        // positions; slices are merged at the end, so no locks or atomics.
        struct Partial {
            std::vector<Greeks> by_underlying;
            std::vector<double> scenario_value;
        };
        std::vector<Partial> parts(threads_, Partial{std::vector<Greeks>(nu), std::vector<double>(ns)});
        auto work = [&](unsigned t) {
            Partial& p = parts[t];
            const std::size_t lo = book.size() * t / threads_, hi = book.size() * (t + 1) / threads_;
            for (std::size_t i = lo; i < hi; ++i) {
                const Position& pos = book[i];
                const int u = pos.instrument->underlying();
                const double S = m.spot[u], v = m.vol[u], q = m.div_yield[u];
                p.by_underlying[u] += pos.instrument->value(S, v, m.rate, q) * pos.quantity;
                for (std::size_t k = 0; k < ns; ++k) {
                    const Shock& sh = scenarios_[k];
                    const double vs = std::max(v + sh.vol_abs, 1e-4);
                    p.scenario_value[k] += pos.instrument->price(S * (1 + sh.spot_rel), vs, m.rate, q) * pos.quantity;
                }
            }
        };
        if (threads_ == 1) {
            work(0);
        } else {
            std::vector<std::thread> pool;
            for (unsigned t = 0; t < threads_; ++t) pool.emplace_back(work, t);
            for (auto& th : pool) th.join();
        }

        RiskReport r;
        r.by_underlying.assign(nu, Greeks{});
        r.scenarios = scenarios_;
        r.scenario_pnl.assign(ns, 0);
        for (const Partial& p : parts) {
            for (std::size_t u = 0; u < nu; ++u) r.by_underlying[u] += p.by_underlying[u];
            for (std::size_t k = 0; k < ns; ++k) r.scenario_pnl[k] += p.scenario_value[k];
        }
        for (const Greeks& g : r.by_underlying) r.total += g;
        for (double& v : r.scenario_pnl) v -= r.total.price;
        return r;
    }

private:
    std::vector<Shock> scenarios_;
    unsigned threads_;
};

}  // namespace risk
