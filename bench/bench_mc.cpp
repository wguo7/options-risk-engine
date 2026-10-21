// Monte Carlo variance reduction at a fixed sample budget, measured directly:
// many independent estimates per estimator, each from the same number of
// simulated paths, and the variance of those estimates. Also the speed of the
// SIMD (vForce) path against the scalar one.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>

#include "risk/black_scholes.h"
#include "risk/monte_carlo.h"

using namespace risk;

struct Stats {
    double mean, var, us_per_estimate;
};

static Stats measure(const std::function<McResult(Rng&)>& estimate, int reps, std::uint64_t seed0) {
    double s = 0, s2 = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) {
        Rng rng(seed0 + static_cast<std::uint64_t>(i) * 7919);
        const double p = estimate(rng).price;
        s += p, s2 += p * p;
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    const double mean = s / reps;
    return {mean, (s2 / reps - mean * mean) * reps / (reps - 1), us};
}

static const char* name(Estimator e) {
    switch (e) {
        case Estimator::Plain: return "plain";
        case Estimator::Antithetic: return "antithetic";
        case Estimator::ControlVariate: return "control variate";
        case Estimator::AntitheticControl: return "antithetic + control";
    }
    return "";
}

static void table(const char* title, double reference, int paths, int reps,
                  const std::function<McResult(Rng&, Estimator, Math)>& f) {
    std::printf("\n%s; %d paths per estimate, %d estimates each; reference price %.5f\n", title, paths, reps, reference);
    std::printf("  %-22s %10s %10s %12s %10s %10s %12s\n", "estimator", "mean", "bias/SE", "variance", "reduction", "us/est",
                "efficiency");
    double base = 0, base_t = 0;
    for (Estimator e : {Estimator::Plain, Estimator::Antithetic, Estimator::ControlVariate, Estimator::AntitheticControl}) {
        Stats st = measure([&](Rng& r) { return f(r, e, Math::Simd); }, reps, 1000);
        if (e == Estimator::Plain) base = st.var, base_t = st.us_per_estimate;
        // bias/SE uses the standard error of the mean of all estimates.
        // Efficiency: plain's variance x time over this one's (higher is better).
        const double se = std::sqrt(st.var / reps);
        std::printf("  %-22s %10.5f %10.2f %12.3e %9.1f%% %10.1f %11.1fx\n", name(e), st.mean, (st.mean - reference) / se,
                    st.var, 100 * (1 - st.var / base), st.us_per_estimate, base * base_t / (st.var * st.us_per_estimate));
    }
    for (Estimator e : {Estimator::Plain, Estimator::AntitheticControl}) {
        Stats sc = measure([&](Rng& r) { return f(r, e, Math::Scalar); }, reps, 1000);
        Stats sv = measure([&](Rng& r) { return f(r, e, Math::Simd); }, reps, 1000);
        std::printf("  speed, %-20s scalar %.1f us, SIMD %.1f us per estimate: %.2fx\n", name(e), sc.us_per_estimate,
                    sv.us_per_estimate, sc.us_per_estimate / sv.us_per_estimate);
    }
}

int main() {
    const int paths = 10'000;
    for (double strike : {100.0, 130.0}) {
        const GbmModel g{100, strike, 1, 0.05, 0.01, 0.3};
        char title[96];
        std::snprintf(title, sizeof title, "European call, S=100 K=%.0f T=1 r=5%% q=1%% vol=30%%", strike);
        table(title, black_scholes(OptionType::Call, 100, strike, 1, 0.05, 0.01, 0.3).price, paths, 2000,
              [&](Rng& r, Estimator e, Math m) { return mc_european_call(g, paths, e, r, m); });
    }
    const GbmModel g{100, 100, 1, 0.05, 0.01, 0.3};
    Rng ref_rng(99);
    const McResult ref = mc_asian_call(g, 12, 20'000'000, Estimator::AntitheticControl, ref_rng, Math::Simd);
    std::printf("\nAsian reference: 20M paths, antithetic + control, %.5f +/- %.5f (1 SE)", ref.price, ref.std_error);
    table("Arithmetic Asian call, 12 monthly averaging dates, S=K=100 T=1 r=5% q=1% vol=30%", ref.price, paths, 500,
          [&](Rng& r, Estimator e, Math m) { return mc_asian_call(g, 12, paths, e, r, m); });
}
