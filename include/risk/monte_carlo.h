#pragma once
// Monte Carlo pricing under geometric Brownian motion, with antithetic
// sampling and control variates to cut the estimator's variance.
//
// Paths are simulated in batches so the math runs over arrays. On Apple
// platforms the array functions are vForce (vvlog, vvexp, vvsincos,
// vvsqrt in Accelerate), which use SIMD instructions; the remaining loops are
// plain arithmetic. A scalar mode runs the same algorithm with
// std::log, std::exp and friends, for comparison.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <vector>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#endif

#include "risk/black_scholes.h"

namespace risk {

// xoshiro256** (Blackman and Vigna): fast, and good enough for simulation.
class Rng {
public:
    explicit Rng(std::uint64_t seed) {
        for (auto& w : s_) w = seed = splitmix(seed);
    }
    std::uint64_t next() {
        const std::uint64_t out = rotl(s_[1] * 5, 7) * 9, t = s_[1] << 17;
        s_[2] ^= s_[0], s_[3] ^= s_[1], s_[1] ^= s_[2], s_[0] ^= s_[3], s_[2] ^= t, s_[3] = rotl(s_[3], 45);
        return out;
    }
    // Uniform in (0, 1], so log(u) is finite.
    double uniform() { return (static_cast<double>(next() >> 11) + 1) * 0x1.0p-53; }

private:
    static std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    static std::uint64_t splitmix(std::uint64_t x) {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }
    std::uint64_t s_[4];
};

enum class Math { Scalar, Simd };

// Array math: out = f(in), elementwise.
inline void array_exp(const double* in, double* out, int n, [[maybe_unused]] Math m) {
#if defined(__APPLE__)
    if (m == Math::Simd) return vvexp(out, in, &n);
#endif
    for (int i = 0; i < n; ++i) out[i] = std::exp(in[i]);
}

// Fills z[0..n) (n even) with standard normals by the Box-Muller transform.
inline void normals(Rng& rng, double* z, int n, [[maybe_unused]] Math m, std::vector<double>& tmp) {
    const int h = n / 2;
    tmp.resize(static_cast<std::size_t>(2 * h));
    double *u1 = tmp.data(), *u2 = tmp.data() + h;
    for (int i = 0; i < h; ++i) u1[i] = rng.uniform(), u2[i] = rng.uniform() * (2 * std::numbers::pi);
#if defined(__APPLE__)
    if (m == Math::Simd) {
        vvlog(u1, u1, &h);
        for (int i = 0; i < h; ++i) u1[i] *= -2;
        vvsqrt(u1, u1, &h);
        vvsincos(z + h, z, u2, &h);  // z[0..h) = cos, z[h..n) = sin
        for (int i = 0; i < h; ++i) z[i] *= u1[i], z[h + i] *= u1[i];
        return;
    }
#endif
    for (int i = 0; i < h; ++i) {
        const double r = std::sqrt(-2 * std::log(u1[i]));
        z[i] = r * std::cos(u2[i]);
        z[h + i] = r * std::sin(u2[i]);
    }
}

enum class Estimator { Plain, Antithetic, ControlVariate, AntitheticControl };

struct McResult {
    double price;
    double std_error;  // from the sample, for this one estimate
    int paths;         // simulated paths used
};

// One Monte Carlo estimate from `paths` simulated paths (the sample budget, at
// least 1). Antithetic estimators draw paths/2 normal vectors and use each one
// twice, as z and -z, so an odd budget is rounded up by one path. Control variates use a quantity with a known mean that
// moves with the payoff, with the regression coefficient fitted on the same
// sample.
struct GbmModel {
    double spot, strike, expiry, rate, div_yield, vol;
};

// Plain European call. Control variate: the discounted terminal spot, whose
// mean is spot * exp(-div_yield * expiry).
inline McResult mc_european_call(const GbmModel& g, int paths, Estimator est, Rng& rng, Math m) {
    const bool anti = est == Estimator::Antithetic || est == Estimator::AntitheticControl;
    const bool cv = est == Estimator::ControlVariate || est == Estimator::AntitheticControl;
    const double drift = (g.rate - g.div_yield - 0.5 * g.vol * g.vol) * g.expiry, sd = g.vol * std::sqrt(g.expiry);
    const double disc = std::exp(-g.rate * g.expiry), control_mean = g.spot * std::exp(-g.div_yield * g.expiry);
    constexpr int kBatch = 1024;
    std::vector<double> z(kBatch), x(2 * kBatch), st(2 * kBatch), tmp;
    // Per sample (a path, or an antithetic pair averaged): payoff y and control c.
    double sy = 0, sc = 0, syy = 0, scc = 0, syc = 0;
    long samples = 0;
    for (int done = 0; done < paths;) {
        const int k = std::min(kBatch, anti ? (paths - done + 1) / 2 : paths - done);  // samples this batch
        normals(rng, z.data(), k + k % 2, m, tmp);  // drawn in pairs
        const int nx = anti ? 2 * k : k;
        for (int i = 0; i < k; ++i) x[static_cast<std::size_t>(i)] = drift + sd * z[static_cast<std::size_t>(i)];
        if (anti)
            for (int i = 0; i < k; ++i) x[static_cast<std::size_t>(k + i)] = drift - sd * z[static_cast<std::size_t>(i)];
        array_exp(x.data(), st.data(), nx, m);
        for (int i = 0; i < k; ++i) {
            const auto a = static_cast<std::size_t>(i);
            double y = disc * std::max(g.spot * st[a] - g.strike, 0.0), c = disc * g.spot * st[a];
            if (anti) {
                const auto b = static_cast<std::size_t>(k + i);
                y = 0.5 * (y + disc * std::max(g.spot * st[b] - g.strike, 0.0));
                c = 0.5 * (c + disc * g.spot * st[b]);
            }
            sy += y, sc += c, syy += y * y, scc += c * c, syc += y * c;
        }
        samples += k;
        done += nx;
    }
    const int used = static_cast<int>(anti ? 2 * samples : samples);
    const double n = static_cast<double>(samples), my = sy / n, mc = sc / n;
    const double vy = syy / n - my * my, vc = scc / n - mc * mc, cov = syc / n - my * mc;
    if (!cv) return {my, std::sqrt(std::max(vy, 0.0) / n), used};
    const double beta = vc > 0 ? cov / vc : 0;
    return {my - beta * (mc - control_mean), std::sqrt(std::max(vy - beta * cov, 0.0) / n), used};
}

// Discretely monitored arithmetic-average Asian call, averaging the spot on
// `dates` equally spaced dates. It has no closed form. Control variate: the
// geometric-average Asian call on the same path, which has one.
inline double geometric_asian_call(const GbmModel& g, int dates) {
    const double m = dates, T = g.expiry, v = g.vol;
    const double mu = std::log(g.spot) + (g.rate - g.div_yield - 0.5 * v * v) * T * (m + 1) / (2 * m);
    const double sig = v * std::sqrt(T * (m + 1) * (2 * m + 1) / (6 * m * m));
    const double d2 = (mu - std::log(g.strike)) / sig, d1 = d2 + sig;
    return std::exp(-g.rate * T) * (std::exp(mu + 0.5 * sig * sig) * norm_cdf(d1) - g.strike * norm_cdf(d2));
}

inline McResult mc_asian_call(const GbmModel& g, int dates, int paths, Estimator est, Rng& rng, Math m) {
    const bool anti = est == Estimator::Antithetic || est == Estimator::AntitheticControl;
    const bool cv = est == Estimator::ControlVariate || est == Estimator::AntitheticControl;
    const double dt = g.expiry / dates, drift = (g.rate - g.div_yield - 0.5 * g.vol * g.vol) * dt;
    const double sd = g.vol * std::sqrt(dt), disc = std::exp(-g.rate * g.expiry);
    const double control_mean = geometric_asian_call(g, dates), log_s0 = std::log(g.spot);
    constexpr int kBatch = 512;
    std::vector<double> z(kBatch), logs(2 * kBatch), s(2 * kBatch), arith(2 * kBatch), geo(2 * kBatch), tmp;
    double sy = 0, sc = 0, syy = 0, scc = 0, syc = 0;
    long samples = 0;
    for (int done = 0; done < paths;) {
        const int k = std::min(kBatch, anti ? (paths - done + 1) / 2 : paths - done);
        const int nx = anti ? 2 * k : k;
        std::fill(logs.begin(), logs.begin() + nx, log_s0);
        std::fill(arith.begin(), arith.begin() + nx, 0.0);
        std::fill(geo.begin(), geo.begin() + nx, 0.0);
        for (int step = 0; step < dates; ++step) {
            normals(rng, z.data(), k + k % 2, m, tmp);  // drawn in pairs
            for (int i = 0; i < k; ++i) logs[static_cast<std::size_t>(i)] += drift + sd * z[static_cast<std::size_t>(i)];
            if (anti)
                for (int i = 0; i < k; ++i)
                    logs[static_cast<std::size_t>(k + i)] += drift - sd * z[static_cast<std::size_t>(i)];
            array_exp(logs.data(), s.data(), nx, m);
            for (int i = 0; i < nx; ++i) {
                const auto a = static_cast<std::size_t>(i);
                arith[a] += s[a];
                geo[a] += logs[a];
            }
        }
        for (int i = 0; i < nx; ++i) geo[static_cast<std::size_t>(i)] /= dates;
        array_exp(geo.data(), geo.data(), nx, m);
        for (int i = 0; i < k; ++i) {
            const auto a = static_cast<std::size_t>(i);
            double y = disc * std::max(arith[a] / dates - g.strike, 0.0), c = disc * std::max(geo[a] - g.strike, 0.0);
            if (anti) {
                const auto b = static_cast<std::size_t>(k + i);
                y = 0.5 * (y + disc * std::max(arith[b] / dates - g.strike, 0.0));
                c = 0.5 * (c + disc * std::max(geo[b] - g.strike, 0.0));
            }
            sy += y, sc += c, syy += y * y, scc += c * c, syc += y * c;
        }
        samples += k;
        done += nx;
    }
    const int used = static_cast<int>(anti ? 2 * samples : samples);
    const double n = static_cast<double>(samples), my = sy / n, mc = sc / n;
    const double vy = syy / n - my * my, vc = scc / n - mc * mc, cov = syc / n - my * mc;
    if (!cv) return {my, std::sqrt(std::max(vy, 0.0) / n), used};
    const double beta = vc > 0 ? cov / vc : 0;
    return {my - beta * (mc - control_mean), std::sqrt(std::max(vy - beta * cov, 0.0) / n), used};
}

}  // namespace risk
