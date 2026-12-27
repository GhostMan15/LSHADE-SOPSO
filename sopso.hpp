// SOPSO (Schoene, Ludwig, Spiteri). Equation numbers refer to the paper.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <random>
#include <vector>

using Vec = std::vector<double>;
using W3 = std::array<double, 3>; // (w, c1, c2)

struct Particle {
    Vec x, v, pbest;
    double f, pf;       // fitness, personal fintess
    int ul = 0, ug = 0; // assumption: counted over the whole run
    W3 wx, wv, wpbest;  // weight position, velocity, personal best
    double delta = 0, wpf = std::numeric_limits<double>::infinity();
};

static std::mt19937_64 rng;
static double uni(double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); }

// Correcting iterations (7): step back along the path, then clamp.
static double correct(double x, double v, double lo, double hi, double alpha) {
    for (int k = 0; k < 4 && (x < lo || x > hi); ++k) {
        v *= alpha;
        x -= v;
    }
    return std::clamp(x, lo, hi);
}

inline double sopso(const std::function<double(const Vec &)> &eval, int D, double xmin, double xmax, int np, int N,
             unsigned seed) {
    rng.seed(seed);
    // Table  II paramter settings=================================================
    /* [0] = interia weight (for search space velocity weights)
     * [1] = pbest weight
     * [2] = gbest weight
     */
    const W3 lo{-0.5, -1.0, -1.0}, hi{2.0, 4.2, 4.2};      // search space
    const W3 initLo{0.4, 0.5, 0.5}, initHi{0.9, 2.5, 2.5}; // initialization
    const W3 reLo{0.5, 0.6, 0.6}, reHi{0.8, 2.4, 2.4};     // reinitialization
    const double wl = 1, wg = 6, mutRate = 0.33;
    const int resetEvery = 50;
    //==============================================================================
    std::vector<Particle> s(np);
    Vec g;
    double gf = std::numeric_limits<double>::infinity();
    for (auto &p : s) {
        p.x.resize(D);
        p.v.resize(D);
        for (int d = 0; d < D; ++d) {
            p.x[d] = uni(xmin, xmax);
            p.v[d] = uni(xmin, xmax);
        }
        p.f = p.pf = eval(p.x);
        p.pbest = p.x;
        if (p.pf < gf) {
            gf = p.pf;
            g = p.x;
        }
        for (int k = 0; k < 3; ++k) {
            p.wx[k] = uni(initLo[k], initHi[k]);
            // 0.5 is correction factor
            double r = 0.5 * (initHi[k] - initLo[k]); // assumption
            p.wv[k] = uni(-r, r);
        }
        p.wpbest = p.wx;
    }

    W3 wgbest = s[0].wx;
    double wgf = std::numeric_limits<double>::infinity();

    for (int n = 1; n < N; ++n) {
        // Move particles, Eq. (8) and (1a)
        const Vec gOld = g;
        for (auto &p : s) {
            for (int d = 0; d < D; ++d) {
                p.v[d] = p.wx[0] * p.v[d] + p.wx[1] * uni(0, 1) * (p.pbest[d] - p.x[d]) +
                         p.wx[2] * uni(0, 1) * (gOld[d] - p.x[d]);
                p.x[d] = correct(p.x[d] + p.v[d], p.v[d], xmin, xmax, 0.54);
            }
            const double fnew = eval(p.x);
            p.delta = fnew - p.f; // (10b)
            p.f = fnew;
            if (fnew < p.pf) {
                p.pf = fnew;
                p.pbest = p.x;
                ++p.ul;
            }
            if (fnew < gf) {
                gf = fnew;
                g = p.x;
                ++p.ug;
            }
        }

        // Score the weights, Eq. (9), (10a), (10c). Lower is better.
        double sigma = 0;

        for (const auto &p : s) {
            if (p.delta < 0) {
                sigma -= p.delta;
            }
        }
        if (sigma == 0) {
            sigma = 1;
        }

        Vec score(np);
        for (int i = 0; i < np; ++i) {
            Particle &p = s[i];
            score[i] = p.delta / sigma * (1 + wl * p.ul + wg * p.ug);
            if (score[i] < p.wpf) {
                p.wpf = score[i];
                p.wpbest = p.wx;
            }
        }
        for (const auto &p : s)
            if (p.wpf < wgf) {
                wgf = p.wpf;
                wgbest = p.wpbest;
            }

        if (n % resetEvery == 0) { // forget old best weights
            wgf = std::numeric_limits<double>::infinity();
            for (int i = 0; i < np; ++i) {
                s[i].wpf = score[i];
                s[i].wpbest = s[i].wx;
                if (score[i] < wgf) {
                    wgf = score[i];
                    wgbest = s[i].wx;
                }
            }
        }

        // One inner PSO step on the weights, Eq. (11), or mutation
        const double t = double(n) / (N - 1);
        const double w = 0.9 - 0.5 * t, c1 = 2.5 - 2.0 * t, c2 = 0.5 + 2.0 * t;
        for (auto &p : s) {
            const bool mutate = uni(0, 1) < mutRate;
            for (int k = 0; k < 3; ++k) {
                if (mutate) {
                    p.wx[k] = uni(reLo[k], reHi[k]);
                    continue;
                }
                p.wv[k] =
                    w * p.wv[k] + c1 * uni(0, 1) * (p.wpbest[k] - p.wx[k]) + c2 * uni(0, 1) * (wgbest[k] - p.wx[k]);
                p.wx[k] = correct(p.wx[k] + p.wv[k], p.wv[k], lo[k], hi[k], 0.5);
            }
        }
    }
    return gf;
}
