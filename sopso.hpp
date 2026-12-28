
#pragma once

#include "types.hpp"
#include <functional>
#include <limits>
struct Particle {
    Vec x, v, pbest;
    f64 f, pf;          // fitness, personal fintess
    i32 ul = 0, ug = 0; // update local, update global
    W3 wx, wv, wpbest;  // weight position, velocity, personal best
    f64 delta = 0, wpf = std::numeric_limits<f64>::infinity();
};

f64 sopso(const std::function<f64(const Vec &)> &eval, i32 D, f64 xmin, f64 xmax, i32 np, i32 N, u32 seed);
f64 lshade_sopso(const std::function<f64(const Vec &)> &eval, i32 D, f64 xmin, f64 xmax, i32 np, i32 N, u32 seed);
