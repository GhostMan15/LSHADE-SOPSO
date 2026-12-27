#include "sopso.hpp"
#include "types.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

// test fast pow variable delcaration
f64 *OShift = nullptr, *M = nullptr, *y = nullptr, *z = nullptr, *x_bound = nullptr;
i32 ini_flag = 0, n_flag = 0, func_flag = 0, *SS = nullptr;
/* The suite keeps scratch buffers and a "loaded" flag in globals, so every
 * thread needs its own copy.
 */
#pragma omp threadprivate(OShift, M, y, z, x_bound, ini_flag, n_flag, func_flag, SS)

void cec17_test_func(f64 *x, f64 *f, i32 nx, i32 mx, i32 func_num);

static bool parseFuncs(const char *s, i32 &first, i32 &last) {
    if (!std::strcmp(s, "all")) {
        first = 1;
        last = 30;
        return true;
    }
    i32 a, b;
    if (std::sscanf(s, "%d-%d", &a, &b) == 2) {
        first = a;
        last = b;
    } else if (std::sscanf(s, "%d", &a) == 1) {
        first = last = a;
    } else {
        return false;
    }
    return first >= 1 && last <= 30 && first <= last;
}

i32 main(i32 argc, char **argv) {
    i32 first = 1, last = 30;
    if (argc < 2 || (argc > 2 && !parseFuncs(argv[2], first, last))) {
        std::printf("usage: %s <D: 2,10,20,30,50,100> [all | N | A-B] [runs] [np]\n", argv[0]);
        return 1;
    }
    const i32 D = std::atoi(argv[1]);
    const i32 runs = argc > 3 ? std::atoi(argv[3]) : 51;
    const i32 np = argc > 4 ? std::atoi(argv[4]) : 100;
    const i64 maxFE = 10000L * D;                   // CEC17 budget
    const i32 iters = static_cast<i32>(maxFE / np); // np * iters = maxFE

    char name[64];
    // std::snpri32f(name, sizeof name, "results/sopso_D%d_runs.csv", D);
    // FILE *fr = std::fopen(name, "w");
    std::snprintf(name, sizeof name, "results/sopso_D%d_summary.csv", D);
    FILE *fs = std::fopen(name, "w");
    if (!fs) {
        std::printf("cannot write output files\n");
        return 1;
    }
    //  std::fpri32f(fr, "func,run,seed,error,seconds\n");
    std::fprintf(fs, "func,best,median,mean,worst,std,mean_seconds\n");

    i32 fnum = 0;
    f64 totalSec = 0;
    for (fnum = first; fnum <= last; ++fnum) {
        // The CEC17 code has no data for these at D=2 and would crash.
        if (D == 2 && ((fnum >= 17 && fnum <= 22) || fnum == 29 || fnum == 30)) {
            std::printf("F%-2d skipped (not defined for D=2)\n", fnum);
            continue;
        }
        std::vector<f64> err(runs), secs(runs);

        // Each run is independent, so runs are spread over the threads.
        // Results go i32o slot r, so no two threads touch the same data.
        // #pragma omp parallel for schedule(dynamic)
        for (i32 r = 0; r < runs; ++r) {
            Vec buf(D); // per-run, so per-thread
            f64 fbuf = 0;
            auto objective = [&](const Vec &x) {
                buf = x; // the suite wants f64*
                cec17_test_func(buf.data(), &fbuf, D, 1, fnum);
                return fbuf;
            };
            auto t0 = std::chrono::steady_clock::now();
            f64 best = sopso(objective, D, -100.0, 100.0, np, iters, 1000 + r);
            secs[r] = std::chrono::duration<f64>(std::chrono::steady_clock::now() - t0).count();
            totalSec += secs[r];
            err[r] = best - 100.0 * fnum; // CEC reports the error
        }

        // Written after the loop, in run order, from one thread.
        /* for (i32 r = 0; r < runs; ++r) {
             totalSec += secs[r];
             std::fprintf(fr, "%d,%d,%u,%.10e,%.3f\n", fnum, r + 1, 1000u + r, err[r], secs[r]);
         }
         std::fflush(fr);*/
        std::sort(err.begin(), err.end());
        const f64 mean = std::accumulate(err.begin(), err.end(), 0.0) / runs;
        f64 var = 0;
        for (f64 e : err) {
            var += (e - mean) * (e - mean);
        }
        const f64 sd = std::sqrt(var / runs);
        std::fprintf(fs, "%d,%.10e,%.10e,%.10e,%.10e,%.10e,%.3f\n", fnum, err.front(), err[runs / 2], mean, err.back(),
                     sd, totalSec / runs);
        std::fflush(fs);
        /*std::pri32f("F%-2d  best %.4e  median %.4e  mean %.4e  worst %.4e  std %.4e  (%.1fs/run)\n", fnum,
        err.front(), err[runs / 2], mean, err.back(), sd, totalSec / runs); std::fflush(stdout);*/
    }
    // std::fclose(fr);
    std::fclose(fs);
}
