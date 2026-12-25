// src/models/mistral5/routed_split_test.cpp - the split of a routed read's experts between the link and the CPU pool, and the reads it
// pays for on a slow and on a fast link (routed_split.hpp).
#include "models/mistral5/routed_split.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace basalt::models::mistral5;

namespace {
int failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }
}  // namespace

int main() {
    // a job of eight rows costs one unit; one row costs the weights' read and an eighth of the rows' half
    check(near(routed_units(8, 8), 1.0), "a full job is one unit");
    check(near(routed_units(1, 8), 0.5625), "one row pays the whole read");
    check(near(routed_units(9, 8), 1.5625), "a ninth row opens a second job");

    const std::vector<int> rows = {4, 80, 1, 24, 0, 2};
    const std::vector<int> order = {1, 3, 0, 5, 2};
    const auto total = [&] {
        double u = 0;
        for (int e : order) u += routed_units(rows[(size_t) e], 8);
        return u;
    }();

    const RoutedSplit none = routed_split(order, rows, 0, 8, 1.0, 1.0);
    check(none.copies == 0 && none.pool_rows == 111 && near(none.pool_units, total), "no staging: the pool takes every row");
    check(routed_split(order, rows, 8, 8, 1000.0, 1.0).copies == 0, "a slow link: nothing is copied in");

    const RoutedSplit all = routed_split(order, rows, 8, 8, 0.0, 1.0);
    check(all.copies == 5 && all.pool_rows == 0 && std::fabs(all.pool_units) < 1e-9, "a free link takes every expert");
    check(routed_split(order, rows, 2, 8, 0.0, 1.0).copies == 2, "never more copies than the staging holds");

    // the busiest experts go first, and neither side waits long for the other: one more copy would end after the pool
    for (double copy_ms : {0.2, 0.5, 1.0, 2.0, 4.0}) {
        const RoutedSplit s = routed_split(order, rows, 8, 8, copy_ms, 1.0);
        double units = 0;
        int left = 0;
        for (size_t i = (size_t) s.copies; i < order.size(); ++i) {
            units += routed_units(rows[(size_t) order[i]], 8);
            left += rows[(size_t) order[i]];
        }
        check(left == s.pool_rows && std::fabs(units - s.pool_units) < 1e-9, "the pool's share is what is not copied in");
        check(s.copies == (int) order.size() || (s.copies + 1) * copy_ms > s.pool_units, "one more copy would end after the pool");
    }
    check(routed_split({}, rows, 8, 8, 1.0, 1.0).copies == 0, "no expert off the card");

    // the expected split follows the choices seen: even before the first read, then the busy experts' rows
    constexpr int NE = 512, K = 10, JOB = 8;
    const std::vector<uint8_t> off(NE, 1);
    RoutedChoices seen;
    seen.open(1, NE, K);
    const int even = seen.expect(0, off.data(), 1024, 0, JOB, 1, 1).pool_rows;
    check(std::abs(even - 1024 * K) < NE, "even choices add up to every row's");
    check(std::abs(seen.expect(0, off.data(), 16, 0, JOB, 1, 1).pool_rows - 16 * K) <= 1, "and so do those of a few rows");
    std::vector<int> busy(NE, 0);
    for (int e = 0; e < 40; ++e) busy[(size_t) e] = 4096 * K / 40;
    const double before = seen.expect(0, off.data(), 4096, 256, JOB, 0.5, 0.07).pool_units;
    seen.saw(0, busy, 4096);
    check(seen.expect(0, off.data(), 4096, 256, JOB, 0.5, 0.07).pool_units < 0.5 * before, "choices that fall on few experts leave the pool little");
    check(seen.expected(0, 3, 512) > 512 * K / 50.0 && seen.expected(0, 200, 512) == 0, "the rows expected to choose an expert follow the reads before");
    std::vector<uint8_t> held = off;
    for (int e = 0; e < 40; ++e) held[(size_t) e] = 0;
    check(seen.expect(0, held.data(), 4096, 256, JOB, 0.5, 0.07).pool_rows < 4096 * K / 20, "experts on the card are not counted");

    // a layer of a card with a slow link and most experts off it, and of one with a fast link and fewer off it
    const auto pays = [&](int n, double copy_ms, int n_off, double card_ms_a_row) {
        RoutedChoices c;
        c.open(1, NE, K);
        std::vector<uint8_t> o(NE, 0);
        std::fill(o.begin(), o.begin() + n_off, (uint8_t) 1);
        const RoutedSplit s = c.expect(0, o.data(), n, 256, JOB, copy_ms, 0.07);
        return routed_pays(std::max(s.copies * copy_ms, s.pool_units * 0.07), card_ms_a_row < 0 ? -1 : card_ms_a_row * n, n_off * copy_ms);
    };
    check(pays(1024, 0.48, 446, -1), "slow link: a short read pays before anything is measured");
    check(pays(4096, 0.48, 446, 0.0045), "slow link: a longer one once the card's time is known");
    check(!pays(16384, 0.068, 292, -1), "fast link: a full chunk is not tried unmeasured");
    check(!pays(16384, 0.068, 292, 0.002), "fast link: nor when the card's time is known");
    check(pays(256, 0.068, 292, 0.002), "fast link: a short read still pays");
    check(!pays(512, 0.068, 292, -1) && pays(512, 0.068, 292, 292 * 0.068 / 4096), "fast link: the time of a longer pass is enough to try one");
    check(!routed_pays(0, 5, 5), "the card's own work outlasts the copies: never");

    if (failures) return 1;
    std::printf("mistral5 routed split: ok\n");
    return 0;
}
