// tests/models/qwen4exp/serve/indexer_keys_test.cpp - the indexer keys of a conversation whose middle changes again and again: after any
// number of moves and reads every cell's run still names its own token's key, and the blocks' memory comes back.
#include "models/qwen4exp/serve/indexer_keys.hpp"

#include <cstdio>
#include <cstring>
#include <random>

namespace {
using namespace basalt::models::qwen4exp::serve;
int failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    if (failures++ < 10) std::printf("FAIL %s\n", what);
}
int key(const KeyRun& r, int64_t cell) { return reinterpret_cast<const int*>(r.block->data)[r.at + cell - r.a]; }
}  // namespace

int main() {
    int out = 0;
    {
        KeyPool pool;
        const size_t block = (size_t) kKeyCells * sizeof(int);
        pool.open(block, 200 * block, [&](size_t n) { ++out; return new uint8_t[n]; }, [&](uint8_t* p) { --out; delete[] p; });
        std::mt19937 rng(3);
        for (int trial = 0; trial < 30; ++trial) {
            std::vector<int> text(9000);   // a token's name, never used twice
            int name = 0;
            for (int& t : text) t = ++name;
            KeyRuns runs;
            const auto read = [&](int64_t a, int64_t b) {   // a prompt read leaves its cells' keys
                const std::vector<KeyRun> list = pool.room(a, b - a);
                check(!list.empty() && list.front().a == a && list.back().b == b, "the pool has room");
                for (const KeyRun& r : list) std::memcpy(r.block->data + r.at * (int64_t) sizeof(int), text.data() + r.a, (size_t) (r.b - r.a) * sizeof(int));
                runs.set(a, b, list);
            };
            read(0, 6000);   // the rest has none: a reply
            for (int edit = 0; edit < 40; ++edit) {
                const int64_t n = (int64_t) text.size(), p = 40 + rng() % (n / 2), cut = rng() % 9, put = rng() % 9, q = p + cut + 200 + rng() % (n / 4),
                              cut2 = rng() % 7, put2 = rng() % 7;
                struct Move { int64_t from, to, n; };
                const std::vector<Move> moves = {{0, 0, p}, {p + cut, p + put, q - p - cut}, {q + cut2, q - cut + put + put2, n - q - cut2}};
                std::vector<KeyRun> now;
                for (const Move& m : moves) {
                    std::vector<KeyRun> known = runs.of(m.from, m.from + m.n);
                    int64_t sum = 0;
                    for (const auto& [a, b] : without_keys(m.from, m.from + m.n, known)) sum += b - a;
                    for (KeyRun& r : known) sum += r.b - r.a, r.a += m.to - m.from, r.b += m.to - m.from, now.push_back(r);
                    check(sum == m.n, "the cells with keys and those without are all of them");
                }
                std::vector<int> next(text.begin(), text.begin() + p);
                for (int64_t i = 0; i < put; ++i) next.push_back(++name);
                next.insert(next.end(), text.begin() + p + cut, text.begin() + q);
                for (int64_t i = 0; i < put2; ++i) next.push_back(++name);
                next.insert(next.end(), text.begin() + q + cut2, text.end());
                text = next;
                runs.set(0, INT64_MAX, now);
                const std::vector<KeyRun> aside = runs.of(p - 30, p);
                read(p - 30, p + put + 20);   // the gap with a run-up, whose own keys come back
                runs.set(p - 30, p, aside);
                int64_t end = 0;
                for (const KeyRun& r : runs.all()) {
                    check(r.a >= end && r.b > r.a && r.b <= (int64_t) text.size(), "runs in order and apart");
                    end = r.b;
                    for (int64_t x = r.a; x < r.b; ++x) check(key(r, x) == text[(size_t) x], "a run names its token's own key");
                }
            }
        }
        check(pool.held() <= 200 * block, "the pool keeps to its bound");
        std::vector<KeyRun> all;
        size_t blocks = 0;
        for (auto k = pool.room(0, kKeyCells); !k.empty(); k = pool.room(0, kKeyCells)) all.insert(all.end(), k.begin(), k.end()), ++blocks;
        check(blocks >= 199, "every block came back");
    }
    check(out == 0, "the memory is given back");
    std::printf("indexer_keys_test: %s\n", failures ? "FAILED" : "OK");
    return failures != 0;
}
