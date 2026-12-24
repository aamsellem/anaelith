// src/models/mistral5/node_test.cpp - the moves a worker takes from its master (node.hpp): only stretches of its context, in order and
// apart at both ends, which core::cells_move can carry out without one landing on cells still to move.
#include "models/mistral5/node.hpp"

#include <cstdio>
#include <vector>

namespace {
using basalt::models::mistral5::NodeMove;
using basalt::models::mistral5::node_moves_ok;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) std::printf("FAIL: %s\n", what), ++failures;
}
bool ok(const std::vector<NodeMove>& m, int64_t context = 1000) { return node_moves_ok(m.data(), m.size(), context); }
}  // namespace

int main() {
    check(ok({{0, 0, 100}, {110, 105, 200}, {400, 420, 580}}), "a start in place, one down, one up to the context's end");
    check(ok({{10, 20, 500}}), "a stretch that overlaps its own new place");
    check(!ok({}), "nothing to move");
    check(!ok({{0, 0, 0}}) && !ok({{0, 0, -5}}), "an empty stretch");
    check(!ok({{-1, 0, 5}}) && !ok({{0, -1, 5}}), "before the start");
    check(!ok({{900, 0, 101}}) && !ok({{0, 900, 101}}) && !ok({{0, 0, 1001}}), "past the context");
    check(!ok({{0, 0, 100}, {50, 100, 100}}), "two that share cells held");
    check(!ok({{0, 0, 100}, {100, 50, 100}}), "two that share a place");
    check(!ok({{200, 0, 100}, {0, 100, 100}}), "out of order");
    check(!ok({{INT64_MAX - 2, 0, 10}}) && !ok({{0, 0, INT64_MAX}}), "sums past 64 bits");
    if (!failures) std::printf("mistral5 node moves: ok\n");
    return failures ? 1 : 0;
}
