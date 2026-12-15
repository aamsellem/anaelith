// src/models/deepseek41/route_phases_test.cpp - --route-prior-tools / --route-prior-answer: the marks read from a
// vocabulary, and a reply's phases as its windows go (host only).
#include "models/deepseek41/route_phases.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::models::deepseek41::routeph;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

int main() {
    // the vocabulary as the pack's tokenizer/vocab.json spells it (raw UTF-8 keys)
    const std::string vocab = "{\"<\xef\xbd\x9c" "begin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>\": 0, \"x\": 1, "
                              "\"note\": \"<think>\", \"<think>\": 128821, \"</think>\":128822, \"\xef\xbd\x9c" "DSML\xef\xbd\x9c\": 128825, "
                              "\"big\": 999999}";
    CHECK(vocab_id(vocab, "<think>", 129280) == 128821);   // the key, not the string value that spells it
    CHECK(vocab_id(vocab, "</think>", 129280) == 128822);
    CHECK(vocab_id(vocab, "\xef\xbd\x9c" "DSML\xef\xbd\x9c", 129280) == 128825);
    CHECK(vocab_id(vocab, "big", 129280) == -1);             // not below the vocabulary's size
    CHECK(vocab_id(vocab, "missing", 129280) == -1);

    // no flag: off, whatever the vocabulary
    Config off = read_config(vocab, 129280, nullptr, "");
    CHECK(!off.on() && off.think_close == -1);
    // the tools' prior alone, then both
    Config c = read_config(vocab, 129280, nullptr, "0.5");
    CHECK(c.on() && c.tools == 0.5f && c.answer < 0.0f && c.think_open == 128821 && c.think_close == 128822 && c.dsml == 128825);
    // a vocabulary without the DSML marker cannot follow the tool calls
    CHECK(!read_config("{\"<think>\": 5, \"</think>\": 6}", 129280, nullptr, "0.5").on());
    CHECK(read_config("{\"<think>\": 5, \"</think>\": 6}", 129280, "0.75", nullptr).on());

    // a thinking turn: prompt ... <think>, the thinking, </think>, the answer, a call block; then the next turn's prompt
    const int32_t T_OPEN = 128821, T_CLOSE = 128822, DSML = 128825, LT = 30, CALLS = 10699;
    std::vector<int32_t> h = {1, 2, DSML, 3, T_CLOSE, 4, 5, T_OPEN};   // an earlier turn's call and thinking, then <think>
    Tracker tr;
    tr.read_from(0);
    tr.at_window(c, h.data(), (int64_t) h.size(), (int64_t) h.size(), 7);   // the first window after the prompt
    CHECK(tr.phase == kThinking && tr.prior(c) < 0.0f);
    for (int32_t t : {7, 8, 9}) h.push_back(t);
    h.push_back(T_CLOSE);   // a window kept its drafts up to the tag
    h.push_back(11);
    tr.at_window(c, h.data(), (int64_t) h.size(), (int64_t) h.size() - 1, h.back());
    CHECK(tr.phase == kAnswer && tr.prior(c) < 0.0f);   // the answer's prior is not set: the run's own
    h.push_back(LT);
    tr.at_window(c, h.data(), (int64_t) h.size(), (int64_t) h.size(), DSML);   // the marker as the window's anchor
    CHECK(tr.phase == kTools && tr.prior(c) == 0.5f);
    h.push_back(DSML);
    h.push_back(CALLS);
    tr.at_window(c, h.data(), (int64_t) h.size(), (int64_t) h.size(), 32);
    CHECK(tr.phase == kTools);
    // the conversation goes back before the block (a regenerated reply): the last mark before it again
    tr.at_window(c, h.data(), (int64_t) h.size(), 13, 12);
    CHECK(tr.phase == kAnswer);
    // the next turn: its prompt read over the old reply ends on <think> (thinking) or </think> (thinking off)
    h.resize(12);
    for (int32_t t : {DSML, 40, 41, T_CLOSE}) h.push_back(t);
    tr.read_from(12);
    tr.at_window(c, h.data(), (int64_t) h.size(), (int64_t) h.size(), 50);
    CHECK(tr.phase == kAnswer && tr.prior(c) < 0.0f);
    Config both = read_config(vocab, 129280, "0.75", "0.25");
    CHECK(tr.prior(both) == 0.75f);
    tr.phase = kTools;
    CHECK(tr.prior(both) == 0.25f);
    // with the answer's prior alone the tool calls take it too
    Config ans = read_config(vocab, 129280, "0.75", nullptr);
    CHECK(tr.prior(ans) == 0.75f);
    tr.phase = kThinking;
    CHECK(tr.prior(ans) < 0.0f);

    if (g_fail) {
        std::fprintf(stderr, "%d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("route_phases_test: ok\n");
    return 0;
}
