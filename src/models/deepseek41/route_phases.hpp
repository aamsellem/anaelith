// src/models/deepseek41/route_phases.hpp - --route-prior-tools / --route-prior-answer: where a reply stands (thinking, the
// answer after its thinking block, its tool calls), read from the conversation's tokens, and the prior a decode window
// routes with there. Free of CUDA so a CPU test can drive it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::models::deepseek41::routeph {

enum Phase : int { kThinking = 0, kAnswer = 1, kTools = 2 };

/// The flags' priors (< 0: not set, the run's --route-prior) and the marks, the vocabulary's ids (-1: none).
struct Config {
    float answer = -1.0f, tools = -1.0f;
    int32_t think_open = -1, think_close = -1, dsml = -1;
    bool on() const { return (answer >= 0.0f || tools >= 0.0f) && think_close >= 0 && (tools < 0.0f || dsml >= 0); }
};

/// A key's id in a vocab.json object (`"<think>": 128821`), -1 when it is not there or is not below `n_vocab`.
inline int32_t vocab_id(std::string_view json, std::string_view key, int64_t n_vocab) {
    std::string q;
    q.reserve(key.size() + 2);
    q += '"';
    q += key;
    q += '"';
    for (size_t at = json.find(q); at != std::string_view::npos; at = json.find(q, at + 1)) {
        size_t i = at + q.size();
        while (i < json.size() && (json[i] == ' ' || json[i] == '\t')) ++i;
        if (i >= json.size() || json[i] != ':') continue;   // a string value that spells the key, not the key
        ++i;
        while (i < json.size() && (json[i] == ' ' || json[i] == '\t')) ++i;
        int64_t v = 0;
        size_t d = i;
        while (d < json.size() && json[d] >= '0' && json[d] <= '9' && v < (int64_t) 1 << 40) v = v * 10 + (json[d++] - '0');
        if (d > i && v < n_vocab) return (int32_t) v;
    }
    return -1;
}

/// The flags (from the environment the adapter's parse_flag set) and the marks of DeepSeek-V4.1's vocabulary: `<think>`,
/// `</think>` and the DSML marker every tool-call tag carries.
inline Config read_config(std::string_view vocab_json, int64_t n_vocab, const char* answer_env, const char* tools_env) {
    Config c;
    if (answer_env != nullptr && *answer_env) c.answer = (float) std::atof(answer_env);
    if (tools_env != nullptr && *tools_env) c.tools = (float) std::atof(tools_env);
    if (c.answer < 0.0f && c.tools < 0.0f) return c;
    c.think_open = vocab_id(vocab_json, "<think>", n_vocab);
    c.think_close = vocab_id(vocab_json, "</think>", n_vocab);
    c.dsml = vocab_id(vocab_json, "\xef\xbd\x9c" "DSML" "\xef\xbd\x9c", n_vocab);
    return c;
}

/// One conversation's place: the last mark among its tokens wins. A prompt always ends on `<think>` (thinking) or
/// `</think>` (thinking off, or an earlier turn's), so a new turn starts where its prompt says, whatever came before.
struct Tracker {
    int phase = kThinking;
    int64_t scanned = 0;   ///< positions read so far

    int mark(const Config& c, int32_t t) const {
        return t == c.dsml ? kTools : t == c.think_close ? kAnswer : t == c.think_open ? kThinking : -1;
    }
    /// A window at `pos` whose first token is `anchor`: `hist` holds the conversation's tokens, those before `pos` kept.
    /// A conversation that went back (or was read again from an earlier position) looks back for its last mark.
    void at_window(const Config& c, const int32_t* hist, int64_t hist_n, int64_t pos, int32_t anchor) {
        const int64_t end = std::min(pos, hist_n);
        if (scanned > end) {
            phase = kThinking;
            for (int64_t i = end - 1; i >= 0; --i)
                if (const int m = mark(c, hist[i]); m >= 0) {
                    phase = m;
                    break;
                }
        } else {
            for (int64_t i = std::max<int64_t>(scanned, 0); i < end; ++i)
                if (const int m = mark(c, hist[i]); m >= 0) phase = m;
        }
        scanned = end;
        if (const int m = mark(c, anchor); m >= 0) phase = m;
    }
    /// A prompt read from `pos`: what was read from there on is new.
    void read_from(int64_t pos) { scanned = std::min(scanned, std::max<int64_t>(pos, 0)); }
    /// The window's prior: the phase's flag, the answer's for the tool calls when only it is set; < 0 the run's own.
    float prior(const Config& c) const {
        if (phase == kTools && c.tools >= 0.0f) return c.tools;
        if (phase >= kAnswer && c.answer >= 0.0f) return c.answer;
        return -1.0f;
    }
};

}  // namespace basalt::models::deepseek41::routeph
