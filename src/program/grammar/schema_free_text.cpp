// src/program/grammar/schema_free_text.cpp - free-text rules for raw XML-style tool parameter values.
#include "schema_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace basalt::program::grammar {
namespace {

std::string hex_escape(unsigned char c) {
    static const char* h = "0123456789abcdef";
    return std::string("\\x") + h[c >> 4] + h[c & 15];
}

// The UTF-8 characters of `s`: a grammar's literals and classes read characters, not bytes.
std::vector<std::string> utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
        size_t n = 1;
        while (i + n < s.size() && ((unsigned char) s[i + n] & 0xC0) == 0x80) ++n;
        out.push_back(s.substr(i, n));
        i += n;
    }
    return out;
}

std::string join_alts(const std::vector<std::string>& v, const std::string& sep) {
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) out += sep;
        out += v[i];
    }
    return out;
}

const std::string kWhitespace = " \t\r\n";

void add_leading_step(std::vector<std::string>& lead, std::vector<std::string>& brace, const std::string& prefix,
                      const std::string& ch, size_t next) {
    const std::string lit = gbnf_format_literal(ch);
    const std::string id = std::to_string(next);
    const bool space = ch.size() == 1 && kWhitespace.find(ch[0]) != std::string::npos;
    if (ch == "{") {
        lead.push_back(lit + " " + prefix + "brace-" + id);
    } else {
        lead.push_back(lit + " " + prefix + (space ? "lead-" : "") + id);
    }
    if (ch != "\"" && ch != "}") {
        brace.push_back(lit + " " + prefix + (space ? "brace-" : "") + id);
    }
}

// In a text-or-object union a leading '{' belongs to the JSON branch only when followed by '"' or '}' (ignoring
// ASCII whitespace). Keep the tag automaton active through leading whitespace and any whitespace after '{', then
// continue in the normal text rule after any other non-whitespace character.
void add_leading_rule(SchemaConverter& c, std::vector<std::string>& lead, std::vector<std::string>& brace,
                      const std::string& prefix, const std::set<std::string>& alpha, const std::string& excluded,
                      size_t state, bool can_end) {
    for (char ch : kWhitespace)
        if (!alpha.count(std::string(1, ch))) add_leading_step(lead, brace, prefix, std::string(1, ch), 0);
    if (!alpha.count("{")) lead.push_back("\"{\" " + prefix + "brace-0");
    lead.push_back("[^" + excluded + "\\x7b\\x20\\x09\\x0d\\x0a] " + prefix + "0");
    brace.push_back("[^" + excluded + "\\x22\\x7d\\x20\\x09\\x0d\\x0a] " + prefix + "0");
    if (can_end) {
        lead.push_back("\"\"");
        brace.push_back("\"\"");
    }
    c.add_rule(prefix + "lead-" + std::to_string(state), join_alts(lead, " | "));
    c.add_rule(prefix + "brace-" + std::to_string(state), join_alts(brace, " | "));
}

// Text that never contains the closing tag: a KMP automaton over the tag's characters, one rule per matched length.
// The tag's last character is the one move the automaton refuses.
std::string add_free_text(SchemaConverter& c, const std::string& tag, bool reserve_object) {
    const std::vector<std::string> chars = utf8_chars(tag);
    size_t n = chars.size();
    std::set<std::string> alpha(chars.begin(), chars.end());
    std::string excluded;
    for (const std::string& a : alpha) excluded += a.size() == 1 ? hex_escape((unsigned char) a[0]) : a;
    for (size_t i = 0; i < n; ++i) {
        std::vector<std::string> alts, lead, brace;
        for (const std::string& a : alpha) {
            std::vector<std::string> seen(chars.begin(), chars.begin() + (std::ptrdiff_t) i);
            seen.push_back(a);
            size_t k = (std::min)(seen.size(), n);
            while (k > 0 && !std::equal(chars.begin(), chars.begin() + (std::ptrdiff_t) k, seen.end() - (std::ptrdiff_t) k)) --k;
            if (k == n) continue;
            alts.push_back(gbnf_format_literal(a) + " free-text-" + std::to_string(k));
            if (reserve_object) add_leading_step(lead, brace, "free-text-", a, k);
        }
        alts.push_back("[^" + excluded + "] free-text-0");
        alts.push_back("\"\"");
        c.add_rule("free-text-" + std::to_string(i), join_alts(alts, " | "));
        if (reserve_object) add_leading_rule(c, lead, brace, "free-text-", alpha, excluded, i, true);
    }
    return reserve_object ? "free-text-lead-0" : "free-text-0";
}

// Text that never contains any of `tags`: an Aho-Corasick automaton over the tags' characters, one rule per trie
// node; the move that would complete a tag is the one refused. The text may not end in a state reached by one of
// `no_end`. For the Qwen form the tags are the sequences that really end a value, so a value may hold a literal
// closing tag (an XML file, code that prints the tag), the way the output parser reads it.
std::string add_free_text_any(SchemaConverter& c, const std::vector<std::string>& tags, const std::string& prefix,
                              const std::vector<std::string>& no_end, bool reserve_object, const std::string& close) {
    std::vector<std::map<std::string, int>> go(1);
    std::vector<bool> term(1, false);
    std::set<std::string> alpha;
    for (const std::string& t : tags) {
        int s = 0;
        for (const std::string& ch : utf8_chars(t)) {
            alpha.insert(ch);
            auto it = go[(size_t) s].find(ch);
            if (it == go[(size_t) s].end()) {
                go.emplace_back();
                term.push_back(false);
                const int nxt = (int) go.size() - 1;
                go[(size_t) s][ch] = nxt;
                s = nxt;
            } else {
                s = it->second;
            }
        }
        term[(size_t) s] = true;
    }
    const std::string close_whitespace = " \t\r\n\v\f";
    for (char ch : close_whitespace) alpha.insert(std::string(1, ch));
    const size_t n = go.size();
    std::vector<int> fail(n, 0);
    std::vector<std::map<std::string, int>> delta(n);
    std::vector<int> order;
    for (const std::string& a : alpha) {
        auto it = go[0].find(a);
        delta[0][a] = it == go[0].end() ? 0 : it->second;
        if (it != go[0].end()) order.push_back(it->second);
    }
    for (size_t qi = 0; qi < order.size(); ++qi) {             // breadth first: a node's failure link is shallower
        const int s = order[qi];
        if (term[(size_t) fail[(size_t) s]]) term[(size_t) s] = true;
        for (const std::string& a : alpha) {
            auto it = go[(size_t) s].find(a);
            if (it != go[(size_t) s].end()) {
                fail[(size_t) it->second] = delta[(size_t) fail[(size_t) s]][a];
                delta[(size_t) s][a] = it->second;
                order.push_back(it->second);
            } else {
                delta[(size_t) s][a] = delta[(size_t) fail[(size_t) s]][a];
            }
        }
    }
    // The parser looks past whitespace following a close, even if the tag was inline. Its terminator therefore
    // remains possible across that whitespace. Keep a distinct line-close state for the strict final-state check.
    auto state_of = [&](const std::string& text) {
        int state = 0;
        for (const std::string& ch : utf8_chars(text)) state = go[(size_t) state].at(ch);
        return state;
    };
    for (const std::string& tag : close.empty() ? std::vector<std::string>{} : std::vector<std::string>{close, "\n" + close}) {
        const int closed = state_of(tag), padded = state_of(tag + "\n");
        for (char ch : close_whitespace) {
            delta[(size_t) closed][std::string(1, ch)] = padded;
            delta[(size_t) padded][std::string(1, ch)] = padded;
        }
    }
    std::string excluded;
    for (const std::string& a : alpha) excluded += a.size() == 1 ? hex_escape((unsigned char) a[0]) : a;
    // the value is always followed by its close, so a text ending in a `no_end` sequence would read the close twice
    std::vector<bool> nonfinal(n, false);
    for (const std::string& t : no_end) {
        int s = 0;
        for (const std::string& ch : utf8_chars(t)) {
            auto it = delta[(size_t) s].find(ch);
            s = it == delta[(size_t) s].end() ? 0 : it->second;
        }
        nonfinal[(size_t) s] = true;
    }
    for (size_t s = 0; s < n; ++s) {
        if (term[s]) continue;
        std::vector<std::string> alts, lead, brace;
        for (const std::string& a : alpha) {
            const int t = delta[s][a];
            if (term[(size_t) t]) continue;
            alts.push_back(gbnf_format_literal(a) + " " + prefix + std::to_string(t));
            if (reserve_object) add_leading_step(lead, brace, prefix, a, (size_t) t);
        }
        alts.push_back("[^" + excluded + "] " + prefix + "0");
        if (!nonfinal[s]) alts.push_back("\"\"");
        c.add_rule(prefix + std::to_string(s), join_alts(alts, " | "));
        if (reserve_object) add_leading_rule(c, lead, brace, prefix, alpha, excluded, s, !nonfinal[s]);
    }
    return prefix + (reserve_object ? "lead-0" : "0");
}

}  // namespace

std::string free_text_rule(SchemaConverter& c, const ToolForm& form, bool strict, bool reserve_object) {
    const std::string &text_end = form.text_end, &param_open = form.param_open, &fn_close = form.fn_close;
    if (!form.text_never.empty() && !text_end.empty()) {
        if (strict) return std::string();
        std::vector<std::string> tags = form.text_never;
        tags.push_back(text_end);
        return add_free_text_any(c, tags, "free-text-n-", {}, reserve_object, std::string());
    }
    const std::string nl_close = "\n" + text_end + "\n";
    if (text_end.empty() || form.param_close != nl_close || param_open.empty() || fn_close.empty())
        return strict ? std::string() : add_free_text(c, text_end, reserve_object);
    // A real value close can be inline as well as on its own line. The output parser ignores intervening whitespace.
    // When required parameters remain, also rule out any closing tag after a parameter's close on its own line,
    // and a value ending in a close on its own line, so the model must write the remaining parameters.
    const std::string fn_end = strict ? fn_close.substr(0, 2) : fn_close;
    std::vector<std::string> tags;
    for (const std::string& close : {text_end, text_end + "\n", nl_close}) {
        tags.push_back(close + param_open);
        tags.push_back(close + (close == nl_close ? fn_end : fn_close));
    }
    const std::vector<std::string> no_end = strict ? std::vector<std::string>{nl_close.substr(0, nl_close.size() - 1)} :
                                                    std::vector<std::string>{};
    return add_free_text_any(c, tags, strict ? "free-text-s-" : "free-text-x-", no_end, reserve_object, text_end);
}

// ---- anaelith: a value may quote the markup of a call ----

namespace {
bool is_space(const std::string& ch) { return ch == " " || ch == "\t" || ch == "\r" || ch == "\n"; }

std::string trimmed(const std::string& t) {
    size_t b = 0, e = t.size();
    while (b < e && std::strchr(" \t\r\n", t[b]) != nullptr) ++b;
    while (e > b && std::strchr(" \t\r\n", t[e - 1]) != nullptr) --e;
    return t.substr(b, e - b);
}

// One string a parameter's free text may not contain, as characters; `gap`, when not negative, is the element
// before which any run of white space may stand (where the closing tag ends), `gap2` a second such place.  `quoted`:
// the string is excluded after a quoted parameter's tag as well.
struct TextEnd {
    std::vector<std::string> chars;
    int gap = -1;
    int gap2 = -1;
    bool quoted = false;
};

// The strings a parameter's free text may not contain.
//
// A form whose parser ends a value at the first closing tag (text_holds_end off) excludes the tag itself.
// Otherwise a value may hold the tag: an agent that edits tool-call markup writes one inside its argument, and the
// server's parser (serve/frontend.py param_end) ends a value only where the call's structure follows a tag.  So the
// text may not hold the tag followed, after any white space, by what a call writes after a parameter: another
// parameter or the function's end.  The call's end and a new call are excluded there as well, though the parser would
// read them as text: a call that skips the function's end is then refused instead of swallowed by the value.
// After the tag of a parameter the value quotes, the text may go on with anything (quoting_text_rule) but the function's
// end with the call's end or a new call behind it: that is a call ending, not a quoted line.
std::vector<TextEnd> free_text_ends(const ToolForm& form) {
    std::vector<TextEnd> ends;
    const std::vector<std::string> tag = utf8_chars(form.text_end);
    if (form.text_holds_end && !tag.empty() && form.param_close.find(form.text_end) != std::string::npos) {
        std::set<std::string> seen;
        for (const std::string& next : {form.param_open, form.fn_close, trimmed(form.call_close), trimmed(form.call_open)}) {
            if (next.empty() || !seen.insert(next).second) continue;
            TextEnd e;
            e.chars = tag;
            e.gap = (int) tag.size();
            for (const std::string& ch : utf8_chars(next)) e.chars.push_back(ch);
            ends.push_back(e);
        }
        for (const std::string& next : {trimmed(form.call_close), trimmed(form.call_open)}) {
            if (form.fn_close.empty() || next.empty()) continue;
            TextEnd e;
            e.chars = tag;
            e.gap = (int) tag.size();
            for (const std::string& ch : utf8_chars(form.fn_close)) e.chars.push_back(ch);
            e.gap2 = (int) e.chars.size();
            for (const std::string& ch : utf8_chars(next)) e.chars.push_back(ch);
            e.quoted = true;
            ends.push_back(e);
        }
    }
    if (ends.empty()) ends.push_back(TextEnd{tag, -1});
    for (const std::string& never : form.text_never) ends.push_back(TextEnd{utf8_chars(never), -1});
    return ends;
}

// A call quoted inside a value, as the parser counts one (`<function=NAME>` then a parameter or the function's end):
// up to its own function end the structure may follow a closing tag, since it is the quoted call's.
std::string add_quoted_call(SchemaConverter& c, const ToolForm& form) {
    const std::string mid = trimmed(form.fn_mid);
    if (!form.text_holds_end || form.fn_open.empty() || form.fn_close.empty() || form.param_open.empty() || mid.empty())
        return "";
    const std::vector<std::string> chars = utf8_chars(form.fn_close);
    const size_t n = chars.size();
    const std::set<std::string> alpha(chars.begin(), chars.end());
    std::string excluded;
    for (const std::string& a : alpha) excluded += a.size() == 1 ? hex_escape((unsigned char) a[0]) : a;
    for (size_t i = 0; i < n; ++i) {   // the text up to and with the function's end: its KMP automaton, ended by the match
        std::vector<std::string> alts;
        for (const std::string& a : alpha) {
            std::vector<std::string> seen(chars.begin(), chars.begin() + (std::ptrdiff_t) i);
            seen.push_back(a);
            size_t k = (std::min)(seen.size(), n);
            while (k > 0 && !std::equal(chars.begin(), chars.begin() + (std::ptrdiff_t) k, seen.end() - (std::ptrdiff_t) k)) --k;
            alts.push_back(k == n ? gbnf_format_literal(a) : gbnf_format_literal(a) + " quoted-text-" + std::to_string(k));
        }
        alts.push_back("[^" + excluded + "] quoted-text-0");
        c.add_rule("quoted-text-" + std::to_string(i), join_alts(alts, " | "));
    }
    c.add_rule("quoted-name", "[^\\x3c\\x3e\\x20\\x09\\x0d\\x0a]+");
    c.add_rule("quoted-space", "[\\x20\\x09\\x0d\\x0a]*");
    return c.add_rule("quoted-call", gbnf_format_literal(form.fn_open) + " quoted-name " + gbnf_format_literal(mid) + " quoted-space (" +
                                         gbnf_format_literal(form.param_open) + " quoted-text-0 | " + gbnf_format_literal(form.fn_close) + ")");
}
}  // namespace

// Text that never contains one of the form's excluded strings (free_text_ends), with quoted calls passed whole: the
// automaton that reads every string at once, one rule per state.  A state is the set of places reached in the
// strings; a move that would complete one of them is the move the automaton refuses, and the text may stop in any
// state.  With the closing tag as the one string this is its KMP automaton, state i the matched length.
//
// Where the text may hold the tag, the automaton also follows the parameters the value quotes
// (`<parameter=NAME>`): the tag that closes a quoted one is the quoted parameter's, and what stands after it is the
// value's whatever it is - the lines of a call that follow a quoted parameter in a file, another quoted parameter.
// The parser reads it the same way (serve/frontend.py param_close): the structure after such a tag ends the value
// only where the call can take it.  Up to kQuoteDepth quoted parameters are counted.
std::string quoting_text_rule(SchemaConverter& c, const ToolForm& form) {
    constexpr int kQuoteDepth = 2;
    const std::vector<TextEnd> ends = free_text_ends(form);
    struct State {
        std::set<std::pair<int, int>> at;   // (string, characters matched)
        int open = 0;                       // characters of a quoted opening read; past its length: in the name
        int depth = 0;                      // quoted parameters open
        bool operator<(const State& o) const { return std::tie(at, open, depth) < std::tie(o.at, o.open, o.depth); }
    };
    std::set<std::string> alpha;
    bool gaps = false;
    for (const TextEnd& e : ends) {
        alpha.insert(e.chars.begin(), e.chars.end());
        gaps = gaps || e.gap >= 0;
    }
    if (gaps)
        for (const char* ws : {" ", "\t", "\r", "\n"}) alpha.insert(ws);
    const std::vector<std::string> popen = gaps ? utf8_chars(form.param_open) : std::vector<std::string>();
    const int P = (int) popen.size();
    if (P > 0) {
        alpha.insert(popen.begin(), popen.end());
        alpha.insert("<");
        alpha.insert(">");
    }
    const auto start = [&] {
        std::set<std::pair<int, int>> s;
        for (int i = 0; i < (int) ends.size(); ++i) s.insert({i, 0});
        return s;
    };
    // `ch` empty: any character outside the alphabet
    const auto move = [&](const State& from, const std::string& ch) {
        State to;
        to.at = start();
        to.depth = from.depth;
        if (P > 0) {
            const int again = !ch.empty() && ch == popen[0] ? 1 : 0;
            if (from.open >= P) {   // the name: anything but a bracket or white space
                if (ch.empty() || !(ch == "<" || ch == ">" || is_space(ch))) to.open = P + 1;
                else if (ch == ">" && from.open > P) to.depth = (std::min)(from.depth + 1, kQuoteDepth);
                else to.open = again;
            } else {
                to.open = !ch.empty() && ch == popen[(size_t) from.open] ? from.open + 1 : again;
            }
        }
        bool quoted_tag = false;
        for (const auto& [i, j] : from.at) {
            const TextEnd& e = ends[(size_t) i];
            if (ch.empty()) continue;
            if (j < (int) e.chars.size() && e.chars[(size_t) j] == ch) {
                // a quoted parameter's tag: only the strings excluded after it too are followed further
                if (j + 1 == e.gap && from.depth > 0) quoted_tag = true;
                if (j + 1 != e.gap || from.depth == 0 || e.quoted) to.at.insert({i, j + 1});
            }
            if ((j == e.gap || j == e.gap2) && is_space(ch)) to.at.insert({i, j});   // white space before the structure
        }
        if (quoted_tag) to.depth = from.depth - 1;
        return to;
    };
    const auto complete = [&](const State& s) {
        for (const auto& [i, j] : s.at)
            if (j == (int) ends[(size_t) i].chars.size()) return true;
        return false;
    };
    const std::string quoted = add_quoted_call(c, form);
    std::string excluded;
    for (const std::string& a : alpha) excluded += a.size() == 1 ? hex_escape((unsigned char) a[0]) : a;
    std::map<State, int> ids;
    std::vector<State> states;
    const auto id_of = [&](const State& s) {
        const auto it = ids.find(s);
        if (it != ids.end()) return it->second;
        const int id = (int) states.size();
        ids.emplace(s, id);
        states.push_back(s);
        return id;
    };
    const auto rule = [&](const State& s) { return "free-text-" + std::to_string(id_of(s)); };
    State first;
    first.at = start();
    id_of(first);
    for (size_t at = 0; at < states.size(); ++at) {   // the states are found as their rules are written
        const State from = states[at];
        std::vector<std::string> alts;
        for (const std::string& a : alpha) {
            const State to = move(from, a);
            if (complete(to)) continue;
            alts.push_back(gbnf_format_literal(a) + " " + rule(to));
        }
        alts.push_back("[^" + excluded + "] " + rule(move(from, "")));
        if (!quoted.empty()) {
            State after = first;
            after.depth = from.depth;
            alts.push_back(quoted + " " + rule(after));
        }
        alts.push_back("\"\"");
        c.add_rule("free-text-" + std::to_string(at), join_alts(alts, " | "));
    }
    return "free-text-0";
}

// What closes a free-text value: where the text may hold the tag, the form's close from the tag on.  The text itself
// takes what the close writes before the tag (a line break), so the tag a model writes straight after a value - the
// one that closes a parameter the value quotes, when it leaves out its own - still closes it.
std::string text_close(const ToolForm& form) {
    const std::string& close = form.param_close_text.empty() ? form.param_close : form.param_close_text;
    const size_t at = form.text_holds_end && !form.text_end.empty() ? close.find(form.text_end) : std::string::npos;
    return at == std::string::npos ? close : close.substr(at);
}

}  // namespace basalt::program::grammar
