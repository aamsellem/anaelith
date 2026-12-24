// include/basalt/spec/json_escape.hpp - a text as a JSON string's inside spells it, for copies a model makes into a tool call's arguments.
#pragma once

#include <string>
#include <string_view>

namespace basalt::spec {

/// `text` appended to `out` with the escapes of json.dumps (ensure_ascii off): the quote, the backslash and the control characters.
inline void json_escape(std::string_view text, std::string& out) {
    static constexpr char kHex[] = "0123456789abcdef";
    for (const char ch : text) {
        const unsigned char c = (unsigned char) ch;
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\t': out += "\\t"; break;
            case '\r': out += "\\r"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) {
                    out += "\\u00";
                    out += kHex[c >> 4];
                    out += kHex[c & 15];
                } else {
                    out += ch;
                }
        }
    }
}

}  // namespace basalt::spec
