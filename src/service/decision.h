#pragma once
#include <string>
#include <string_view>

namespace dr::service {
// Canonical field order. A token can span multiple fields or end mid-codepoint.
// Test the entire candidate before committing any bytes to the prefix.
class DecisionPrefix {
    enum Match { invalid, prefix, done };
    std::string bytes;
    bool replan;
    static Match match(std::string_view text, std::string_view pattern) {
        size_t i=0;
        for (char field: pattern) {
            if (i==text.size()) return prefix;
            if (field=='?') {
                auto word=text[i]=='t' ? std::string_view("true") : std::string_view("false");
                for(char ch:word) {
                    if(i==text.size()) return prefix;
                    if(text[i++]!=ch) return invalid;
                }
            } else if (field=='@' || field=='#') {
                if (text[i++]!='"') return invalid;
                const size_t begin=i, limit=field=='@' ? 384 : 192;
                for(;;) {
                    if(i==text.size()) return prefix;
                    unsigned char c=text[i++];
                    if(c=='"') {
                        if(i==begin+1) return invalid;
                        break;
                    }
                    if(c<0x20 || (i==begin+1 && c==' ')) return invalid;
                    if(c=='\\') {
                        if(i+1-begin>limit) return invalid;
                        if(i==text.size()) return prefix;
                        if(text[i]!='"' && text[i]!='\\') return invalid;
                        ++i;
                    } else if(c>=128) {
                        if(c<0xc2 || c>0xf4) return invalid;
                        unsigned n=c<0xe0 ? 1 : c<0xf0 ? 2 : 3;
                        if(i+n-begin>limit) return invalid;
                        for(unsigned j=0;j<n;++j) {
                            if(i==text.size()) return prefix;
                            unsigned char b=text[i++];
                            if(b<0x80 || b>0xbf || (!j && ((c==0xe0 && b<0xa0) ||
                                (c==0xed && b>0x9f) || (c==0xf0 && b<0x90) ||
                                (c==0xf4 && b>0x8f)))) return invalid;
                        }
                    }
                    if(i-begin>limit) return invalid;
                }
            } else if(text[i++]!=field) return invalid;
        }
        return i==text.size() ? done : invalid;
    }
public:
    bool complete=false;
    explicit DecisionPrefix(bool search):replan(search) {}
    bool accept(std::string_view piece) {
        if(complete || piece.empty()) return false;
        const auto old=bytes.size();
        bytes+=piece;
        auto result=match(bytes,replan ? R"({"query":#})"
            : R"({"knowledge":true,"answer":@,"query":#,"stable":?,"proposal":?})");
        if(result==invalid) result=match(bytes,replan ? R"({"stop":true})" : R"({"knowledge":false})");
        if(result==invalid) {bytes.resize(old); return false;}
        complete=result==done;
        return true;
    }
};
}
